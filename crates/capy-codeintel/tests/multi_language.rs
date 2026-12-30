use capy_codeintel::{
    CodeIndex, CodeIntel, Language, LspClient, LspManager, RepoMapOptions, ServerSpec, SymbolKind,
    build_repo_map,
};
use capy_core::config::CodeIntelConfig;
use capy_core::prompts::Prompts;
use capy_core::tool::Registry;
use capy_tools::{EditFileTool, PathGuard};
use serde_json::json;
use std::fs;
use std::path::Path;
use tempfile::TempDir;

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, content).unwrap();
}

#[tokio::test]
async fn python_repo_map_outline_find_definition_and_find_references() {
    let dir = TempDir::new().unwrap();
    write_file(
        dir.path(),
        "app/models.py",
        r#"DEFAULT_LIMIT = 100

class TaskRunner:
    def run_task(self, name: str) -> bool:
        return bool(name)

@dataclass
class TaskConfig:
    limit: int = DEFAULT_LIMIT
"#,
    );
    write_file(
        dir.path(),
        "app/worker_a.py",
        r#"from app.models import TaskRunner, TaskConfig, DEFAULT_LIMIT

def execute_a(cfg: TaskConfig) -> bool:
    runner = TaskRunner()
    return runner.run_task(str(DEFAULT_LIMIT))
"#,
    );
    write_file(
        dir.path(),
        "app/worker_b.py",
        r#"from app.models import TaskRunner

def execute_b() -> bool:
    return TaskRunner().run_task("b")
"#,
    );

    let index = CodeIndex::build(dir.path()).unwrap();
    assert_eq!(index.stats().files_indexed, 3);
    let models = index.get("app/models.py").unwrap();
    assert_eq!(models.language, Language::Python);
    assert!(
        models
            .symbols
            .iter()
            .any(|s| s.name == "DEFAULT_LIMIT" && s.kind == SymbolKind::Const)
    );
    assert!(
        models
            .symbols
            .iter()
            .any(|s| s.name == "TaskRunner" && s.kind == SymbolKind::Class)
    );
    assert!(models.symbols.iter().any(|s| {
        s.name == "run_task"
            && s.kind == SymbolKind::Method
            && s.parent.as_deref() == Some("TaskRunner")
    }));
    assert!(
        models
            .symbols
            .iter()
            .any(|s| s.name == "TaskConfig" && s.kind == SymbolKind::Class)
    );

    // Repo map ranks central `app/models.py` first.
    let map = build_repo_map(&index, &RepoMapOptions::default());
    assert_eq!(map.ranked_files[0].path, Path::new("app/models.py"));
    assert!(map.content.contains("class TaskRunner"));

    // Structural tools work identically for Python.
    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci =
        CodeIntel::with_lsp_manager(dir.path(), guard, CodeIntelConfig::default(), None).unwrap();
    let mut reg = Registry::new();
    ci.register_tools(&mut reg, &Prompts::builtin(), 30);

    let outline = reg
        .get("outline")
        .unwrap()
        .run(json!({ "path": "app/models.py" }))
        .await
        .unwrap();
    assert!(outline.contains("class TaskRunner"), "{outline}");
    assert!(outline.contains("def run_task"), "{outline}");

    let defs = reg
        .get("find_definition")
        .unwrap()
        .run(json!({ "symbol": "TaskRunner", "kind": "class" }))
        .await
        .unwrap();
    assert!(defs.contains("app/models.py:L3-5 [class]"), "{defs}");

    let refs = reg
        .get("find_references")
        .unwrap()
        .run(json!({ "symbol": "TaskRunner" }))
        .await
        .unwrap();
    assert!(refs.contains("app/worker_a.py:"), "{refs}");
    assert!(refs.contains("app/worker_b.py:"), "{refs}");
}

#[tokio::test]
async fn go_and_typescript_extractors_repo_map_and_tools_share_exact_abstractions() {
    let dir = TempDir::new().unwrap();

    // Go multi-file fixture
    write_file(
        dir.path(),
        "pkg/engine.go",
        r#"package pkg

const DefaultWorkers = 4

type Runner interface {
	Execute(job string) error
}

type Scheduler struct {
	Workers int
}

func (s *Scheduler) Execute(job string) error {
	return nil
}

func NewScheduler() *Scheduler {
	return &Scheduler{Workers: DefaultWorkers}
}
"#,
    );
    write_file(
        dir.path(),
        "pkg/main.go",
        r#"package pkg

func Boot() error {
	s := NewScheduler()
	return s.Execute("build")
}
"#,
    );

    // TypeScript + TSX fixture
    write_file(
        dir.path(),
        "web/api.ts",
        r#"export interface ApiClient {
  fetchUser(id: string): Promise<User>;
}

export type User = { id: string; name: string };

export const API_VERSION = "v1";

export class HttpClient implements ApiClient {
  async fetchUser(id: string): Promise<User> {
    return { id, name: API_VERSION };
  }
}

export const formatUser = (user: User): string => {
  return user.name;
};
"#,
    );
    write_file(
        dir.path(),
        "web/App.tsx",
        r#"import { HttpClient, formatUser } from "./api";

export function UserBadge(): JSX.Element {
  const client = new HttpClient();
  const label = formatUser({ id: "1", name: "capy" });
  return <div>{label}</div>;
}
"#,
    );

    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci =
        CodeIntel::with_lsp_manager(dir.path(), guard, CodeIntelConfig::default(), None).unwrap();
    let (stats, _total_syms, langs) = ci.stats();
    assert_eq!(stats.files_indexed, 4);
    assert_eq!(langs, vec![Language::Go, Language::TypeScript]);

    let mut reg = Registry::new();
    ci.register_tools(&mut reg, &Prompts::builtin(), 30);

    // Go outline & definition
    let go_outline = reg
        .get("outline")
        .unwrap()
        .run(json!({ "path": "pkg/engine.go" }))
        .await
        .unwrap();
    assert!(go_outline.contains("type Runner interface"), "{go_outline}");
    assert!(go_outline.contains("type Scheduler struct"), "{go_outline}");
    assert!(
        go_outline.contains("func (s *Scheduler) Execute"),
        "{go_outline}"
    );

    let go_refs = reg
        .get("find_references")
        .unwrap()
        .run(json!({ "symbol": "NewScheduler" }))
        .await
        .unwrap();
    assert!(go_refs.contains("pkg/main.go:4:"), "{go_refs}");

    // TypeScript & TSX outline & references
    let ts_outline = reg
        .get("outline")
        .unwrap()
        .run(json!({ "path": "web/api.ts" }))
        .await
        .unwrap();
    assert!(
        ts_outline.contains("export interface ApiClient"),
        "{ts_outline}"
    );
    assert!(
        ts_outline.contains("export class HttpClient"),
        "{ts_outline}"
    );
    assert!(
        ts_outline.contains("export const formatUser"),
        "{ts_outline}"
    );

    let tsx_outline = reg
        .get("outline")
        .unwrap()
        .run(json!({ "path": "web/App.tsx" }))
        .await
        .unwrap();
    assert!(
        tsx_outline.contains("export function UserBadge"),
        "{tsx_outline}"
    );

    let ts_refs = reg
        .get("find_references")
        .unwrap()
        .run(json!({ "symbol": "HttpClient" }))
        .await
        .unwrap();
    assert!(ts_refs.contains("web/App.tsx:4:"), "{ts_refs}");
}

#[tokio::test]
async fn python_post_edit_lsp_diagnostics_work_through_shared_pipeline() {
    const PY_MOCK_LSP: &str = r#"
import json, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

def read_msg():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode("ascii", errors="ignore").strip()
        if not s:
            if length is not None:
                break
            continue
        if s.lower().startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
    return json.loads(sys.stdin.buffer.read(length).decode("utf-8"))

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {"textDocumentSync": 1}}})
    elif method == "textDocument/didSave":
        uri = params["textDocument"]["uri"]
        text = params.get("text") or ""
        diags = []
        for idx, line in enumerate(text.splitlines()):
            if "\"bad_int\"" in line:
                diags.append({
                    "range": {"start": {"line": idx, "character": 4}, "end": {"line": idx, "character": 13}},
                    "severity": 1,
                    "code": "reportReturnType",
                    "message": "Expression of type \"Literal['bad_int']\" cannot be assigned to return type \"int\""
                })
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": req_id, "result": None})
    elif method == "exit":
        break
"#;

    let dir = TempDir::new().unwrap();
    let script = dir.path().join("mock_pyright.py");
    fs::write(&script, PY_MOCK_LSP).unwrap();
    write_file(
        dir.path(),
        "pkg/calc.py",
        "def double(n: int) -> int:\n    return n * 2\n",
    );

    let client = LspClient::start(
        dir.path(),
        ServerSpec {
            language: Language::Python,
            program: "python3".into(),
            args: vec!["-u".into(), script.to_string_lossy().into_owned()],
            language_id: "python",
        },
    )
    .await
    .unwrap();
    let cfg = CodeIntelConfig::default();
    let lsp = LspManager::from_client(
        dir.path(),
        client,
        cfg.lsp_timeout_ms,
        cfg.diagnostic_severity,
        cfg.max_diagnostics,
    );
    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci = CodeIntel::with_lsp_manager(dir.path(), guard.clone(), cfg, Some(lsp)).unwrap();

    let edit = EditFileTool::boxed_with_description_and_hook(
        guard,
        "edit_file",
        Some(ci.post_edit_hook()),
    );
    let out = edit
        .run(json!({
            "path": "pkg/calc.py",
            "old_string": "    return n * 2",
            "new_string": "    return \"bad_int\""
        }))
        .await
        .unwrap();
    assert!(out.contains("edited pkg/calc.py"), "{out}");
    assert!(
        out.contains("LSP diagnostics:") && out.contains("error[reportReturnType]"),
        "expected pyright-style diagnostic in edit_file output: {out}"
    );

    ci.shutdown().await;
}

#[test]
fn indexes_existing_eval_python_fixture() {
    let py_fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("evals/suite/py-off-by-one/repo");
    if !py_fixture.is_dir() {
        return;
    }
    let index = CodeIndex::build(&py_fixture).unwrap();
    assert!(index.stats().files_indexed >= 1);
    assert!(index.total_symbols() >= 1);
}

#[test]
fn go_typescript_and_rust_extended_syntax_and_repo_map() {
    let dir = TempDir::new().unwrap();

    // Go: var block, type alias, multi-name const, and cross-file references for PageRank
    write_file(
        dir.path(),
        "pkg/types.go",
        r#"package pkg

const Alpha, Beta = 1, 2

type UserID = string

var (
	DefaultUser UserID = "anon"
	MaxRetries         = 3
)
"#,
    );
    write_file(
        dir.path(),
        "pkg/use_a.go",
        "package pkg\n\nfunc First() UserID { _ = Alpha; _ = Beta; return DefaultUser }\n",
    );
    write_file(
        dir.path(),
        "pkg/use_b.go",
        "package pkg\n\nfunc Second() int { _ = DefaultUser; return MaxRetries + Alpha }\n",
    );

    // TypeScript: abstract class + abstract method, generator, multi-declarator const, .d.ts
    write_file(
        dir.path(),
        "web/base.ts",
        r#"export abstract class BaseService {
  abstract start(): Promise<void>;
}

export function* idStream(): Generator<number> {
  yield 1;
}

export const FirstFlag = true, SecondFlag = false;
"#,
    );
    write_file(
        dir.path(),
        "web/ambient.d.ts",
        r#"export declare function nativeInit(name: string): void;
export declare class NativeHandle {
  close(): void;
}
"#,
    );
    write_file(
        dir.path(),
        "web/app.ts",
        r#"import { BaseService, idStream, FirstFlag, SecondFlag } from "./base";
export class RealService extends BaseService {
  async start(): Promise<void> {
    if (FirstFlag && !SecondFlag) {
      idStream().next();
    }
  }
}
"#,
    );

    // Rust: associated_type and turbofish method call
    write_file(
        dir.path(),
        "src/stream.rs",
        r#"pub trait StreamExt {
    type Item;
    fn collect_items(&self) -> Vec<Self::Item>;
}

pub fn run(items: &[i32]) -> Vec<i32> {
    items.iter().copied().collect::<Vec<i32>>()
}
"#,
    );

    let index = CodeIndex::build(dir.path()).unwrap();

    let go = index.get("pkg/types.go").unwrap();
    for expected in ["Alpha", "Beta", "UserID", "DefaultUser", "MaxRetries"] {
        assert!(
            go.symbols.iter().any(|s| s.name == expected),
            "missing Go symbol `{expected}`: {:?}",
            go.symbols
        );
    }

    let ts = index.get("web/base.ts").unwrap();
    for (name, kind) in [
        ("BaseService", SymbolKind::Class),
        ("start", SymbolKind::Method),
        ("idStream", SymbolKind::Function),
        ("FirstFlag", SymbolKind::Const),
        ("SecondFlag", SymbolKind::Const),
    ] {
        assert!(
            ts.symbols.iter().any(|s| s.name == name && s.kind == kind),
            "missing TS symbol `{name}` ({kind}): {:?}",
            ts.symbols
        );
    }
    let second_flag = ts.symbols.iter().find(|s| s.name == "SecondFlag").unwrap();
    assert!(
        second_flag.signature.contains("SecondFlag"),
        "expected SecondFlag in its own signature: {}",
        second_flag.signature
    );

    let dts = index.get("web/ambient.d.ts").unwrap();
    assert!(
        dts.symbols
            .iter()
            .any(|s| s.name == "nativeInit" && s.kind == SymbolKind::Function),
        "missing .d.ts declare function: {:?}",
        dts.symbols
    );
    assert!(
        dts.symbols
            .iter()
            .any(|s| s.name == "NativeHandle" && s.kind == SymbolKind::Class),
        "missing .d.ts declare class: {:?}",
        dts.symbols
    );

    let rs = index.get("src/stream.rs").unwrap();
    assert!(
        rs.symbols
            .iter()
            .any(|s| s.name == "Item" && s.kind == SymbolKind::TypeAlias),
        "missing Rust associated_type `Item`: {:?}",
        rs.symbols
    );
    assert!(
        rs.references
            .iter()
            .any(|r| r.name(&rs.source) == "collect"),
        "missing turbofish method call ref `collect`: {:?}",
        rs.references
    );

    // Repo map builds cleanly across Go + TS + Rust and includes the central files.
    let map = build_repo_map(&index, &RepoMapOptions::default());
    assert!(map.content.contains("pkg/types.go"), "{}", map.content);
    assert!(map.content.contains("web/base.ts"), "{}", map.content);
}

#[tokio::test]
async fn java_classes_interfaces_records_enums_tools_and_repo_map() {
    let dir = TempDir::new().unwrap();
    write_file(
        dir.path(),
        "src/main/java/com/acme/Repository.java",
        r#"package com.acme;

public interface Repository {
    int MAX_RETRIES = 3;
    UserRecord findById(String id);
}
"#,
    );
    write_file(
        dir.path(),
        "src/main/java/com/acme/UserRecord.java",
        r#"package com.acme;

public record UserRecord(String id, Status status) {
    public UserRecord {
        if (id == null) {
            throw new IllegalArgumentException("id");
        }
    }

    public boolean isActive() {
        return status == Status.ACTIVE;
    }
}
"#,
    );
    write_file(
        dir.path(),
        "src/main/java/com/acme/Status.java",
        r#"package com.acme;

public enum Status {
    ACTIVE,
    DISABLED;

    public boolean canLogin() {
        return this == ACTIVE;
    }
}
"#,
    );
    write_file(
        dir.path(),
        "src/main/java/com/acme/UserService.java",
        r#"package com.acme;

public class UserService {
    public static final String DEFAULT_ROLE = "member";
    @SuppressWarnings("static-access")
    private final Repository repo;

    public UserService(Repository repo) {
        this.repo = repo;
    }

    public UserRecord load(String id) {
        UserRecord u = repo.findById(id);
        return u.isActive() ? u : null;
    }

    public static class Builder {
        public UserService build(Repository repo) {
            return new UserService(repo);
        }
    }
}
"#,
    );
    write_file(
        dir.path(),
        "src/test/java/com/acme/UserServiceTest.java",
        r#"package com.acme;

public class UserServiceTest {
    public void testLoad() {
        Status s = Status.ACTIVE;
        UserRecord r = new UserRecord("1", s);
        r.isActive();
    }
}
"#,
    );

    let index = CodeIndex::build(dir.path()).unwrap();
    assert_eq!(index.stats().files_indexed, 5);

    let repo_file = index
        .get("src/main/java/com/acme/Repository.java")
        .expect("Repository.java indexed");
    assert_eq!(repo_file.language, Language::Java);
    for (name, kind) in [
        ("Repository", SymbolKind::Interface),
        ("MAX_RETRIES", SymbolKind::Const),
        ("findById", SymbolKind::Method),
    ] {
        assert!(
            repo_file
                .symbols
                .iter()
                .any(|s| s.name == name && s.kind == kind),
            "missing Java symbol `{name}` ({kind}): {:?}",
            repo_file.symbols
        );
    }

    let svc_file = index
        .get("src/main/java/com/acme/UserService.java")
        .expect("UserService.java indexed");
    for (name, kind, parent) in [
        ("UserService", SymbolKind::Class, None),
        ("DEFAULT_ROLE", SymbolKind::Const, Some("UserService")),
        ("UserService", SymbolKind::Method, Some("UserService")),
        ("load", SymbolKind::Method, Some("UserService")),
        ("Builder", SymbolKind::Class, Some("UserService")),
        ("build", SymbolKind::Method, Some("Builder")),
    ] {
        assert!(
            svc_file
                .symbols
                .iter()
                .any(|s| s.name == name && s.kind == kind && s.parent.as_deref() == parent),
            "missing Java symbol `{name}` ({kind}, parent={parent:?}): {:?}",
            svc_file.symbols
        );
    }

    assert!(
        !svc_file.symbols.iter().any(|s| s.name == "repo"),
        "annotated non-static final instance field should not be indexed as const: {:?}",
        svc_file.symbols
    );

    let status_file = index.get("src/main/java/com/acme/Status.java").unwrap();
    assert!(
        status_file
            .symbols
            .iter()
            .any(|s| s.name == "Status" && s.kind == SymbolKind::Enum)
    );
    assert!(
        status_file.symbols.iter().any(|s| s.name == "canLogin"
            && s.kind == SymbolKind::Method
            && s.parent.as_deref() == Some("Status")),
        "missing enum method `canLogin`: {:?}",
        status_file.symbols
    );

    let record_file = index.get("src/main/java/com/acme/UserRecord.java").unwrap();
    assert!(
        record_file
            .symbols
            .iter()
            .any(|s| s.name == "UserRecord" && s.kind == SymbolKind::Class)
    );
    assert!(
        record_file.symbols.iter().any(|s| s.name == "UserRecord"
            && s.kind == SymbolKind::Method
            && s.parent.as_deref() == Some("UserRecord")),
        "missing Java record compact constructor `UserRecord`: {:?}",
        record_file.symbols
    );
    assert!(
        record_file
            .symbols
            .iter()
            .any(|s| s.name == "isActive" && s.kind == SymbolKind::Method)
    );

    // Repo map ranks main Java types ahead of src/test/* files.
    let map = build_repo_map(&index, &RepoMapOptions::default());
    assert!(map.content.contains("Repository.java"), "{}", map.content);
    assert!(map.content.contains("UserRecord.java"), "{}", map.content);
    let test_pos = map
        .ranked_files
        .iter()
        .position(|f| f.path.ends_with("UserServiceTest.java"))
        .unwrap();
    assert!(
        test_pos >= 3,
        "expected Java test file downweighted: {:?}",
        map.ranked_files
    );

    // Structural tools work identically on Java.
    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci =
        CodeIntel::with_lsp_manager(dir.path(), guard.clone(), CodeIntelConfig::default(), None)
            .unwrap();
    let mut reg = Registry::new();
    ci.register_tools(&mut reg, &Prompts::builtin(), 30);

    let def = reg
        .get("find_definition")
        .unwrap()
        .run(json!({"symbol": "Repository", "kind": "interface"}))
        .await
        .unwrap();
    assert!(def.contains("Repository.java"), "{def}");

    let refs = reg
        .get("find_references")
        .unwrap()
        .run(json!({"symbol": "Repository"}))
        .await
        .unwrap();
    assert!(refs.contains("UserService.java"), "{refs}");
}

#[tokio::test]
async fn c_and_cpp_headers_namespaces_templates_macros_and_repo_map() {
    let dir = TempDir::new().unwrap();
    write_file(
        dir.path(),
        "include/engine.h",
        r#"#ifndef ENGINE_H
#define ENGINE_H

#define MAX_CONNS 64
#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))

typedef struct EngineCtx {
    int fd;
} EngineCtx, *EngineCtxPtr;

enum EngineState {
    ENGINE_IDLE = 0,
    ENGINE_RUNNING = 1
};

int engine_run(EngineCtx *ctx);

#endif
"#,
    );
    write_file(
        dir.path(),
        "src/engine.c",
        r#"#include "engine.h"

static int validate_ctx(EngineCtx *ctx) {
    return ctx != NULL && ctx->fd < MAX_CONNS;
}

int engine_run(EngineCtx *ctx) {
    if (!validate_ctx(ctx)) {
        return -1;
    }
    return CLAMP(ctx->fd, 0, MAX_CONNS);
}
"#,
    );
    write_file(
        dir.path(),
        "include/router.h",
        r#"#ifndef ROUTER_H
#define ROUTER_H

#include "engine.h"

namespace net {

using RouteId = unsigned long;

template <typename T>
// Dispatches typed requests through the engine.
class Router {
public:
    explicit Router(EngineCtx *ctx);
    RouteId dispatch(const T &req);
};

template <typename T>
requires (sizeof(T) > 0)
RouteId hash_route(const T &req) {
    return static_cast<RouteId>(sizeof(req));
}

} // namespace net

#endif
"#,
    );
    write_file(
        dir.path(),
        "src/router.cpp",
        r#"#include "router.h"

namespace net {

template <typename T>
RouteId Router<T>::dispatch(const T &req) {
    EngineCtx ctx{0};
    return static_cast<RouteId>(engine_run(&ctx));
}

} // namespace net

extern "C" void bridge_init(EngineCtx *ctx) {
    engine_run(ctx);
}
"#,
    );
    write_file(
        dir.path(),
        "tests/router_test.cpp",
        r#"#include "router.h"

void test_dispatch() {
    EngineCtx ctx{1};
    engine_run(&ctx);
}
"#,
    );

    let index = CodeIndex::build(dir.path()).unwrap();
    assert_eq!(index.stats().files_indexed, 5);

    let eng_h = index.get("include/engine.h").unwrap();
    assert_eq!(eng_h.language, Language::C);
    // Include guard `#define ENGINE_H` has no value and should be skipped.
    assert!(
        !eng_h.symbols.iter().any(|s| s.name == "ENGINE_H"),
        "include guard should be ignored: {:?}",
        eng_h.symbols
    );
    for (name, kind) in [
        ("MAX_CONNS", SymbolKind::Macro),
        ("CLAMP", SymbolKind::Macro),
        ("EngineCtx", SymbolKind::Struct),
        ("EngineCtx", SymbolKind::TypeAlias),
        ("EngineCtxPtr", SymbolKind::TypeAlias),
        ("EngineState", SymbolKind::Enum),
        ("engine_run", SymbolKind::Function),
    ] {
        assert!(
            eng_h
                .symbols
                .iter()
                .any(|s| s.name == name && s.kind == kind),
            "missing C header symbol `{name}` ({kind}): {:?}",
            eng_h.symbols
        );
    }

    let eng_c = index.get("src/engine.c").unwrap();
    assert_eq!(eng_c.language, Language::C);
    assert!(
        eng_c
            .symbols
            .iter()
            .any(|s| s.name == "validate_ctx" && s.kind == SymbolKind::Function)
    );
    assert!(
        eng_c
            .symbols
            .iter()
            .any(|s| s.name == "engine_run" && s.kind == SymbolKind::Function)
    );

    // `.h` header containing C++ namespace, template class, and `using` alias parses cleanly via tree-sitter-cpp.
    let router_h = index.get("include/router.h").unwrap();
    for (name, kind) in [
        ("net", SymbolKind::Module),
        ("RouteId", SymbolKind::TypeAlias),
        ("Router", SymbolKind::Class),
        ("dispatch", SymbolKind::Method),
        ("hash_route", SymbolKind::Function),
    ] {
        assert!(
            router_h
                .symbols
                .iter()
                .any(|s| s.name == name && s.kind == kind),
            "missing C++ `.h` symbol `{name}` ({kind}): {:?}",
            router_h.symbols
        );
    }

    let router_cpp = index.get("src/router.cpp").unwrap();
    assert_eq!(router_cpp.language, Language::Cpp);
    assert!(
        router_cpp
            .symbols
            .iter()
            .any(|s| s.name == "dispatch" && s.kind == SymbolKind::Method),
        "missing out-of-line C++ method `dispatch`: {:?}",
        router_cpp.symbols
    );
    assert!(
        router_cpp
            .symbols
            .iter()
            .any(|s| s.name == "bridge_init" && s.kind == SymbolKind::Function),
        "missing extern \"C\" function `bridge_init`: {:?}",
        router_cpp.symbols
    );

    // Repo map ranks include/engine.h centrally and downweights tests/router_test.cpp.
    let map = build_repo_map(&index, &RepoMapOptions::default());
    assert!(map.content.contains("include/engine.h"), "{}", map.content);
    assert!(map.content.contains("include/router.h"), "{}", map.content);
    assert_eq!(map.ranked_files[0].path, Path::new("include/engine.h"));
    let test_pos = map
        .ranked_files
        .iter()
        .position(|f| f.path == Path::new("tests/router_test.cpp"))
        .unwrap();
    assert!(
        test_pos >= 3,
        "expected C++ test file downweighted: {:?}",
        map.ranked_files
    );

    // Structural tools find definitions and cross-file C/C++ references.
    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci =
        CodeIntel::with_lsp_manager(dir.path(), guard.clone(), CodeIntelConfig::default(), None)
            .unwrap();
    let mut reg = Registry::new();
    ci.register_tools(&mut reg, &Prompts::builtin(), 30);

    let refs = reg
        .get("find_references")
        .unwrap()
        .run(json!({"symbol": "EngineCtx"}))
        .await
        .unwrap();
    assert!(refs.contains("src/engine.c"), "{refs}");
    assert!(refs.contains("include/router.h"), "{refs}");
    assert!(refs.contains("src/router.cpp"), "{refs}");
}

#[tokio::test]
async fn javascript_and_jsx_esm_commonjs_tools_and_repo_map() {
    let dir = TempDir::new().unwrap();
    write_file(
        dir.path(),
        "src/store.mjs",
        r#"export class Store {
    constructor(name) {
        this.name = name;
    }
    fetchItems() {
        return [];
    }
}

export const createStore = (name) => new Store(name);

export default class DefaultStore {
    ping() {
        return true;
    }
}

export function initStore(name) {
    return createStore(name);
}
"#,
    );
    write_file(
        dir.path(),
        "src/legacy.cjs",
        r#"exports.parseRecord = (raw) => JSON.parse(raw);
module.exports.MAX_BATCH = 50;
"#,
    );
    write_file(
        dir.path(),
        "src/App.jsx",
        r#"import { initStore, createStore } from "./store.mjs";
import { parseRecord } from "./legacy.cjs";

export function App({ raw }) {
    const store = initStore("main");
    const items = store.fetchItems();
    const rec = parseRecord(raw);
    const label = `store:${store.name}:${rec}`;
    return <div>{label}{items.length}</div>;
}
"#,
    );
    write_file(
        dir.path(),
        "src/store.test.js",
        r#"import { createStore } from "./store.mjs";
const s = createStore("t");
s.fetchItems();
"#,
    );

    let index = CodeIndex::build(dir.path()).unwrap();
    assert_eq!(index.stats().files_indexed, 4);

    let store = index.get("src/store.mjs").unwrap();
    assert_eq!(store.language, Language::JavaScript);
    for (name, kind) in [
        ("Store", SymbolKind::Class),
        ("fetchItems", SymbolKind::Method),
        ("createStore", SymbolKind::Function),
        ("DefaultStore", SymbolKind::Class),
        ("ping", SymbolKind::Method),
        ("initStore", SymbolKind::Function),
    ] {
        assert!(
            store
                .symbols
                .iter()
                .any(|s| s.name == name && s.kind == kind),
            "missing JS symbol `{name}` ({kind}): {:?}",
            store.symbols
        );
    }

    let cjs = index.get("src/legacy.cjs").unwrap();
    assert_eq!(cjs.language, Language::JavaScript);
    for (name, kind) in [
        ("parseRecord", SymbolKind::Function),
        ("MAX_BATCH", SymbolKind::Const),
    ] {
        assert!(
            cjs.symbols.iter().any(|s| s.name == name && s.kind == kind),
            "missing CommonJS symbol `{name}` ({kind}): {:?}",
            cjs.symbols
        );
    }

    let jsx = index.get("src/App.jsx").unwrap();
    assert_eq!(jsx.language, Language::JavaScript);
    assert!(
        jsx.symbols
            .iter()
            .any(|s| s.name == "App" && s.kind == SymbolKind::Function)
    );
    assert!(
        jsx.references
            .iter()
            .any(|r| r.name(&jsx.source) == "fetchItems"),
        "missing JS method call ref `fetchItems`: {:?}",
        jsx.references
    );
    assert!(
        jsx.references.iter().any(|r| r.name(&jsx.source) == "rec"),
        "missing template string interpolation ref `rec`"
    );

    let map = build_repo_map(&index, &RepoMapOptions::default());
    assert!(map.content.contains("src/store.mjs"), "{}", map.content);
    let test_pos = map
        .ranked_files
        .iter()
        .position(|f| f.path == Path::new("src/store.test.js"))
        .unwrap();
    assert!(
        test_pos >= 2,
        "expected JS test file downweighted: {:?}",
        map.ranked_files
    );

    let guard = PathGuard::default_for(dir.path()).unwrap();
    let ci =
        CodeIntel::with_lsp_manager(dir.path(), guard.clone(), CodeIntelConfig::default(), None)
            .unwrap();
    let mut reg = Registry::new();
    ci.register_tools(&mut reg, &Prompts::builtin(), 30);

    let def = reg
        .get("find_definition")
        .unwrap()
        .run(json!({"symbol": "parseRecord"}))
        .await
        .unwrap();
    assert!(def.contains("src/legacy.cjs"), "{def}");
}
