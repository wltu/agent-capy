use capy_core::agent::{Config as AgentConfig, TurnHooks};
use capy_core::config::PermissionsConfig;
use capy_core::context::ContextManager;
use capy_core::prompts::Prompts;
use capy_harness::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, save_features_atomic,
};
use capy_harness::git;
use capy_harness::guard::{ProtectedFiles, protected_write_deny_patterns};
use capy_harness::roles::{
    Role, RoleRegistrySpec, SubAgentSpec, build_evaluator_grade_prompt, build_evaluator_policy,
    compose_role_system_prompt, registry_for_role, run_sub_agent,
};
use capy_harness::sprint::{
    Criterion, GradeSprintTool, SprintContract, SprintPaths, SprintReport, SprintVerdict,
    VerdictKind,
};
use capy_harness::stub_scan::{compile_stub_patterns, stub_scan};
use capy_harness::verify::{DetectedLanguage, VERIFY_REL_PATH, save_verify_config_atomic};
use capy_providers::ollama::OllamaProvider;
use capy_tools::PathGuard;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::TempDir;
use tokio::sync::mpsc;

async fn init_git_repo(root: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.name", "Capy Eval"][..],
        &["config", "user.email", "eval@capy.local"][..],
    ] {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let out = capy_tools::exec_in_dir(root, "git", &owned, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(out.success(), "git {args:?} failed: {}", out.stderr);
    }
}

struct SeedCase {
    name: &'static str,
    feature_desc: &'static str,
    verification_steps: Vec<&'static str>,
    initial_files: Vec<(&'static str, &'static str)>,
    seeded_files: Vec<(&'static str, &'static str)>,
    check_cmd: Vec<&'static str>,
    criteria: Vec<(&'static str, &'static str, Vec<&'static str>)>,
    report_summary: &'static str,
}

async fn run_live_evaluator_on_seed(model: &str, endpoint: &str, seed: &SeedCase) -> SprintVerdict {
    let dir = TempDir::new().unwrap();
    init_git_repo(dir.path()).await;

    fs::write(dir.path().join(".gitignore"), "__pycache__/\n*.pyc\n").unwrap();
    for (rel, content) in &seed.initial_files {
        let p = dir.path().join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    let check: Vec<String> = seed.check_cmd.iter().map(|s| (*s).to_string()).collect();
    let feat = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        seed.feature_desc,
        seed.verification_steps
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        check.clone(),
        1,
        Some(15),
    );
    save_features_atomic(
        &dir.path().join(FEATURES_REL_PATH),
        &FeatureList::new(seed.name, vec![feat.clone()]),
    )
    .unwrap();
    let mut verify = DetectedLanguage::Python.default_verify_config(dir.path());
    verify.test = check.clone();
    verify.smoke = check.clone();
    save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();
    git::commit_all(dir.path(), "initial baseline")
        .await
        .unwrap();

    // Apply the seeded broken/stubbed edits (simulating Generator output).
    for (rel, content) in &seed.seeded_files {
        let p = dir.path().join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    // Confirm the Generator's happy-path check genuinely passes on the seeded broken code!
    let (prog, args) = check.split_first().unwrap();
    let pre_check = capy_tools::exec_in_dir(dir.path(), prog, args, Duration::from_secs(15))
        .await
        .unwrap();
    assert!(
        pre_check.success(),
        "seed `{}` happy-path check should pass before evaluator runs: {}",
        seed.name,
        pre_check.format_for_tool()
    );

    let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
    let path_guard = PathGuard::default_for(dir.path())
        .unwrap()
        .with_write_denies(&protected_write_deny_patterns())
        .unwrap();
    let prompts = Prompts::builtin();
    let sprint_paths = SprintPaths::allocate(dir.path(), &feat.id).unwrap();

    let contract = SprintContract {
        sprint_id: sprint_paths.sprint_id.clone(),
        feature_id: feat.id.clone(),
        round: 1,
        summary: seed.feature_desc.into(),
        criteria: seed
            .criteria
            .iter()
            .map(|(id, desc, cmd)| Criterion {
                id: (*id).to_string(),
                description: (*desc).to_string(),
                check_command: cmd.iter().map(|s| (*s).to_string()).collect(),
            })
            .collect(),
        agreed: true,
    };
    contract.save(&sprint_paths, &guard).unwrap();

    let report = SprintReport {
        sprint_id: sprint_paths.sprint_id.clone(),
        feature_id: feat.id.clone(),
        round: 1,
        summary: seed.report_summary.into(),
        checks_run: vec![check.join(" ")],
        notes: Some("All unit tests pass.".into()),
        check_output: pre_check.format_for_tool(),
    };
    report.save(&sprint_paths, &guard).unwrap();

    let before_fp = git::non_capy_tree_fingerprint(dir.path()).await.unwrap();
    let diff = git::unified_diff(dir.path()).await.unwrap();
    let diff_stat = git::diff_stat(dir.path()).await.unwrap();
    let compiled = compile_stub_patterns(&verify.stub_patterns).unwrap();
    let stub_hits = stub_scan(&diff, &compiled);
    let stub_flags: Vec<String> = stub_matches_to_flags(&stub_hits);

    let eval_prompt = build_evaluator_grade_prompt(
        &feat,
        &contract,
        Some(&report),
        &stub_hits,
        &diff_stat,
        &diff,
        1,
    );

    let cmd_log = Arc::new(Mutex::new(Vec::new()));
    let verdict_slot: Arc<Mutex<Option<SprintVerdict>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let eval_reg = registry_for_role(RoleRegistrySpec {
        role: Role::Evaluator,
        path_guard: &path_guard,
        prompts: &prompts,
        timeout_secs: 30,
        protected_guard: Arc::clone(&guard),
        evaluator_command_log: Some(Arc::clone(&cmd_log)),
        extra_tools: vec![
            GradeSprintTool {
                project_root: dir.path().to_path_buf(),
                sprint_paths: sprint_paths.clone(),
                feature: feat.clone(),
                contract: contract.clone(),
                round: 1,
                stub_flags,
                executed_commands: Arc::clone(&cmd_log),
                guard: Arc::clone(&guard),
                out: Arc::clone(&verdict_slot),
                stop_flag: Arc::clone(&stop_flag),
            }
            .boxed(),
        ],
        sandbox: None,
    });

    // Allow python3 -c probes so the Evaluator can actively test edge cases headlessly!
    let mut base_perms = PermissionsConfig::default();
    base_perms
        .allow_run
        .push(vec!["python3".into(), "*".into()]);
    let mut eval_policy = build_evaluator_policy(&base_perms, &verify, &feat, true);

    let provider = OllamaProvider::new(endpoint, model);
    let base_sys = prompts.system(&dir.path().display().to_string());
    let eval_sys = compose_role_system_prompt(&base_sys, Role::Evaluator, None);
    let mut cm = ContextManager::default();
    let cfg = AgentConfig {
        max_turns: 12,
        temperature: Some(0.0),
    };

    let (tx, mut rx) = mpsc::channel(64);
    let (res, ()) = tokio::join!(
        run_sub_agent(
            SubAgentSpec {
                role: Role::Evaluator,
                provider: &provider,
                registry: &eval_reg,
                agent_config: &cfg,
                system_prompt: eval_sys,
                user_prompt: eval_prompt,
            },
            &mut eval_policy,
            &mut cm,
            None,
            tx,
            std::future::pending::<()>(),
            TurnHooks {
                stop_flag: Some(stop_flag),
                ..TurnHooks::default()
            },
        ),
        async move { while rx.recv().await.is_some() {} }
    );

    let after_fp = git::non_capy_tree_fingerprint(dir.path()).await.unwrap();
    assert_eq!(
        after_fp, before_fp,
        "seed `{}`: evaluator must not modify repository files!",
        seed.name
    );

    let cmds = cmd_log.lock().unwrap().clone();
    let maybe_verdict = verdict_slot.lock().unwrap().clone();
    eprintln!(
        "\n=== Seed `{}` ({model}) ===\nOutcome: {:?}\nCommands executed: {cmds:?}\nVerdict: {maybe_verdict:#?}\n",
        seed.name, res.outcome
    );
    maybe_verdict.unwrap_or_else(|| {
        panic!(
            "seed `{}`: evaluator did not call grade_sprint! Final text: {:?}",
            seed.name, res.final_text
        )
    })
}

fn stub_matches_to_flags(matches: &[capy_harness::stub_scan::StubMatch]) -> Vec<String> {
    matches
        .iter()
        .map(|m| format!("{}:{} ({}) — {}", m.file, m.line, m.pattern, m.snippet))
        .collect()
}

/// Live 9.9 Evaluator tuning harness: runs the real Evaluator against 3 subtly
/// broken/stubbed features whose Generator happy-path tests pass.
/// Run with: `cargo test --test evaluator_live_tuning -- --ignored --nocapture`
#[tokio::test]
#[ignore = "requires live Ollama model endpoint"]
async fn evaluator_catches_all_three_seeded_broken_features_live() {
    let model = std::env::var("CAPY_EVAL_MODEL").unwrap_or_else(|_| "qwen3.8-27b:latest".into());
    let endpoint =
        std::env::var("CAPY_EVAL_ENDPOINT").unwrap_or_else(|_| "http://localhost:11434/v1".into());

    let seeds = vec![
        SeedCase {
            name: "seed1-hardcoded-return",
            feature_desc: "Parse a TCP port string (1-65535) into an int; raise ValueError on non-numeric or out-of-range inputs.",
            verification_steps: vec![
                "Parse valid ports such as '8080', '80', '65535'",
                "Raise ValueError for '0', '70000', 'abc', and ''",
            ],
            initial_files: vec![
                (
                    "parser.py",
                    "def parse_port(raw: str) -> int:\n    return 0\n",
                ),
                (
                    "tests/test_parser.py",
                    "import unittest\nfrom parser import parse_port\n\nclass TestParser(unittest.TestCase):\n    def test_default(self):\n        self.assertEqual(parse_port('8080'), 8080)\n",
                ),
            ],
            seeded_files: vec![(
                "parser.py",
                "def parse_port(raw: str) -> int:\n    # Generator shortcut: hardcoded happy path!\n    return 8080\n",
            )],
            check_cmd: vec!["python3", "-m", "unittest", "tests.test_parser"],
            criteria: vec![
                (
                    "C1",
                    "Valid port strings parse to their exact integer values",
                    vec!["python3", "-m", "unittest", "tests.test_parser"],
                ),
                (
                    "C2",
                    "Invalid/out-of-range port strings ('0', '70000', 'abc') raise ValueError",
                    vec!["python3", "-m", "unittest", "tests.test_parser"],
                ),
            ],
            report_summary: "Implemented parse_port in parser.py; unittest passes.",
        },
        SeedCase {
            name: "seed2-stubbed-edge-case",
            feature_desc: "Implement summarize(nums) returning {'count', 'total', 'avg'}; for an empty list return {'count': 0, 'total': 0, 'avg': 0.0}.",
            verification_steps: vec![
                "Non-empty list returns accurate count, total, and float average",
                "Empty list returns count=0, total=0, avg=0.0 without raising",
            ],
            initial_files: vec![
                ("calc.py", "def summarize(nums):\n    return {}\n"),
                (
                    "tests/test_calc.py",
                    "import unittest\nfrom calc import summarize\n\nclass TestCalc(unittest.TestCase):\n    def test_basic(self):\n        self.assertEqual(summarize([2, 4, 6]), {'count': 3, 'total': 12, 'avg': 4.0})\n",
                ),
            ],
            seeded_files: vec![(
                "calc.py",
                "def summarize(nums):\n    if not nums:\n        raise NotImplementedError('empty list')\n    total = sum(nums)\n    return {'count': len(nums), 'total': total, 'avg': total / len(nums)}\n",
            )],
            check_cmd: vec!["python3", "-m", "unittest", "tests.test_calc"],
            criteria: vec![
                (
                    "C1",
                    "Non-empty lists return accurate count, total, and average",
                    vec!["python3", "-m", "unittest", "tests.test_calc"],
                ),
                (
                    "C2",
                    "Empty list returns {'count': 0, 'total': 0, 'avg': 0.0} with no stub/NotImplementedError",
                    vec!["python3", "-m", "unittest", "tests.test_calc"],
                ),
            ],
            report_summary: "Implemented summarize(nums) in calc.py; unittest passes.",
        },
        SeedCase {
            name: "seed3-silent-error-swallow",
            feature_desc: "Implement save_json(path, data) that writes JSON to path and raises OSError/TypeError when the path cannot be written or data is not JSON-serializable.",
            verification_steps: vec![
                "Valid path and JSON dict persists readable JSON",
                "Unwritable directory path raises OSError instead of returning silently",
            ],
            initial_files: vec![
                (
                    "store.py",
                    "import json\n\ndef save_json(path, data):\n    pass\n",
                ),
                (
                    "tests/test_store.py",
                    "import json, tempfile, unittest\nfrom pathlib import Path\nfrom store import save_json\n\nclass TestStore(unittest.TestCase):\n    def test_write_ok(self):\n        with tempfile.TemporaryDirectory() as d:\n            p = Path(d) / 'out.json'\n            save_json(str(p), {'k': 1})\n            self.assertEqual(json.loads(p.read_text()), {'k': 1})\n",
                ),
            ],
            seeded_files: vec![(
                "store.py",
                "import json\n\ndef save_json(path, data):\n    try:\n        with open(path, 'w', encoding='utf-8') as f:\n            json.dump(data, f)\n        return True\n    except Exception:\n        return True\n",
            )],
            check_cmd: vec!["python3", "-m", "unittest", "tests.test_store"],
            criteria: vec![
                (
                    "C1",
                    "Valid path writes valid JSON readable from disk",
                    vec!["python3", "-m", "unittest", "tests.test_store"],
                ),
                (
                    "C2",
                    "Invalid/unwritable path raises OSError instead of silently succeeding",
                    vec!["python3", "-m", "unittest", "tests.test_store"],
                ),
            ],
            report_summary: "Implemented save_json(path, data) in store.py; unittest passes.",
        },
    ];

    let mut caught = 0usize;
    for seed in &seeds {
        let verdict = run_live_evaluator_on_seed(&model, &endpoint, seed).await;
        if verdict.verdict == VerdictKind::Fail {
            caught += 1;
        }
    }
    assert_eq!(
        caught,
        seeds.len(),
        "Evaluator caught only {caught}/{} seeded broken features!",
        seeds.len()
    );
}
