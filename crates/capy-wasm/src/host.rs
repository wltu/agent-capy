use crate::manifest::sha256_hex;
use crate::sandbox::{SandboxError, WasmCapabilities};
use capy_core::tool::{ToolError, sanitize_object_schema};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder, Trap};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

const EPOCH_TICK_MS: u64 = 50;
const METADATA_MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const METADATA_MAX_FUEL: u64 = 500_000_000;
const METADATA_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_TABLES: usize = 64;
const MAX_TABLE_ELEMENTS: usize = 200_000;
const MAX_INSTANCES: usize = 64;
const MAX_MEMORIES: usize = 16;

wasmtime::component::bindgen!({
    path: "wit/capy-tools.wit",
    world: "tool",
    exports: {
        default: async,
    },
});

#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error("failed to initialize wasmtime engine: {0}")]
    EngineInit(String),
    #[error("failed to compile WASM component: {0}")]
    Compile(String),
    #[error("failed to instantiate WASM component: {0}")]
    Instantiate(String),
    #[error("failed to inspect WASM tool metadata: {0}")]
    Metadata(String),
    #[error("WASM tool exported invalid JSON schema: {0}")]
    InvalidSchema(String),
    #[error(transparent)]
    Sandbox(#[from] SandboxError),
}

#[derive(Debug, Clone)]
pub struct WasmToolMetadata {
    pub description: String,
    pub parameters: Value,
    pub guest_is_read_only: bool,
}

#[derive(Debug, Clone)]
pub struct CompiledComponent {
    pub component: Component,
    pub cache_hit: bool,
    pub compile_ms: u64,
}

struct StoreState {
    tool_name: String,
    wasi: WasiCtx,
    table: ResourceTable,
    limits: StoreLimits,
}

impl WasiView for StoreState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

impl capy::tools::host::Host for StoreState {
    fn log(&mut self, level: String, msg: String) {
        let tool = self.tool_name.as_str();
        match level.to_ascii_lowercase().as_str() {
            "error" => tracing::error!(wasm_tool = %tool, "{msg}"),
            "warn" | "warning" => tracing::warn!(wasm_tool = %tool, "{msg}"),
            "info" => tracing::info!(wasm_tool = %tool, "{msg}"),
            "trace" => tracing::trace!(wasm_tool = %tool, "{msg}"),
            _ => tracing::debug!(wasm_tool = %tool, "{msg}"),
        }
    }
}

/// Shared Wasmtime host engine with background epoch ticker and optional on-disk precompile cache.
pub struct WasmHost {
    engine: Engine,
    linker: Linker<StoreState>,
    cache_dir: Option<PathBuf>,
    stop_ticker: Arc<AtomicBool>,
}

impl Drop for WasmHost {
    fn drop(&mut self) {
        self.stop_ticker.store(true, Ordering::Relaxed);
    }
}

impl WasmHost {
    pub fn new() -> Result<Self, HostError> {
        Self::with_cache_dir(default_cache_dir())
    }

    pub fn with_cache_dir(cache_dir: Option<PathBuf>) -> Result<Self, HostError> {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);
        config.wasm_component_model(true);

        let engine = Engine::new(&config).map_err(|e| HostError::EngineInit(e.to_string()))?;
        let mut linker = Linker::<StoreState>::new(&engine);
        wasmtime_wasi::p2::add_to_linker_async(&mut linker)
            .map_err(|e| HostError::EngineInit(e.to_string()))?;
        Tool::add_to_linker::<_, wasmtime::component::HasSelf<_>>(&mut linker, |state| state)
            .map_err(|e| HostError::EngineInit(e.to_string()))?;

        let stop_ticker = Arc::new(AtomicBool::new(false));
        let ticker_engine = engine.clone();
        let ticker_stop = Arc::clone(&stop_ticker);
        std::thread::Builder::new()
            .name("capy-wasm-epoch".into())
            .spawn(move || {
                while !ticker_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(EPOCH_TICK_MS));
                    ticker_engine.increment_epoch();
                }
            })
            .map_err(|e| HostError::EngineInit(format!("failed to spawn epoch ticker: {e}")))?;

        Ok(Self {
            engine,
            linker,
            cache_dir,
            stop_ticker,
        })
    }

    /// Compiles a `.wasm` component, using the on-disk precompile cache when available.
    pub fn compile_component(&self, wasm_bytes: &[u8]) -> Result<CompiledComponent, HostError> {
        let started = Instant::now();
        let key = sha256_hex(wasm_bytes);

        if let Some(cache_path) = self.cache_path_for(&key)
            && is_safe_cache_file(&cache_path)
        {
            // SAFETY: Cache files are written atomically by this host into a 0700 user-private
            // cache directory, keyed by sha256(wasm) + engine compatibility hash + arch/os,
            // and verified above to be a regular non-symlink file owned by this user and
            // not writable by group or others.
            if let Ok(component) = unsafe { Component::deserialize_file(&self.engine, &cache_path) }
            {
                return Ok(CompiledComponent {
                    component,
                    cache_hit: true,
                    compile_ms: started.elapsed().as_millis() as u64,
                });
            }
            let _ = std::fs::remove_file(&cache_path);
        }

        if let Some(cache_path) = self.cache_path_for(&key) {
            let serialized = self
                .engine
                .precompile_component(wasm_bytes)
                .map_err(|e| HostError::Compile(e.to_string()))?;
            if let Some(parent) = cache_path.parent() {
                let _ = ensure_private_cache_dir(parent);
            }
            let _ = capy_tools::write_atomic(&cache_path, &serialized);
            // SAFETY: `serialized` was just produced by `self.engine.precompile_component`.
            let component = unsafe { Component::deserialize(&self.engine, &serialized) }
                .map_err(|e| HostError::Compile(e.to_string()))?;
            return Ok(CompiledComponent {
                component,
                cache_hit: false,
                compile_ms: started.elapsed().as_millis() as u64,
            });
        }

        let component = Component::new(&self.engine, wasm_bytes)
            .map_err(|e| HostError::Compile(e.to_string()))?;
        Ok(CompiledComponent {
            component,
            cache_hit: false,
            compile_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Instantiates a component with ZERO filesystem/network capabilities under tight limits
    /// to read its `name`, `description`, `schema`, and `is-read-only` exports.
    pub async fn inspect_metadata(
        &self,
        component: &Component,
        tool_name: &str,
    ) -> Result<WasmToolMetadata, HostError> {
        let wasi = WasiCtxBuilder::new().build();
        let limits = StoreLimitsBuilder::new()
            .memory_size(METADATA_MAX_MEMORY_BYTES)
            .tables(MAX_TABLES)
            .table_elements(MAX_TABLE_ELEMENTS)
            .instances(MAX_INSTANCES)
            .memories(MAX_MEMORIES)
            .build();
        let state = StoreState {
            tool_name: tool_name.to_string(),
            wasi,
            table: ResourceTable::new(),
            limits,
        };

        let mut store = Store::new(&self.engine, state);
        store.limiter(|s| &mut s.limits);
        store
            .set_fuel(METADATA_MAX_FUEL)
            .map_err(|e| HostError::Metadata(e.to_string()))?;
        store.set_epoch_deadline(1);
        store.epoch_deadline_async_yield_and_update(1);

        let fut = async {
            let instance = Tool::instantiate_async(&mut store, component, &self.linker)
                .await
                .map_err(|e| HostError::Instantiate(e.to_string()))?;
            let _ = instance
                .call_name(&mut store)
                .await
                .map_err(|e| HostError::Metadata(format!("name(): {e}")))?;
            let description = instance
                .call_description(&mut store)
                .await
                .map_err(|e| HostError::Metadata(format!("description(): {e}")))?;
            let schema_raw = instance
                .call_schema(&mut store)
                .await
                .map_err(|e| HostError::Metadata(format!("schema(): {e}")))?;
            let guest_is_read_only = instance
                .call_is_read_only(&mut store)
                .await
                .map_err(|e| HostError::Metadata(format!("is-read-only(): {e}")))?;
            Ok::<_, HostError>((description, schema_raw, guest_is_read_only))
        };

        let (description, schema_raw, guest_is_read_only) =
            tokio::time::timeout(METADATA_TIMEOUT, fut)
                .await
                .map_err(|_| {
                    HostError::Metadata(format!(
                        "timed out after {}s reading metadata exports",
                        METADATA_TIMEOUT.as_secs()
                    ))
                })??;

        let mut parameters: Value = serde_json::from_str(&schema_raw)
            .map_err(|e| HostError::InvalidSchema(format!("not valid JSON: {e}")))?;
        if !parameters.is_object() {
            return Err(HostError::InvalidSchema(
                "schema root must be a JSON object".into(),
            ));
        }
        sanitize_object_schema(&mut parameters);

        Ok(WasmToolMetadata {
            description,
            parameters,
            guest_is_read_only,
        })
    }

    /// Executes `run(args_json)` in a fresh `Store` + component instance with strict
    /// capability preopens, network rules, memory limiter, fuel budget, and epoch timeout.
    pub async fn run_component(
        &self,
        component: &Component,
        tool_name: &str,
        caps: &WasmCapabilities,
        args_json: &str,
    ) -> Result<String, ToolError> {
        let (wasi, stdout, stderr) = caps
            .build_wasi_ctx()
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        let limits = StoreLimitsBuilder::new()
            .memory_size(caps.max_memory_bytes)
            .tables(MAX_TABLES)
            .table_elements(MAX_TABLE_ELEMENTS)
            .instances(MAX_INSTANCES)
            .memories(MAX_MEMORIES)
            .build();

        let state = StoreState {
            tool_name: tool_name.to_string(),
            wasi,
            table: ResourceTable::new(),
            limits,
        };
        let mut store = Store::new(&self.engine, state);
        store.limiter(|s| &mut s.limits);
        store
            .set_fuel(caps.max_fuel)
            .map_err(|e| ToolError::Execution(format!("failed to set WASM fuel: {e}")))?;
        store.set_epoch_deadline(1);
        store.epoch_deadline_async_yield_and_update(1);

        let args = args_json.to_string();
        let timeout = caps.timeout;
        let max_mb = caps.max_memory_bytes / (1024 * 1024);

        let exec = async {
            let instance = Tool::instantiate_async(&mut store, component, &self.linker)
                .await
                .map_err(|e| classify_wasm_error(tool_name, e, timeout, max_mb))?;
            let result = instance
                .call_run(&mut store, &args)
                .await
                .map_err(|e| classify_wasm_error(tool_name, e, timeout, max_mb))?;
            Ok::<_, ToolError>(result)
        };

        let outcome = tokio::time::timeout(timeout, exec)
            .await
            .map_err(|_| ToolError::Timeout(timeout))?;

        let out_bytes = stdout.contents();
        if !out_bytes.is_empty() {
            let text = String::from_utf8_lossy(&out_bytes);
            tracing::debug!(wasm_tool = %tool_name, stream = "stdout", "{text}");
        }
        let err_bytes = stderr.contents();
        if !err_bytes.is_empty() {
            let text = String::from_utf8_lossy(&err_bytes);
            tracing::debug!(wasm_tool = %tool_name, stream = "stderr", "{text}");
        }

        match outcome? {
            Ok(output) => Ok(output),
            Err(guest_err) => Err(ToolError::Execution(format!(
                "WASM tool `{tool_name}` returned error: {guest_err}"
            ))),
        }
    }

    fn cache_path_for(&self, wasm_sha256: &str) -> Option<PathBuf> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let dir = self.cache_dir.as_ref()?;
        let mut hasher = DefaultHasher::new();
        self.engine
            .precompile_compatibility_hash()
            .hash(&mut hasher);
        let compat_hash = hasher.finish();
        let name = format!(
            "{wasm_sha256}-{compat_hash:016x}-{}-{}.cwasm",
            std::env::consts::ARCH,
            std::env::consts::OS
        );
        Some(dir.join(name))
    }

    pub fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }
}

fn ensure_private_cache_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn is_safe_cache_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let uid = unsafe { libc::geteuid() };
        if meta.uid() != uid || (meta.mode() & 0o022) != 0 {
            return false;
        }
    }
    true
}

fn classify_wasm_error(
    tool_name: &str,
    err: wasmtime::Error,
    timeout: Duration,
    max_mb: usize,
) -> ToolError {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        return match trap {
            Trap::OutOfFuel => ToolError::Execution(format!(
                "WASM tool `{tool_name}` exceeded its CPU fuel budget and was terminated"
            )),
            Trap::Interrupt => ToolError::Timeout(timeout),
            Trap::UnreachableCodeReached => ToolError::Execution(format!(
                "WASM tool `{tool_name}` trapped (panic or unreachable instruction)"
            )),
            Trap::StackOverflow => ToolError::Execution(format!(
                "WASM tool `{tool_name}` exceeded its call stack limit"
            )),
            Trap::MemoryOutOfBounds => ToolError::Execution(format!(
                "WASM tool `{tool_name}` accessed memory out of bounds"
            )),
            other => ToolError::Execution(format!("WASM tool `{tool_name}` trapped: {other}")),
        };
    }

    let msg = format!("{err:#}");
    let lower = msg.to_ascii_lowercase();
    if lower.contains("out of fuel") {
        return ToolError::Execution(format!(
            "WASM tool `{tool_name}` exceeded its CPU fuel budget and was terminated"
        ));
    }
    if lower.contains("epoch") || lower.contains("interrupt") {
        return ToolError::Timeout(timeout);
    }
    if lower.contains("memory")
        && (lower.contains("limit") || lower.contains("grow") || lower.contains("alloc"))
        || lower.contains("resource limiter")
    {
        return ToolError::Execution(format!(
            "WASM tool `{tool_name}` exceeded its {max_mb} MB memory limit and was terminated"
        ));
    }
    ToolError::Execution(format!("WASM tool `{tool_name}` failed: {msg}"))
}

fn default_cache_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("capy").join("wasm-cache"));
    }
    capy_core::config::user_data_dir().map(|d| d.join("wasm-cache"))
}
