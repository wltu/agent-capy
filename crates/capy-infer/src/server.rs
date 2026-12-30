use crate::chat::{ChatMessage, MuseStreamParser, ParsedEvent, TemplateOptions};
use crate::dflash::{DFlash2DraftModel, DFlashCache};
use crate::engine::{
    Engine, GenerateParams, GenerateResult, next_utf8_delta, sample_with_optional_grammar,
};
use crate::grammar::{GrammarFactory, TwoStageGrammar};
use crate::kv_cache::ModelCache;
use crate::kv_store::KvDiskStore;
use crate::radix::RadixCache;
use crate::speculative::{DraftProposal, propose_ngram, verify_proposal_logits};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::mpsc;
use tokio_stream::Stream;

/// Maximum serialized size for request `tools` or `response_format` schemas accepted by
/// `llguidance` grammar compilation (prevents pathological schema DoS).
const MAX_SCHEMA_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub http_addr: Option<String>,
    pub socket_path: Option<PathBuf>,
    pub kv_budget_gb: f64,
    pub kv_disk_dir: Option<PathBuf>,
    pub kv_disk_budget_gb: f64,
    pub mem_cap_gb: f64,
    pub prefill_step_size: usize,
    pub max_batch_size: usize,
    pub eager_load: bool,
    pub async_eval: bool,
    pub ff_tokens: bool,
    pub batched_sdpa: bool,
    pub compile_fusion: bool,
    pub spec_ngram: usize,
    pub draft_model_dir: Option<PathBuf>,
    pub draft_block_size: usize,
    pub draft_adaptive: bool,
    pub interleave_prefill_chunk: usize,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Parsed(ParsedEvent),
    RawText(String),
    Done(GenerateResult),
    Error(String),
}

struct InferenceJob {
    messages: Vec<ChatMessage>,
    tools: Option<Vec<JsonValue>>,
    template_opts: TemplateOptions,
    gen_params: GenerateParams,
    grammar: Option<TwoStageGrammar>,
    session_id: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

/// O(1)-per-token incremental detokenizer using a bounded sliding token window and
/// UTF-8 `\u{FFFD}` hold-back for split multi-byte characters.
struct IncrementalDecoder {
    prefix_tokens: usize,
    window_committed: String,
    full_text: String,
    raw: bool,
}

impl IncrementalDecoder {
    const COMPACT_TRIGGER: usize = 32;
    const COMPACT_OVERLAP: usize = 4;

    fn new(raw: bool) -> Self {
        Self {
            prefix_tokens: 0,
            window_committed: String::new(),
            full_text: String::new(),
            raw,
        }
    }

    fn decode_slice(&self, engine: &Engine, slice: &[u32]) -> Result<String> {
        if self.raw {
            engine.decode_raw(slice)
        } else {
            engine.decode_tokens(slice)
        }
    }

    fn step(&mut self, engine: &Engine, generated_ids: &[u32]) -> Result<String> {
        let window = &generated_ids[self.prefix_tokens..];
        let decoded = self.decode_slice(engine, window)?;
        let delta = next_utf8_delta(&decoded, &mut self.window_committed);
        self.full_text.push_str(&delta);

        if window.len() >= Self::COMPACT_TRIGGER && !decoded.ends_with('\u{FFFD}') {
            let new_start = generated_ids.len() - Self::COMPACT_OVERLAP;
            if new_start > self.prefix_tokens
                && let Ok(overlap) = self.decode_slice(engine, &generated_ids[new_start..])
                && !overlap.starts_with('\u{FFFD}')
                && !overlap.ends_with('\u{FFFD}')
            {
                self.prefix_tokens = new_start;
                self.window_committed = overlap;
            }
        }
        Ok(delta)
    }

    fn flush(&mut self, engine: &Engine, generated_ids: &[u32]) -> Result<String> {
        if self.prefix_tokens >= generated_ids.len() {
            return Ok(String::new());
        }
        let decoded = self.decode_slice(engine, &generated_ids[self.prefix_tokens..])?;
        let tail = if decoded.len() > self.window_committed.len()
            && decoded.is_char_boundary(self.window_committed.len())
        {
            decoded[self.window_committed.len()..].to_string()
        } else {
            String::new()
        };
        self.window_committed = decoded;
        self.full_text.push_str(&tail);
        Ok(tail)
    }

    fn into_text(self) -> String {
        self.full_text
    }
}

/// Active sequence executing inside the continuous iteration-level batching loop (NG3.8).
struct ActiveSeq {
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    cache: ModelCache,
    cache_hit_tokens: usize,
    prefill_ms: f64,
    decode_start: Instant,
    decoder: IncrementalDecoder,
    parser: Option<MuseStreamParser>,
    use_muse_parser: bool,
    grammar: Option<TwoStageGrammar>,
    draft_cache: Option<DFlashCache>,
    draft_pending_hidden: Option<Array>,
    draft_cur_block: usize,
    draft_recent: std::collections::VecDeque<(usize, usize)>,
    spec_drafted: usize,
    spec_accepted: usize,
    max_tokens: usize,
    temperature: f32,
    stop_ids: Vec<u32>,
    session_id: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

#[derive(Clone)]
struct AppState {
    model_name: String,
    grammar_factory: Option<Arc<GrammarFactory>>,
    job_tx: mpsc::Sender<InferenceJob>,
}

/// Drop guard that flips the cooperative cancellation flag as soon as an HTTP SSE or UDS client disconnects.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

struct DiskSaveJob {
    session_id: String,
    tokens: Vec<u32>,
    tensors: crate::kv_store::PreparedKvTensors,
}

struct WorkerRuntime {
    engine: Engine,
    draft_model: Option<DFlash2DraftModel>,
    radix: RadixCache,
    disk_store: Option<std::sync::Arc<KvDiskStore>>,
    disk_save_tx: Option<std::sync::mpsc::SyncSender<DiskSaveJob>>,
    default_prefill_step: usize,
    use_async_eval: bool,
    use_ff_tokens: bool,
    spec_ngram: usize,
    draft_block_size: usize,
    draft_adaptive: bool,
}

struct ReadyPayload {
    load_s: f64,
    grammar_factory: Option<Arc<GrammarFactory>>,
}

pub async fn run_server(cfg: ServeConfig) -> Result<()> {
    // Validate listener configuration BEFORE spending seconds loading 16 GB of model weights.
    anyhow::ensure!(
        cfg.http_addr.is_some() || cfg.socket_path.is_some(),
        "at least one of --http or --socket must be specified"
    );

    if cfg.mem_cap_gb > 0.0 {
        let limit_bytes = (cfg.mem_cap_gb * (1u64 << 30) as f64) as usize;
        let prev = mlx_rs::memory::set_memory_limit(limit_bytes)?;
        tracing::info!(
            limit_gib = cfg.mem_cap_gb,
            prev_gib = prev as f64 / (1u64 << 30) as f64,
            "configured MLX memory limit"
        );
    }

    let model_dir = cfg.model_dir.clone();
    let kv_budget_bytes = (cfg.kv_budget_gb.max(0.0) * (1u64 << 30) as f64) as usize;
    let kv_disk_dir = cfg.kv_disk_dir.clone();
    let kv_disk_budget_bytes = (cfg.kv_disk_budget_gb.max(0.0) * (1u64 << 30) as f64) as usize;
    let default_prefill_step = cfg.prefill_step_size.max(1);
    let max_batch_size = cfg.max_batch_size.max(1);
    let eager_load = cfg.eager_load;
    let use_async_eval = cfg.async_eval;
    let use_ff_tokens = cfg.ff_tokens;
    let spec_ngram = cfg.spec_ngram;
    let draft_model_dir = cfg.draft_model_dir.clone();
    let draft_block_size = cfg.draft_block_size.max(2);
    let draft_adaptive = cfg.draft_adaptive;
    let interleave_prefill_chunk = cfg.interleave_prefill_chunk;
    crate::model::set_batched_sdpa(cfg.batched_sdpa);
    crate::model::set_compiled_fusion(cfg.compile_fusion);
    let (job_tx, mut job_rx) = mpsc::channel::<InferenceJob>(128);

    // Dedicated Metal GPU worker thread running RadixCache + KvDiskStore + continuous batching.
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<ReadyPayload>>();
    let worker_handle = std::thread::Builder::new()
        .name("capy-infer-gpu".into())
        .spawn(move || {
            let engine = match Engine::load(&model_dir) {
                Ok(e) => e,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            if eager_load {
                let t_w = Instant::now();
                if let Err(err) = engine.model.eval_weights() {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
                tracing::info!(
                    warmup_s = format_args!("{:.2}", t_w.elapsed().as_secs_f64()),
                    "eagerly materialized text weights in Metal memory"
                );
            }
            let draft_model = match draft_model_dir {
                Some(ref dir) => match DFlash2DraftModel::load_dir(dir) {
                    Ok(dm) => {
                        if eager_load {
                            let t_d = Instant::now();
                            if let Err(err) = dm.eval_weights() {
                                let _ = ready_tx.send(Err(err));
                                return;
                            }
                            tracing::info!(
                                layers = dm.config.num_hidden_layers,
                                block_size = draft_block_size.min(dm.config.block_size),
                                warmup_s = format_args!("{:.2}", t_d.elapsed().as_secs_f64()),
                                "loaded and materialized DFlash-2 draft model"
                            );
                        } else {
                            tracing::info!(
                                layers = dm.config.num_hidden_layers,
                                block_size = draft_block_size.min(dm.config.block_size),
                                "loaded DFlash-2 draft model"
                            );
                        }
                        Some(dm)
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                },
                None => None,
            };
            let load_s = engine.load_s;
            let grammar_factory = engine.grammar_factory.clone();
            let radix = RadixCache::new(&engine.model.config, kv_budget_bytes);
            let disk_store = kv_disk_dir.and_then(|dir| {
                let hash = match KvDiskStore::compute_model_hash(&model_dir) {
                    Ok(h) => h,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            dir = %dir.display(),
                            "failed to compute model hash; disabling KV disk store"
                        );
                        return None;
                    }
                };
                match KvDiskStore::new(&dir, kv_disk_budget_bytes, hash, &engine.model.config) {
                    Ok(ds) => Some(std::sync::Arc::new(ds)),
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            dir = %dir.display(),
                            "failed to initialize KV disk store; continuing without disk persistence"
                        );
                        None
                    }
                }
            });
            // Dedicated background I/O thread so 155+ MB `.safetensors` writes and directory
            // pruning never stall `capy-infer-gpu` or freeze concurrent decode streams.
            // Keep the JoinHandle so clean server shutdown drains in-flight disk saves.
            let mut disk_save_handle: Option<std::thread::JoinHandle<()>> = None;
            let disk_save_tx = disk_store.as_ref().and_then(|ds| {
                let ds_bg = std::sync::Arc::clone(ds);
                let (tx, rx) = std::sync::mpsc::sync_channel::<DiskSaveJob>(4);
                match std::thread::Builder::new()
                    .name("capy-infer-disk-kv".into())
                    .spawn(move || {
                        while let Ok(job) = rx.recv() {
                            if let Err(e) = ds_bg.write_prepared_tensors(
                                &job.session_id,
                                &job.tokens,
                                &job.tensors,
                            ) {
                                tracing::warn!(
                                    session_id = %job.session_id,
                                    error = %e,
                                    "failed to persist KV cache to disk"
                                );
                            }
                        }
                    }) {
                    Ok(handle) => {
                        disk_save_handle = Some(handle);
                        Some(tx)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "failed to spawn disk KV writer thread");
                        None
                    }
                }
            });
            let _ = ready_tx.send(Ok(ReadyPayload {
                load_s,
                grammar_factory,
            }));

            let mut rt = WorkerRuntime {
                engine,
                draft_model,
                radix,
                disk_store,
                disk_save_tx,
                default_prefill_step,
                use_async_eval,
                use_ff_tokens,
                spec_ngram,
                draft_block_size,
                draft_adaptive,
            };

            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut pending: std::collections::VecDeque<InferenceJob> =
                std::collections::VecDeque::new();
            let mut prefilling: Option<PrefillingSeq> = None;
            let mut lookahead: Option<PendingLookahead> = None;

            loop {
                // If idle, block until at least one job arrives.
                if active.is_empty() && pending.is_empty() && prefilling.is_none() {
                    lookahead = None;
                    match job_rx.blocking_recv() {
                        Some(job) => pending.push_back(job),
                        None => break,
                    }
                }

                // Drain all immediately queued jobs so simultaneous parallel requests batch together!
                while let Ok(job) = job_rx.try_recv() {
                    pending.push_back(job);
                }

                // Admit / advance prefilling jobs (interleaved with active decode when configured).
                if (!pending.is_empty() || prefilling.is_some())
                    && (active.len() < max_batch_size)
                    && let Some(la) = lookahead.take()
                {
                    la.rollback(&mut active);
                }

                loop {
                    if prefilling.is_none() && active.len() < max_batch_size {
                        let Some(job) = pending.pop_front() else {
                            break;
                        };
                        if job.cancel.load(Ordering::Relaxed) {
                            continue;
                        }
                        match rt.prepare_prefill_job(job) {
                            Ok(Some(pf)) => prefilling = Some(pf),
                            Ok(None) => continue,
                            Err(e) => {
                                tracing::error!(error = %e, "job prepare error");
                                continue;
                            }
                        }
                    }

                    let Some(mut pf) = prefilling.take() else {
                        break;
                    };

                    let interleaving = !active.is_empty() && interleave_prefill_chunk > 0;
                    let chunk_budget = if interleaving {
                        interleave_prefill_chunk
                    } else {
                        pf.step_size
                    };

                    match rt.step_prefill_chunk(&mut pf, chunk_budget) {
                        Ok(PrefillStep::InProgress) => {
                            prefilling = Some(pf);
                            if interleaving {
                                break;
                            }
                        }
                        Ok(PrefillStep::Ready(seq)) => {
                            active.push(*seq);
                            while let Ok(job) = job_rx.try_recv() {
                                pending.push_back(job);
                            }
                            if interleaving {
                                break;
                            }
                        }
                        Ok(PrefillStep::Finished) => {
                            while let Ok(job) = job_rx.try_recv() {
                                pending.push_back(job);
                            }
                            if interleaving {
                                break;
                            }
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "job prefill chunk error");
                            let _ = pf.tx.send(WorkerEvent::Error(format!("prefill error: {e:#}")));
                            if interleaving {
                                break;
                            }
                        }
                    }
                }

                if active.is_empty() {
                    lookahead = None;
                    continue;
                }

                rt.step_active_batch(&mut active, &mut lookahead);
            }
            // Drop `rt` first to close `disk_save_tx`, then join the background I/O thread so
            // any in-flight `.safetensors` save finishes cleanly before daemon exit.
            drop(rt);
            if let Some(handle) = disk_save_handle {
                let _ = handle.join();
            }
        })
        .context("spawning GPU worker thread")?;

    let ready = ready_rx
        .await
        .context("GPU worker exited before loading model")??;
    let active_gib = mlx_rs::memory::active_memory().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    tracing::info!(
        model = %cfg.model_name,
        load_s = format_args!("{:.2}", ready.load_s),
        mlx_active_gib = format_args!("{active_gib:.2}"),
        kv_budget_gb = cfg.kv_budget_gb,
        max_batch_size = max_batch_size,
        "capy-infer ready"
    );

    let state = AppState {
        model_name: cfg.model_name.clone(),
        grammar_factory: ready.grammar_factory,
        job_tx,
    };

    let mut handles = Vec::new();

    if let Some(addr) = cfg.http_addr.clone() {
        let app = Router::new()
            .route("/health", get(http_health))
            .route("/v1/models", get(http_models))
            .route("/v1/chat/completions", post(http_chat_completions))
            .layer(axum::extract::DefaultBodyLimit::max(MAX_UDS_REQUEST_BYTES))
            .with_state(state.clone());
        let listener = TcpListener::bind(&addr)
            .await
            .with_context(|| format!("binding HTTP listener on {addr}"))?;
        tracing::info!(addr = %addr, "listening on OpenAI-compatible HTTP endpoint");
        handles.push(tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                tracing::error!(error = %e, "HTTP server exited with error");
            }
        }));
    }

    if let Some(sock_path) = cfg.socket_path.clone() {
        if let Ok(meta) = std::fs::symlink_metadata(&sock_path) {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "refusing to remove or bind symlink Unix socket {}",
                    sock_path.display()
                );
            }
            let _ = std::fs::remove_file(&sock_path);
        }
        if let Some(parent) = sock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            if parent != std::path::Path::new("/tmp") && parent != std::env::temp_dir() {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        let listener = UnixListener::bind(&sock_path)
            .with_context(|| format!("binding Unix socket {}", sock_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))
                .with_context(|| format!("chmod 0600 on Unix socket {}", sock_path.display()))?;
        }
        tracing::info!(socket = %sock_path.display(), "listening on Unix domain socket (NDJSON)");
        let uds_state = state.clone();
        let conn_limit = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_UDS_CLIENTS));
        handles.push(tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let Ok(permit) = Arc::clone(&conn_limit).try_acquire_owned() else {
                            drop(stream);
                            continue;
                        };
                        let st = uds_state.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            if let Err(e) = handle_uds_client(stream, st).await {
                                tracing::debug!(error = %e, "UDS client closed");
                            }
                        });
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "UDS accept failed");
                        break;
                    }
                }
            }
        }));
    }

    wait_for_shutdown_signal().await?;
    tracing::info!("received shutdown signal, draining capy-infer");
    for h in handles {
        h.abort();
    }
    // Drop our sender handle so the GPU worker exits cleanly after finishing its current step.
    drop(state);
    let _ = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        tokio::task::spawn_blocking(move || {
            let _ = worker_handle.join();
        }),
    )
    .await;
    if let Some(sock_path) = cfg.socket_path {
        let _ = std::fs::remove_file(sock_path);
    }
    Ok(())
}

async fn wait_for_shutdown_signal() -> Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => {
                res?;
            }
            _ = sigterm.recv() => {}
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await?;
        Ok(())
    }
}

struct PrefillingSeq {
    prompt_ids: Vec<u32>,
    tools: Option<Vec<JsonValue>>,
    cache: ModelCache,
    cache_hit_tokens: usize,
    last_radix_checkpoint: usize,
    pos: usize,
    step_size: usize,
    draft_keep_start: usize,
    draft_captured_chunks: Vec<Array>,
    t_prefill: Instant,
    use_muse_parser: bool,
    prefilled_user: bool,
    grammar: Option<TwoStageGrammar>,
    gen_params: GenerateParams,
    session_id: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

enum PrefillStep {
    InProgress,
    Ready(Box<ActiveSeq>),
    Finished,
}

impl WorkerRuntime {
    fn load_disk_cache_or_cold(
        &self,
        session_id: Option<&str>,
        prompt_ids: &[u32],
    ) -> (ModelCache, usize) {
        if let (Some(ds), Some(sid)) = (self.disk_store.as_ref(), session_id) {
            match ds.load(sid, prompt_ids) {
                Ok(Some((c, hit))) => {
                    tracing::info!(
                        session_id = sid,
                        hit_tokens = hit,
                        "restored KV cache from disk"
                    );
                    return (c, hit);
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(
                        session_id = sid,
                        error = %e,
                        "failed to restore KV cache from disk; falling back to cold prefill"
                    );
                }
            }
        }
        (self.engine.model.make_cache(), 0)
    }

    /// Tokenize and match RadixCache / DiskStore to construct a `PrefillingSeq`
    /// ready for chunked prefill (either full-speed or interleaved with active decode steps).
    fn prepare_prefill_job(&mut self, job: InferenceJob) -> Result<Option<PrefillingSeq>> {
        let InferenceJob {
            messages,
            tools,
            template_opts,
            mut gen_params,
            grammar,
            session_id,
            cancel,
            tx,
        } = job;

        if gen_params.prefill_step_size == 0 {
            gen_params.prefill_step_size = self.default_prefill_step;
        }

        let (prompt_ids, use_muse_parser) = match &self.engine.chat_template {
            Some(tmpl) => {
                let rendered = match tmpl.render(&messages, tools.as_deref(), &template_opts) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!("chat template error: {e:#}")));
                        return Ok(None);
                    }
                };
                let ids = match self.engine.encode_chat_prompt(&rendered) {
                    Ok(ids) => ids,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!("tokenize error: {e:#}")));
                        return Ok(None);
                    }
                };
                (ids, true)
            }
            None => {
                let raw: String = messages
                    .iter()
                    .filter_map(|m| m.content.as_ref().and_then(|c| c.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n");
                let ids = match self.engine.encode_prompt(&raw) {
                    Ok(ids) => ids,
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::Error(format!("tokenize error: {e:#}")));
                        return Ok(None);
                    }
                };
                (ids, false)
            }
        };

        if prompt_ids.is_empty() {
            let _ = tx.send(WorkerEvent::Error("prompt tokenized to 0 tokens".into()));
            return Ok(None);
        }

        let prefilled_user = template_opts.enable_thinking == Some(false)
            && tools.as_ref().map(|t| t.is_empty()).unwrap_or(true);

        // 1. Check in-memory RadixAttention prefix tree first; fall back to disk KV store on `--resume`.
        let (cache, cache_hit_tokens) = match self.radix.match_prefix(&prompt_ids) {
            Ok(Some((c, hit))) => (c, hit),
            Ok(None) => self.load_disk_cache_or_cold(session_id.as_deref(), &prompt_ids),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "RadixCache prefix match failed; falling back to disk/cold cache"
                );
                self.load_disk_cache_or_cold(session_id.as_deref(), &prompt_ids)
            }
        };

        let uncached_len = prompt_ids.len().saturating_sub(cache_hit_tokens);
        let step_size = gen_params.prefill_step_size.max(1);
        let draft_keep_start = self
            .draft_model
            .as_ref()
            .map(|dm| uncached_len.saturating_sub(dm.config.context_window_limit()))
            .unwrap_or(usize::MAX);

        Ok(Some(PrefillingSeq {
            prompt_ids,
            tools,
            cache,
            cache_hit_tokens,
            last_radix_checkpoint: cache_hit_tokens,
            pos: 0,
            step_size,
            draft_keep_start,
            draft_captured_chunks: Vec::new(),
            t_prefill: Instant::now(),
            use_muse_parser,
            prefilled_user,
            grammar,
            gen_params,
            session_id,
            cancel,
            tx,
        }))
    }

    /// Execute ONE prefill chunk of up to `chunk_budget` tokens for `pf`.
    /// If this chunk completes the prompt, inserts into `RadixCache`, samples and emits the first token,
    /// and transitions `pf` into `PrefillStep::Ready(ActiveSeq)` (or `Finished` if done in 1 token).
    fn step_prefill_chunk(
        &mut self,
        pf: &mut PrefillingSeq,
        chunk_budget: usize,
    ) -> Result<PrefillStep> {
        if pf.cancel.load(Ordering::Relaxed) {
            return Ok(PrefillStep::Finished);
        }

        let uncached = &pf.prompt_ids[pf.cache_hit_tokens..];
        let step = chunk_budget.max(1);
        let end = (pf.pos + step).min(uncached.len());
        let chunk_i32: Vec<i32> = uncached[pf.pos..end].iter().map(|&id| id as i32).collect();
        let x = Array::from_slice(&chunk_i32, &[1, chunk_i32.len() as i32]);
        let grammar_already_active = pf.grammar.as_ref().is_some_and(|g| g.is_active());
        let logits = if let Some(dm) = self
            .draft_model
            .as_ref()
            .filter(|_| end > pf.draft_keep_start && !grammar_already_active)
        {
            let (l, cap) = self.engine.model.forward_capture_hidden(
                &x,
                &mut pf.cache,
                &dm.config.target_layer_ids,
            )?;
            let slice_from = pf.draft_keep_start.saturating_sub(pf.pos) as i32;
            let cap_keep = if slice_from > 0 {
                cap.index((.., slice_from.., ..))
            } else {
                cap
            };
            pf.draft_captured_chunks.push(cap_keep);
            l
        } else {
            self.engine.model.forward(&x, &mut pf.cache)?
        };
        pf.pos = end;

        if end < uncached.len() {
            let mut to_eval: Vec<Array> = Vec::with_capacity(pf.cache.layers.len() * 2 + 1);
            for lc in &pf.cache.layers {
                let kv = match lc {
                    crate::kv_cache::LayerCache::Full(f) => f.keys_and_values().ok(),
                    crate::kv_cache::LayerCache::Sliding(s) => s.keys_and_values().ok(),
                };
                if let Some((k, v)) = kv {
                    to_eval.push(k);
                    to_eval.push(v);
                }
            }
            if let Some(last_cap) = pf.draft_captured_chunks.last() {
                to_eval.push(last_cap.clone());
            }
            if !to_eval.is_empty() {
                mlx_rs::transforms::eval(to_eval.iter())?;
            }
            // Checkpoint intermediate prefill chunk boundaries into RadixCache spaced by `sw / 2`
            // so prompts diverging inside a long shared prefix (> sliding_window) retain full
            // sliding-window coverage without thrashing on every small interleaved chunk.
            let so_far = pf.cache_hit_tokens + end;
            let sw = self.engine.model.config.sliding_window;
            if sw > 0 && so_far.saturating_sub(pf.last_radix_checkpoint) >= sw / 2 {
                let _ = self.radix.insert(&pf.prompt_ids[..so_far], &pf.cache);
                pf.last_radix_checkpoint = so_far;
            }
            return Ok(PrefillStep::InProgress);
        }

        // Final chunk completed! Transition to ActiveSeq.
        let first_logits = logits.index((0, (chunk_i32.len() - 1) as i32, ..));

        let (draft_cache, draft_pending_hidden) = match self
            .draft_model
            .as_ref()
            .filter(|_| !grammar_already_active)
        {
            Some(dm) if !pf.draft_captured_chunks.is_empty() => {
                let mut dc = dm.make_cache();
                dc.advance_all_offsets((pf.cache_hit_tokens + pf.draft_keep_start) as i32);
                let pending_h = if pf.draft_captured_chunks.len() == 1 {
                    pf.draft_captured_chunks.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = pf.draft_captured_chunks.iter().collect();
                    ops::concatenate(&refs, 1)?
                };
                (Some(dc), Some(pending_h))
            }
            _ => (None, None),
        };

        // Sample & emit token 0 BEFORE compacting RadixCache so TTFT is never inflated by
        // 52-layer KV slice copies; `seq.cache` still has exact offset == prompt_ids.len().
        let first_id = sample_with_optional_grammar(
            &first_logits,
            pf.gen_params.temperature,
            pf.grammar.as_mut(),
        )?;
        let prefill_ms = pf.t_prefill.elapsed().as_secs_f64() * 1000.0;

        let stop_ids = if pf.gen_params.stop_token_ids.is_empty() {
            self.engine.model.config.eos_token_ids.clone()
        } else {
            std::mem::take(&mut pf.gen_params.stop_token_ids)
        };

        // MuseStreamParser always needs raw special tokens (`<|eom|>`, `<|eot|>`, `<|message|>`)
        // even when `prefilled_user` is true!
        let need_raw_decode = pf.use_muse_parser || pf.grammar.is_some();
        let parser = if pf.use_muse_parser {
            Some(MuseStreamParser::with_tools(
                pf.prefilled_user,
                pf.tools.as_deref(),
            ))
        } else {
            None
        };

        let initial_block = if self.draft_adaptive {
            5.min(self.draft_block_size).max(2)
        } else {
            self.draft_block_size
        };

        let mut seq = ActiveSeq {
            prompt_ids: std::mem::take(&mut pf.prompt_ids),
            generated_ids: vec![first_id],
            cache: std::mem::replace(&mut pf.cache, self.engine.model.make_cache()),
            cache_hit_tokens: pf.cache_hit_tokens,
            prefill_ms,
            decode_start: Instant::now(),
            decoder: IncrementalDecoder::new(need_raw_decode),
            parser,
            use_muse_parser: pf.use_muse_parser,
            grammar: pf.grammar.take(),
            draft_cache,
            draft_pending_hidden,
            draft_cur_block: initial_block,
            draft_recent: std::collections::VecDeque::with_capacity(8),
            spec_drafted: 0,
            spec_accepted: 0,
            max_tokens: pf.gen_params.max_tokens.max(1),
            temperature: pf.gen_params.temperature,
            stop_ids,
            session_id: pf.session_id.take(),
            cancel: pf.cancel.clone(),
            tx: pf.tx.clone(),
        };

        let keep_going = emit_step(&self.engine, &mut seq, first_id, true)?;
        let hit_stop = seq.stop_ids.contains(&first_id);
        let reached_max = seq.generated_ids.len() >= seq.max_tokens;

        // Now that token 0 is already on the wire, insert the full prompt KV into RadixCache
        // so concurrent sibling attempts waiting behind us get a 100% shared prefix hit.
        let _ = self.radix.insert(&seq.prompt_ids, &seq.cache);

        if hit_stop || reached_max || !keep_going || seq.cancel.load(Ordering::Relaxed) {
            let reason = if hit_stop {
                "stop"
            } else if !keep_going || seq.cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else {
                "length"
            };
            self.finalize_seq(seq, reason);
            Ok(PrefillStep::Finished)
        } else {
            Ok(PrefillStep::Ready(Box::new(seq)))
        }
    }

    fn prune_cancelled(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        lookahead: &mut Option<PendingLookahead>,
    ) {
        if !active.iter().any(|s| s.cancel.load(Ordering::Relaxed)) {
            return;
        }
        if let Some(la) = lookahead.take() {
            la.rollback(active);
        }
        let mut i = 0;
        while i < active.len() {
            if active[i].cancel.load(Ordering::Relaxed) {
                let seq = active.swap_remove(i);
                self.finalize_seq(seq, "cancelled");
            } else {
                i += 1;
            }
        }
    }

    /// Execute ONE decode iteration across all active sequences using speculation, fast-forward
    /// tokens, or batched Metal decode + optional 1-step `async_eval` pipelining.
    fn step_active_batch(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        lookahead: &mut Option<PendingLookahead>,
    ) {
        self.prune_cancelled(active, lookahead);
        if active.is_empty() {
            return;
        }

        // Fast paths (speculation, batched GPU sampling, async_eval) apply whenever NO active
        // sequence currently has an active Stage B grammar mask!
        let all_stage_a = active
            .iter()
            .all(|s| !s.grammar.as_ref().is_some_and(|g| g.is_active()));

        if active.len() == 1 && all_stage_a && lookahead.is_none() {
            if self.try_step_speculative(active) {
                return;
            }
            // If a solo Stage A sequence lost its DFlash cache earlier (e.g. after a multi-stream
            // batch drained back to B=1 or after exiting Stage B grammar), re-arm DFlash with a
            // single hidden-capturing forward step so subsequent tokens resume full spec speed.
            if self.try_step_rearm_dflash(active) {
                return;
            }
        }

        // Any batched step (>1 active) or constrained Stage B step skips hidden-state capture,
        // so invalidate DFlash draft caches to avoid offset desync.
        if active.len() > 1 || !all_stage_a {
            for s in active.iter_mut() {
                s.draft_cache = None;
                s.draft_pending_hidden = None;
            }
        }

        if !all_stage_a {
            if let Some(la) = lookahead.take() {
                la.rollback(active);
            }
            if self.use_ff_tokens && self.try_step_ff_tokens_any(active) {
                return;
            }
        }

        self.step_batched_decode(active, lookahead, all_stage_a);
    }

    /// Re-arm DFlash-2 on a solo Stage A sequence whose `draft_cache` was invalidated earlier
    /// (for example after leaving a multi-stream batch or returning from Stage B grammar).
    /// Runs ONE normal target decode step with hidden-state capture so the very next iteration
    /// resumes DFlash-2 speculative decoding with zero wasted compute.
    fn try_step_rearm_dflash(&mut self, active: &mut Vec<ActiveSeq>) -> bool {
        let Some(dm) = self.draft_model.as_ref() else {
            return false;
        };
        if active.len() != 1 || active[0].draft_cache.is_some() {
            return false;
        }
        let remaining = active[0]
            .max_tokens
            .saturating_sub(active[0].generated_ids.len());
        if remaining < 3 {
            return false;
        }

        let seq = &mut active[0];
        let prev_offset = seq.cache.offset();
        let last_tok = *seq.generated_ids.last().unwrap() as i32;
        let x = Array::from_slice(&[last_tok], &[1, 1]);
        let (logits, cap) = match self.engine.model.forward_capture_hidden(
            &x,
            &mut seq.cache,
            &dm.config.target_layer_ids,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let msg = format!("dflash re-arm decode error: {e:#}");
                let s = active.remove(0);
                let _ = s.tx.send(WorkerEvent::Error(msg));
                return true;
            }
        };

        let row = logits.index((0, 0, ..));
        let next_id = match sample_with_optional_grammar(&row, seq.temperature, None) {
            Ok(tok) => tok,
            Err(e) => {
                let msg = format!("dflash re-arm sampling error: {e:#}");
                let s = active.remove(0);
                let _ = s.tx.send(WorkerEvent::Error(msg));
                return true;
            }
        };

        let mut dc = dm.make_cache();
        dc.advance_all_offsets(prev_offset);
        seq.draft_cache = Some(dc);
        seq.draft_pending_hidden = Some(cap);
        seq.draft_recent.clear();

        seq.generated_ids.push(next_id);
        let keep = match emit_step(&self.engine, seq, next_id, true) {
            Ok(k) => k,
            Err(e) => {
                let _ = seq
                    .tx
                    .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                active.remove(0);
                return true;
            }
        };
        let hit_stop = seq.stop_ids.contains(&next_id);
        let reached_max = seq.generated_ids.len() >= seq.max_tokens;
        if hit_stop || !keep || reached_max || seq.cancel.load(Ordering::Relaxed) {
            let reason = if hit_stop {
                "stop"
            } else if !keep || seq.cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else {
                "length"
            };
            let finished = active.remove(0);
            self.finalize_seq(finished, reason);
        }
        true
    }

    /// Lever 4 (`--spec-ngram <k>`) & Lever 5 (`--draft-model <dir>` DFlash-2):
    /// Lossless speculative decoding for a single Stage A stream.
    /// Returns `true` if a speculative step was executed.
    fn try_step_speculative(&mut self, active: &mut Vec<ActiveSeq>) -> bool {
        let remaining = active[0]
            .max_tokens
            .saturating_sub(active[0].generated_ids.len());
        if remaining < 2 {
            return false;
        }

        let ngram_draft = if self.spec_ngram > 0 {
            let max_k = self.spec_ngram.min(remaining - 1);
            propose_ngram(&active[0].prompt_ids, &active[0].generated_ids, max_k)
        } else {
            Vec::new()
        };

        let dflash_active = self.draft_model.is_some() && active[0].draft_cache.is_some();
        let mut used_dflash = false;
        let proposal = if !ngram_draft.is_empty() {
            DraftProposal {
                tokens: ngram_draft,
                stochastic: None,
            }
        } else if let Some(dm) = self.draft_model.as_ref().filter(|_| dflash_active) {
            let target_bsz = if self.draft_adaptive {
                active[0].draft_cur_block
            } else {
                self.draft_block_size
            };
            // `draft_block(block_sz)` proposes `block_sz - 1` tokens and verification emits up to
            // `block_sz` tokens, so cap `block_sz` at `remaining` (not `remaining + 1`).
            let block_sz = target_bsz.clamp(2, dm.config.block_size).min(remaining);
            let anchor = *active[0].generated_ids.last().unwrap();
            let temp = active[0].temperature;
            let pending_h = active[0].draft_pending_hidden.take();
            match dm.draft_block(
                &self.engine.model,
                anchor,
                pending_h.as_ref(),
                active[0].draft_cache.as_mut().unwrap(),
                block_sz,
                temp,
            ) {
                Ok(p) => {
                    used_dflash = true;
                    p
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "DFlash-2 draft step failed; disabling DFlash for sequence"
                    );
                    active[0].draft_cache = None;
                    DraftProposal {
                        tokens: Vec::new(),
                        stochastic: None,
                    }
                }
            }
        } else {
            DraftProposal {
                tokens: Vec::new(),
                stochastic: None,
            }
        };

        if proposal.tokens.is_empty() {
            return false;
        }

        let seq = &mut active[0];
        let k = proposal.tokens.len();
        let prev_offset = seq.cache.offset();
        let mut x_in = Vec::with_capacity(k + 1);
        x_in.push(*seq.generated_ids.last().unwrap() as i32);
        for &tok in &proposal.tokens {
            x_in.push(tok as i32);
        }
        let x = Array::from_slice(&x_in, &[1, x_in.len() as i32]);

        let t_verify = Instant::now();
        let verify_res = if let Some(dm) = self
            .draft_model
            .as_ref()
            .filter(|_| seq.draft_cache.is_some())
        {
            self.engine
                .model
                .forward_capture_hidden(&x, &mut seq.cache, &dm.config.target_layer_ids)
                .and_then(|(logits, cap)| {
                    let outcome = verify_proposal_logits(&logits, &proposal, seq.temperature)?;
                    Ok((outcome, Some(cap)))
                })
        } else {
            self.engine
                .model
                .forward(&x, &mut seq.cache)
                .and_then(|logits| {
                    let outcome = verify_proposal_logits(&logits, &proposal, seq.temperature)?;
                    Ok((outcome, None))
                })
        };
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

        match verify_res {
            Ok((outcome, captured_opt)) => {
                tracing::debug!(
                    k,
                    accepted = outcome.accepted,
                    verify_ms = format_args!("{verify_ms:.2}"),
                    "speculative verify step"
                );
                if used_dflash && self.draft_adaptive {
                    if seq.draft_recent.len() >= 6 {
                        seq.draft_recent.pop_front();
                    }
                    seq.draft_recent.push_back((outcome.accepted, k));
                    if seq.draft_recent.len() >= 2 {
                        let sum_a: usize = seq.draft_recent.iter().map(|(a, _)| *a).sum();
                        let sum_d: usize = seq.draft_recent.iter().map(|(_, d)| *d).sum();
                        let rate = sum_a as f64 / sum_d.max(1) as f64;
                        if rate >= 0.70 {
                            seq.draft_cur_block =
                                (seq.draft_cur_block + 2).min(self.draft_block_size);
                        } else if rate < 0.45 {
                            seq.draft_cur_block = seq.draft_cur_block.saturating_sub(1).max(3);
                        }
                    }
                }

                // Commit tokens BEFORE rolling back KV cache so early stop, max_tokens, cancel, or
                // Stage A -> Stage B grammar activation rolls back to the EXACT emitted prefix!
                let mut emitted_count = 0usize;
                let mut finish_reason: Option<&str> = None;
                let mut had_error = false;
                for tok in outcome.emitted {
                    let was_active = seq.grammar.as_ref().is_some_and(|g| g.is_active());
                    seq.generated_ids.push(tok);
                    emitted_count += 1;
                    let keep = match emit_step(&self.engine, seq, tok, true) {
                        Ok(k) => k,
                        Err(e) => {
                            let _ = seq
                                .tx
                                .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                            had_error = true;
                            false
                        }
                    };
                    if had_error {
                        break;
                    }
                    if seq.stop_ids.contains(&tok) {
                        finish_reason = Some("stop");
                        break;
                    }
                    if !keep || seq.cancel.load(Ordering::Relaxed) {
                        finish_reason = Some("cancelled");
                        break;
                    }
                    if seq.generated_ids.len() >= seq.max_tokens {
                        finish_reason = Some("length");
                        break;
                    }
                    // If this token activated Stage B grammar (e.g. `<atem:function_calls>`),
                    // stop committing unconstrained speculative suffix tokens so the very next
                    // step runs with the strict grammar mask!
                    let now_active = seq.grammar.as_ref().is_some_and(|g| g.is_active());
                    if !was_active && now_active {
                        break;
                    }
                }

                seq.spec_drafted += k;
                seq.spec_accepted += outcome.accepted.min(emitted_count);

                if had_error {
                    active.remove(0);
                    return true;
                }

                let keep_new = emitted_count as i32;
                if let Err(e) =
                    seq.cache
                        .rollback_speculative_in_place(prev_offset, (k + 1) as i32, keep_new)
                {
                    let msg = format!("speculative rollback error: {e:#}");
                    let s = active.remove(0);
                    let _ = s.tx.send(WorkerEvent::Error(msg));
                    return true;
                }

                if let (Some(dm), Some(cap)) = (self.draft_model.as_ref(), captured_opt) {
                    let new_h = cap.index((.., ..keep_new, ..));
                    let combined = match seq.draft_pending_hidden.take() {
                        Some(prev_h) => match ops::concatenate(&[&prev_h, &new_h], 1) {
                            Ok(c) => Some(c),
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    "failed to concatenate DFlash hidden states; disabling DFlash"
                                );
                                seq.draft_cache = None;
                                None
                            }
                        },
                        None => Some(new_h),
                    };
                    if let Some(h) = combined {
                        let limit = dm.config.context_window_limit();
                        let len = h.shape()[1] as usize;
                        if len > limit {
                            let skip = (len - limit) as i32;
                            if let Some(dc) = seq.draft_cache.as_mut() {
                                dc.reset_all_storage();
                                dc.advance_all_offsets(skip);
                            }
                            seq.draft_pending_hidden = Some(h.index((.., skip.., ..)));
                        } else {
                            seq.draft_pending_hidden = Some(h);
                        }
                    }
                }

                if let Some(reason) = finish_reason {
                    let finished = active.remove(0);
                    self.finalize_seq(finished, reason);
                }
                true
            }
            Err(e) => {
                let msg = format!("speculative verify error: {e:#}");
                let s = active.remove(0);
                let _ = s.tx.send(WorkerEvent::Error(msg));
                true
            }
        }
    }

    /// Lever 2 (`--ff-tokens`): advance any active Stage B sequence(s) with grammar-forced
    /// boilerplate tokens in ONE pass each (both solo and inside mixed multi-stream batches,
    /// so deterministic tool-call XML/JSON boilerplate doesn't hold sibling streams in Stage B).
    /// Returns `true` if at least one fast-forward step was executed.
    fn try_step_ff_tokens_any(&mut self, active: &mut Vec<ActiveSeq>) -> bool {
        let mut any_stepped = false;
        let mut idx = active.len();
        while idx > 0 {
            idx -= 1;
            if self.try_step_ff_tokens_at(active, idx) {
                any_stepped = true;
            }
        }
        any_stepped
    }

    fn try_step_ff_tokens_at(&mut self, active: &mut Vec<ActiveSeq>, idx: usize) -> bool {
        let remaining = active[idx]
            .max_tokens
            .saturating_sub(active[idx].generated_ids.len());
        if remaining == 0 {
            return false;
        }
        let take_ff = active[idx]
            .grammar
            .as_mut()
            .filter(|g| g.is_active())
            .map(|g| g.consume_ff_tokens_bounded(remaining))
            .unwrap_or_default();
        if take_ff.is_empty() {
            return false;
        }

        let seq = &mut active[idx];
        let prev_tok = *seq.generated_ids.last().unwrap() as i32;
        let can_sample_bonus = seq.generated_ids.len() + take_ff.len() < seq.max_tokens;
        let mut chunk_in = Vec::with_capacity(take_ff.len() + 1);
        chunk_in.push(prev_tok);
        if can_sample_bonus {
            for &t in &take_ff {
                chunk_in.push(t as i32);
            }
        } else {
            for &t in &take_ff[..take_ff.len() - 1] {
                chunk_in.push(t as i32);
            }
        }
        let prev_offset = seq.cache.offset();
        let x = Array::from_slice(&chunk_in, &[1, chunk_in.len() as i32]);
        let logits = match self.engine.model.forward(&x, &mut seq.cache) {
            Ok(l) => l,
            Err(e) => {
                let msg = format!("fast-forward error: {e:#}");
                let s = active.remove(idx);
                let _ = s.tx.send(WorkerEvent::Error(msg));
                return true;
            }
        };

        let mut keep = true;
        let mut hit_stop = false;
        let mut emitted_count = 0usize;
        for &tok in &take_ff {
            seq.generated_ids.push(tok);
            emitted_count += 1;
            match emit_step(&self.engine, seq, tok, false) {
                Ok(true) => {}
                Ok(false) => {
                    keep = false;
                    break;
                }
                Err(e) => {
                    let _ = seq
                        .tx
                        .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                    active.remove(idx);
                    return true;
                }
            }
            if seq.stop_ids.contains(&tok) {
                hit_stop = true;
                break;
            }
            if seq.cancel.load(Ordering::Relaxed) {
                keep = false;
                break;
            }
        }

        if can_sample_bonus && keep && !hit_stop && !seq.cancel.load(Ordering::Relaxed) {
            let last_pos = (chunk_in.len() - 1) as i32;
            let last_row = logits.index((0, last_pos, ..));
            match sample_with_optional_grammar(&last_row, seq.temperature, seq.grammar.as_mut()) {
                Ok(bonus_id) => {
                    seq.generated_ids.push(bonus_id);
                    emitted_count += 1;
                    match emit_step(&self.engine, seq, bonus_id, true) {
                        Ok(true) => {}
                        Ok(false) => {
                            keep = false;
                        }
                        Err(e) => {
                            let _ = seq
                                .tx
                                .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                            active.remove(idx);
                            return true;
                        }
                    }
                    if seq.stop_ids.contains(&bonus_id) {
                        hit_stop = true;
                    }
                }
                Err(e) => {
                    let _ = seq.cache.rollback_speculative_in_place(
                        prev_offset,
                        chunk_in.len() as i32,
                        emitted_count as i32,
                    );
                    let _ = seq
                        .tx
                        .send(WorkerEvent::Error(format!("sampling error: {e:#}")));
                    active.remove(idx);
                    return true;
                }
            }
        }

        if emitted_count < chunk_in.len()
            && let Err(e) = seq.cache.rollback_speculative_in_place(
                prev_offset,
                chunk_in.len() as i32,
                emitted_count as i32,
            )
        {
            let _ = seq.tx.send(WorkerEvent::Error(format!(
                "fast-forward rollback error: {e:#}"
            )));
            active.remove(idx);
            return true;
        }

        let reached_max = seq.generated_ids.len() >= seq.max_tokens;
        if hit_stop || !keep || reached_max || seq.cancel.load(Ordering::Relaxed) {
            let reason = if hit_stop {
                "stop"
            } else if !keep || seq.cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else {
                "length"
            };
            let finished = active.remove(idx);
            self.finalize_seq(finished, reason);
        }
        true
    }

    fn step_batched_decode(
        &mut self,
        active: &mut Vec<ActiveSeq>,
        lookahead: &mut Option<PendingLookahead>,
        all_stage_a: bool,
    ) {
        let sampled_ids: Vec<u32> = if all_stage_a {
            // 1. Obtain the GPU `[B]` token array for THIS step (already queued or computed now).
            let cur_tokens_gpu = match lookahead.take() {
                Some(la) => la.next_tokens,
                None => {
                    let last_tokens: Vec<i32> = active
                        .iter()
                        .map(|s| *s.generated_ids.last().unwrap() as i32)
                        .collect();
                    let mut cache_refs: Vec<&mut ModelCache> =
                        active.iter_mut().map(|s| &mut s.cache).collect();
                    match self
                        .engine
                        .model
                        .forward_batch_decode(&last_tokens, &mut cache_refs)
                        .and_then(|logits| sample_batch_unconstrained(&logits, active))
                    {
                        Ok(t) => t,
                        Err(e) => {
                            let msg = format!("batched decode error: {e:#}");
                            for seq in active.drain(..) {
                                let _ = seq.tx.send(WorkerEvent::Error(msg.clone()));
                            }
                            return;
                        }
                    }
                }
            };

            // 2. If async_eval pipelining is enabled AND every sequence has >= 2 tokens left,
            //    immediately enqueue NEXT step's GPU graph BEFORE syncing `cur_tokens_gpu`!
            let can_pipeline = self.use_async_eval
                && !(self.spec_ngram > 0 && active.len() == 1)
                && !(self.draft_model.is_some()
                    && active.len() == 1
                    && active[0].draft_cache.is_some())
                && active
                    .iter()
                    .all(|s| s.generated_ids.len() + 1 < s.max_tokens);
            if can_pipeline {
                let prev_snapshots: Vec<crate::kv_cache::LookaheadSnapshot> = active
                    .iter()
                    .map(|s| s.cache.capture_lookahead_snapshot())
                    .collect();
                let b = active.len() as i32;
                let next_in = cur_tokens_gpu
                    .as_dtype(Dtype::Int32)
                    .and_then(|a| a.reshape(&[b, 1]));
                if let Ok(x_next) = next_in {
                    let mut cache_refs: Vec<&mut ModelCache> =
                        active.iter_mut().map(|s| &mut s.cache).collect();
                    if let Ok(next_toks) = self
                        .engine
                        .model
                        .forward_batch_decode_array(&x_next, &mut cache_refs)
                        .and_then(|logits| sample_batch_unconstrained(&logits, active))
                    {
                        let _ = mlx_rs::transforms::async_eval([&next_toks]);
                        *lookahead = Some(PendingLookahead {
                            next_tokens: next_toks,
                            prev_snapshots,
                        });
                    } else {
                        for (seq, snap) in active.iter_mut().zip(prev_snapshots) {
                            seq.cache.restore_lookahead_snapshot(snap);
                        }
                    }
                }
            }

            // 3. Sync THIS step's `[B]` tokens to CPU (overlapped with Metal running next step!).
            match read_u32_vec(&cur_tokens_gpu) {
                Ok(ids) => ids,
                Err(e) => {
                    if let Some(la) = lookahead.take() {
                        la.rollback(active);
                    }
                    let msg = format!("sampling readback error: {e:#}");
                    for seq in active.drain(..) {
                        let _ = seq.tx.send(WorkerEvent::Error(msg.clone()));
                    }
                    return;
                }
            }
        } else {
            let last_tokens: Vec<i32> = active
                .iter()
                .map(|s| *s.generated_ids.last().unwrap() as i32)
                .collect();
            let mut cache_refs: Vec<&mut ModelCache> =
                active.iter_mut().map(|s| &mut s.cache).collect();
            let batch_logits = match self
                .engine
                .model
                .forward_batch_decode(&last_tokens, &mut cache_refs)
            {
                Ok(l) => l,
                Err(e) => {
                    let msg = format!("batched decode error: {e:#}");
                    for seq in active.drain(..) {
                        let _ = seq.tx.send(WorkerEvent::Error(msg.clone()));
                    }
                    return;
                }
            };

            // Mixed Stage A + Stage B batch: sample all unconstrained Stage A siblings in ONE
            // batched GPU pass (single sync) and run CPU grammar masking only on Stage B rows.
            let mut ids = vec![u32::MAX; active.len()];
            let mut stage_a_indices: Vec<usize> = Vec::new();
            let mut stage_a_temps: Vec<f32> = Vec::new();
            let mut stage_b_indices: Vec<usize> = Vec::new();
            for (idx, seq) in active.iter().enumerate() {
                if seq.grammar.as_ref().is_some_and(|g| g.is_active()) {
                    stage_b_indices.push(idx);
                } else {
                    stage_a_indices.push(idx);
                    stage_a_temps.push(seq.temperature);
                }
            }
            if !stage_a_indices.is_empty() {
                let row_ids: Vec<i32> = stage_a_indices.iter().map(|&i| i as i32).collect();
                let idx_arr = Array::from_slice(&row_ids, &[row_ids.len() as i32]);
                let sub_logits = batch_logits.index(&idx_arr);
                let sampled_a = sample_batch_with_temps(&sub_logits, &stage_a_temps)
                    .and_then(|arr| read_u32_vec(&arr));
                match sampled_a {
                    Ok(toks) => {
                        for (&idx, tok) in stage_a_indices.iter().zip(toks) {
                            ids[idx] = tok;
                        }
                    }
                    Err(e) => {
                        let msg = format!("batched Stage A sampling error: {e:#}");
                        for &idx in &stage_a_indices {
                            let _ = active[idx].tx.send(WorkerEvent::Error(msg.clone()));
                        }
                    }
                }
            }
            for idx in stage_b_indices {
                let seq = &mut active[idx];
                let row = batch_logits.index((idx as i32, ..));
                match sample_with_optional_grammar(&row, seq.temperature, seq.grammar.as_mut()) {
                    Ok(tok) => ids[idx] = tok,
                    Err(e) => {
                        let _ = seq
                            .tx
                            .send(WorkerEvent::Error(format!("sampling error: {e:#}")));
                        ids[idx] = u32::MAX;
                    }
                }
            }
            ids
        };

        // Stream deltas and retire any completed / cancelled sequences.
        let mut finished_indices = Vec::new();
        let mut any_grammar_activated = false;
        for (idx, (&next_id, seq)) in sampled_ids.iter().zip(active.iter_mut()).enumerate() {
            if next_id == u32::MAX {
                finished_indices.push((idx, "error"));
                continue;
            }
            let was_active = seq.grammar.as_ref().is_some_and(|g| g.is_active());
            seq.generated_ids.push(next_id);
            let keep = match emit_step(&self.engine, seq, next_id, true) {
                Ok(k) => k,
                Err(e) => {
                    let _ = seq
                        .tx
                        .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                    false
                }
            };
            if !was_active && seq.grammar.as_ref().is_some_and(|g| g.is_active()) {
                any_grammar_activated = true;
            }
            let hit_stop = seq.stop_ids.contains(&next_id);
            let reached_max = seq.generated_ids.len() >= seq.max_tokens;
            if hit_stop {
                finished_indices.push((idx, "stop"));
            } else if !keep || seq.cancel.load(Ordering::Relaxed) {
                finished_indices.push((idx, "cancelled"));
            } else if reached_max {
                finished_indices.push((idx, "length"));
            }
        }

        // Roll back the 1-step unconstrained lookahead if any sequence retired OR transitioned
        // into Stage B grammar masking!
        if (!finished_indices.is_empty() || any_grammar_activated)
            && let Some(la) = lookahead.take()
        {
            la.rollback(active);
        }
        if !finished_indices.is_empty() {
            for (idx, reason) in finished_indices.into_iter().rev() {
                let seq = active.remove(idx);
                if reason != "error" {
                    self.finalize_seq(seq, reason);
                }
            }
        }
    }

    fn finalize_seq(&mut self, mut seq: ActiveSeq, finish_reason: &str) {
        let decode_ms = seq.decode_start.elapsed().as_secs_f64() * 1000.0;

        // Flush any held-back incomplete UTF-8 tail before flushing the stream parser.
        if let Ok(tail) = seq.decoder.flush(&self.engine, &seq.generated_ids)
            && !tail.is_empty()
        {
            if let Some(p) = seq.parser.as_mut() {
                for ev in p.push(&tail) {
                    let _ = seq.tx.send(WorkerEvent::Parsed(ev));
                }
            } else if !seq.use_muse_parser {
                let _ = seq.tx.send(WorkerEvent::RawText(tail));
            }
        }
        if let Some(p) = seq.parser.as_mut() {
            for ev in p.flush() {
                let _ = seq.tx.send(WorkerEvent::Parsed(ev));
            }
        }

        let cache_bytes = seq.cache.nbytes();
        let mut cached_tokens = Vec::with_capacity(seq.prompt_ids.len() + seq.generated_ids.len());
        cached_tokens.extend_from_slice(&seq.prompt_ids);
        if seq.generated_ids.len() > 1 {
            cached_tokens.extend_from_slice(&seq.generated_ids[..seq.generated_ids.len() - 1]);
        }

        let uncached = seq
            .prompt_ids
            .len()
            .saturating_sub(seq.cache_hit_tokens)
            .max(1);
        let prefill_tok_s = if seq.prefill_ms > 0.0 {
            (uncached as f64) / (seq.prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if seq.generated_ids.len() > 1 && decode_ms > 0.0 {
            ((seq.generated_ids.len() - 1) as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let (grammar_masked_steps, grammar_avg_mask_us, ff_tokens_skipped) = match &seq.grammar {
            Some(g) if g.masked_steps > 0 => (
                g.masked_steps,
                g.total_mask_us as f64 / g.masked_steps as f64,
                g.ff_tokens_skipped,
            ),
            Some(g) => (0, 0.0, g.ff_tokens_skipped),
            None => (0, 0.0, 0),
        };

        // Emit `WorkerEvent::Done` IMMEDIATELY so the client never waits behind Radix compaction
        // or 155+ MB disk `.safetensors` persistence.
        let prompt_tokens = seq.prompt_ids.len();
        let completion_tokens = seq.generated_ids.len();
        let generated_ids = std::mem::take(&mut seq.generated_ids);
        let text = seq.decoder.into_text();
        let _ = seq.tx.send(WorkerEvent::Done(GenerateResult {
            prompt_tokens,
            completion_tokens,
            cache_hit_tokens: seq.cache_hit_tokens,
            generated_ids,
            text,
            prefill_ms: seq.prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            cache_bytes,
            finish_reason: finish_reason.to_string(),
            grammar_masked_steps,
            grammar_avg_mask_us,
            ff_tokens_skipped,
            spec_drafted: seq.spec_drafted,
            spec_accepted: seq.spec_accepted,
        }));

        if cached_tokens.len() == seq.cache.offset() as usize {
            let _ = self.radix.insert(&cached_tokens, &seq.cache);
            if let (Some(ds), Some(sid)) = (self.disk_store.as_ref(), seq.session_id.as_deref()) {
                match ds.prepare_save_tensors(sid, &cached_tokens, &seq.cache) {
                    Ok(Some(tensors)) => {
                        if let Some(tx) = self.disk_save_tx.as_ref() {
                            if tx
                                .try_send(DiskSaveJob {
                                    session_id: sid.to_string(),
                                    tokens: cached_tokens,
                                    tensors,
                                })
                                .is_err()
                            {
                                tracing::debug!(
                                    session_id = sid,
                                    "disk KV writer queue full; skipping persistence for this turn"
                                );
                            }
                        } else if let Err(e) =
                            ds.write_prepared_tensors(sid, &cached_tokens, &tensors)
                        {
                            tracing::warn!(
                                session_id = sid,
                                error = %e,
                                "failed to persist KV cache to disk"
                            );
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::warn!(
                            session_id = sid,
                            error = %e,
                            "failed to prepare KV cache tensors for disk persistence"
                        );
                    }
                }
            }
        }
    }
}

struct PendingLookahead {
    /// Sampled GPU token IDs `[B]` for the already-queued next decode step.
    next_tokens: Array,
    /// Lightweight rollback snapshots from BEFORE the lookahead step ran (zero-copy for
    /// `FullKvCache` and non-wrapped `SlidingKvCache` layers so MLX donates KV buffers in place).
    prev_snapshots: Vec<crate::kv_cache::LookaheadSnapshot>,
}

impl PendingLookahead {
    fn rollback(self, active: &mut [ActiveSeq]) {
        for (seq, snap) in active.iter_mut().zip(self.prev_snapshots) {
            seq.cache.restore_lookahead_snapshot(snap);
        }
    }
}

/// Sample an entire unconstrained batch `[B, vocab]` in ONE GPU kernel (no per-seq eval loop!).
fn sample_batch_unconstrained(batch_logits: &Array, active: &[ActiveSeq]) -> Result<Array> {
    let temps: Vec<f32> = active.iter().map(|s| s.temperature).collect();
    sample_batch_with_temps(batch_logits, &temps)
}

fn sample_batch_with_temps(batch_logits: &Array, temps: &[f32]) -> Result<Array> {
    let b = temps.len();
    let is_greedy = |t: f32| !t.is_finite() || t <= 0.0;
    if temps.iter().all(|&t| is_greedy(t)) {
        return Ok(ops::indexing::argmax_axis(batch_logits, -1, None)?);
    }
    let first_t = temps[0];
    let same_pos_temp = !is_greedy(first_t)
        && temps
            .iter()
            .all(|&t| !is_greedy(t) && (t - first_t).abs() < 1e-6);
    if same_pos_temp {
        let logits_f32 = batch_logits.as_dtype(Dtype::Float32)?;
        let inv_t = Array::from_f32(1.0 / first_t);
        let scaled = logits_f32.multiply(&inv_t)?;
        return Ok(mlx_rs::random::categorical(&scaled, None, None, None)?);
    }
    // Mixed temperatures: build lazy 1D tokens and stack into one `[B]` GPU array
    let mut parts = Vec::with_capacity(b);
    for (idx, &temp) in temps.iter().enumerate() {
        let row = batch_logits.index((idx as i32, ..));
        let tok = crate::engine::sample_token(&row, temp)?;
        parts.push(tok.reshape(&[1])?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(ops::concatenate(&refs, 0)?)
}

fn read_u32_vec(arr: &Array) -> Result<Vec<u32>> {
    let arr_u32 = arr.as_dtype(Dtype::Uint32)?;
    arr_u32.eval()?;
    Ok(arr_u32.as_slice::<u32>().to_vec())
}

fn emit_step(
    engine: &Engine,
    seq: &mut ActiveSeq,
    token_id: u32,
    advance_grammar: bool,
) -> Result<bool> {
    let delta = seq.decoder.step(engine, &seq.generated_ids)?;

    if advance_grammar && let Some(g) = seq.grammar.as_mut() {
        let _ = g.on_token(token_id, &delta);
    }

    if let Some(parser) = seq.parser.as_mut() {
        if !delta.is_empty() {
            for ev in parser.push(&delta) {
                if seq.tx.send(WorkerEvent::Parsed(ev)).is_err() {
                    return Ok(false);
                }
            }
        }
    } else if !seq.use_muse_parser
        && !delta.is_empty()
        && seq.tx.send(WorkerEvent::RawText(delta)).is_err()
    {
        return Ok(false);
    }
    Ok(true)
}

/// Compile and validate `TwoStageGrammar` off the GPU worker thread so invalid or oversized
/// tool/JSON schemas fail fast with `400 Bad Request` / UDS `Error` instead of stalling the GPU.
async fn compile_request_grammar(
    factory: Option<Arc<GrammarFactory>>,
    tools: Option<Vec<JsonValue>>,
    response_format: Option<JsonValue>,
    prefilled_user: bool,
) -> Result<Option<TwoStageGrammar>, String> {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    if let Some(ref t) = tools
        && !t.is_empty()
    {
        let bytes = serde_json::to_vec(t).map_err(|e| format!("invalid tools schema: {e}"))?;
        if bytes.len() > MAX_SCHEMA_BYTES {
            return Err(format!(
                "tools schema size ({} bytes) exceeds maximum allowed ({MAX_SCHEMA_BYTES} bytes)",
                bytes.len()
            ));
        }
        hasher.update(b"tools:");
        hasher.update(&bytes);
    }
    if let Some(ref rf) = response_format {
        let bytes =
            serde_json::to_vec(rf).map_err(|e| format!("invalid response_format schema: {e}"))?;
        if bytes.len() > MAX_SCHEMA_BYTES {
            return Err(format!(
                "response_format schema size ({} bytes) exceeds maximum allowed ({MAX_SCHEMA_BYTES} bytes)",
                bytes.len()
            ));
        }
        hasher.update(b"|rf:");
        hasher.update(&bytes);
    }
    let Some(gf) = factory else {
        return Ok(None);
    };
    let has_tools = tools.as_ref().is_some_and(|t| !t.is_empty());
    if !has_tools && response_format.is_none() {
        return Ok(None);
    }

    let key: [u8; 32] = hasher.finalize().into();

    if let Some(cached) = gf.get_cached_grammar(&key, prefilled_user) {
        return Ok(Some(cached));
    }

    let gf_bg = Arc::clone(&gf);
    let compiled = tokio::task::spawn_blocking(move || {
        TwoStageGrammar::new(
            &gf_bg,
            tools.as_deref(),
            response_format.as_ref(),
            prefilled_user,
        )
        .map_err(|e| format!("invalid tool or response_format schema: {e:#}"))
    })
    .await
    .map_err(|e| format!("grammar compilation task failed: {e}"))??;

    if let Some(ref g) = compiled {
        gf.insert_cached_grammar(key, g);
    }
    Ok(compiled)
}

// ============================================================================
// OpenAI-Compatible HTTP Endpoints (for inference-optimisation-skill bench.py)
// ============================================================================

async fn http_health(State(state): State<AppState>) -> Json<JsonValue> {
    let active_gib = mlx_rs::memory::active_memory().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    let peak_gib = mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    Json(json!({
        "status": "ok",
        "model": state.model_name,
        "mlx_active_gib": (active_gib * 100.0).round() / 100.0,
        "mlx_peak_gib": (peak_gib * 100.0).round() / 100.0,
    }))
}

async fn http_models(State(state): State<AppState>) -> Json<JsonValue> {
    let now = unix_ts();
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "created": now,
            "owned_by": "capy-infer"
        }]
    }))
}

const DEFAULT_MAX_TOKENS: usize = 16384;
const MAX_ALLOWED_TOKENS: usize = 32768;

fn resolve_max_tokens(requested: Option<usize>) -> std::result::Result<usize, String> {
    let n = requested.unwrap_or(DEFAULT_MAX_TOKENS);
    if n == 0 {
        return Err("max_tokens must be at least 1".into());
    }
    if n > MAX_ALLOWED_TOKENS {
        return Err(format!(
            "max_tokens ({n}) exceeds server limit ({MAX_ALLOWED_TOKENS})"
        ));
    }
    Ok(n)
}

#[derive(Debug, Deserialize)]
struct OpenAiChatRequest {
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<JsonValue>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<JsonValue>,
    #[serde(default)]
    response_format: Option<JsonValue>,
    #[serde(default)]
    session_id: Option<String>,
}

async fn http_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<OpenAiChatRequest>,
) -> Response {
    let id = format!("chatcmpl-{}", uuid::Uuid::now_v7());
    let created = unix_ts();
    let model_name = state.model_name.clone();

    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool());
    let kwargs_effort = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("reasoning_effort"))
        .and_then(|v| v.as_str())
        .map(str::to_owned);

    let prefilled_user =
        enable_thinking == Some(false) && req.tools.as_ref().map(|t| t.is_empty()).unwrap_or(true);

    let grammar = match compile_request_grammar(
        state.grammar_factory.clone(),
        req.tools.clone(),
        req.response_format.clone(),
        prefilled_user,
    )
    .await
    {
        Ok(g) => g,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": msg}})),
            )
                .into_response();
        }
    };

    let template_opts = TemplateOptions {
        reasoning_effort: req.reasoning_effort.or(kwargs_effort),
        enable_thinking,
        response_format: req.response_format,
    };

    let max_tokens = match resolve_max_tokens(req.max_tokens.or(req.max_completion_tokens)) {
        Ok(n) => n,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": msg}})),
            )
                .into_response();
        }
    };

    let gen_params = GenerateParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        stop_token_ids: Vec::new(),
        prefill_step_size: 0,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let job = InferenceJob {
        messages: req.messages,
        tools: req.tools,
        template_opts,
        gen_params,
        grammar,
        session_id: req.session_id,
        cancel: cancel.clone(),
        tx,
    };

    if state.job_tx.send(job).await.is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "inference worker unavailable"}})),
        )
            .into_response();
    }

    if req.stream.unwrap_or(false) {
        let stream = build_openai_sse_stream(id, created, model_name, rx, CancelOnDrop(cancel));
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let _guard = CancelOnDrop(cancel);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<JsonValue> = Vec::new();
        let mut final_res: Option<GenerateResult> = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Parsed(ParsedEvent::Text(t)) | WorkerEvent::RawText(t) => {
                    content.push_str(&t);
                }
                WorkerEvent::Parsed(ParsedEvent::Reasoning(r)) => {
                    reasoning.push_str(&r);
                }
                WorkerEvent::Parsed(ParsedEvent::ToolCall {
                    id: tc_id,
                    name,
                    arguments,
                }) => {
                    tool_calls.push(json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments.to_string(),
                        }
                    }));
                }
                WorkerEvent::Done(done) => {
                    final_res = Some(done);
                    break;
                }
                WorkerEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": msg}})),
                    )
                        .into_response();
                }
            }
        }

        let Some(done) = final_res else {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "worker stopped without result"}})),
            )
                .into_response();
        };

        let mut msg_obj = serde_json::Map::new();
        msg_obj.insert("role".into(), json!("assistant"));
        msg_obj.insert(
            "content".into(),
            if content.is_empty() && !tool_calls.is_empty() {
                JsonValue::Null
            } else {
                json!(content)
            },
        );
        if !reasoning.is_empty() {
            msg_obj.insert("reasoning_content".into(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            msg_obj.insert("tool_calls".into(), JsonValue::Array(tool_calls));
        }
        let finish_reason = if msg_obj.contains_key("tool_calls") {
            "tool_calls"
        } else {
            done.finish_reason.as_str()
        };

        Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": JsonValue::Object(msg_obj),
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": done.prompt_tokens,
                "completion_tokens": done.completion_tokens,
                "total_tokens": done.prompt_tokens + done.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": done.cache_hit_tokens
                }
            },
            "timings": {
                "prompt_eval_ms": done.prefill_ms,
                "decode_ms": done.decode_ms,
                "prefill_tok_s": done.prefill_tok_s,
                "decode_tok_s": done.decode_tok_s,
                "grammar_masked_steps": done.grammar_masked_steps,
                "grammar_avg_mask_us": done.grammar_avg_mask_us,
                "ff_tokens_skipped": done.ff_tokens_skipped,
                "spec_drafted": done.spec_drafted,
                "spec_accepted": done.spec_accepted
            }
        }))
        .into_response()
    }
}

fn build_openai_sse_stream(
    id: String,
    created: u64,
    model: String,
    mut rx: mpsc::UnboundedReceiver<WorkerEvent>,
    guard: CancelOnDrop,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream(move |tx_sse| async move {
        let _keep_cancel_alive = guard;
        let mut tool_idx = 0usize;
        let mut emitted_tools = false;

        loop {
            let ev = tokio::select! {
                biased;
                _ = tx_sse.closed() => return,
                maybe_ev = rx.recv() => match maybe_ev {
                    Some(ev) => ev,
                    None => return,
                }
            };
            match ev {
                WorkerEvent::Parsed(ParsedEvent::Text(t)) | WorkerEvent::RawText(t) => {
                    let payload = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": t },
                            "finish_reason": null
                        }]
                    });
                    if tx_sse
                        .send(Ok(Event::default().data(payload.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
                WorkerEvent::Parsed(ParsedEvent::Reasoning(r)) => {
                    let payload = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": r },
                            "finish_reason": null
                        }]
                    });
                    if tx_sse
                        .send(Ok(Event::default().data(payload.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
                WorkerEvent::Parsed(ParsedEvent::ToolCall {
                    id: tc_id,
                    name,
                    arguments,
                }) => {
                    emitted_tools = true;
                    let payload = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tool_idx,
                                    "id": tc_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": arguments.to_string()
                                    }
                                }]
                            },
                            "finish_reason": null
                        }]
                    });
                    tool_idx += 1;
                    if tx_sse
                        .send(Ok(Event::default().data(payload.to_string())))
                        .is_err()
                    {
                        return;
                    }
                }
                WorkerEvent::Done(done) => {
                    let finish_reason = if emitted_tools {
                        "tool_calls"
                    } else {
                        done.finish_reason.as_str()
                    };
                    let final_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": done.prompt_tokens,
                            "completion_tokens": done.completion_tokens,
                            "total_tokens": done.prompt_tokens + done.completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": done.cache_hit_tokens
                            }
                        }
                    });
                    let _ = tx_sse.send(Ok(Event::default().data(final_chunk.to_string())));
                    let _ = tx_sse.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
                WorkerEvent::Error(msg) => {
                    let err_chunk = json!({"error": {"message": msg}});
                    let _ = tx_sse.send(Ok(Event::default().data(err_chunk.to_string())));
                    return;
                }
            }
        }
    })
}

fn async_stream<F, Fut>(f: F) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(mpsc::UnboundedSender<Result<Event, Infallible>>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(f(tx));
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
}

// ============================================================================
// Native Unix Domain Socket NDJSON Protocol (for agent-capy Provider trait)
// ============================================================================

#[derive(Debug, Deserialize)]
struct UdsRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<JsonValue>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<JsonValue>,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum UdsEvent {
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: JsonValue,
    },
    Done {
        usage: UdsUsage,
        prompt_eval_ms: f64,
        decode_ms: f64,
        cache_hit_tokens: usize,
        finish_reason: String,
        grammar_masked_steps: usize,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Serialize)]
struct UdsUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
}

const MAX_CONCURRENT_UDS_CLIENTS: usize = 64;
const MAX_UDS_REQUEST_BYTES: usize = 16 * 1024 * 1024;
const UDS_REQUEST_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

async fn read_uds_request_line_bounded<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
    timeout: std::time::Duration,
) -> Result<Option<String>> {
    use tokio::io::AsyncReadExt;

    let mut raw = Vec::new();
    let mut limited = reader.take((max_bytes + 1) as u64);
    let n = tokio::time::timeout(timeout, limited.read_until(b'\n', &mut raw))
        .await
        .map_err(|_| anyhow::anyhow!("UDS request read timed out"))??;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > max_bytes {
        anyhow::bail!("UDS request line exceeds maximum allowed size ({max_bytes} bytes)");
    }
    if raw.ends_with(b"\n") {
        raw.pop();
    }
    if raw.ends_with(b"\r") {
        raw.pop();
    }
    let line = String::from_utf8(raw).context("UDS request line is not valid UTF-8")?;
    Ok(Some(line))
}

async fn handle_uds_client(stream: tokio::net::UnixStream, state: AppState) -> Result<()> {
    use tokio::io::AsyncReadExt;

    let (reader, mut writer) = stream.into_split();
    let mut buf_reader = BufReader::new(reader);
    let line = match read_uds_request_line_bounded(
        &mut buf_reader,
        MAX_UDS_REQUEST_BYTES,
        UDS_REQUEST_READ_TIMEOUT,
    )
    .await
    {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(()),
        Err(e) => {
            let _ = write_ndjson(
                &mut writer,
                &UdsEvent::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return Ok(());
        }
    };
    let req: UdsRequest = match serde_json::from_str(&line) {
        Ok(r) => r,
        Err(e) => {
            write_ndjson(
                &mut writer,
                &UdsEvent::Error {
                    message: e.to_string(),
                },
            )
            .await?;
            return Ok(());
        }
    };

    let prefilled_user = req.enable_thinking == Some(false)
        && req.tools.as_ref().map(|t| t.is_empty()).unwrap_or(true);
    let grammar = match compile_request_grammar(
        state.grammar_factory.clone(),
        req.tools.clone(),
        req.response_format.clone(),
        prefilled_user,
    )
    .await
    {
        Ok(g) => g,
        Err(message) => {
            write_ndjson(&mut writer, &UdsEvent::Error { message }).await?;
            return Ok(());
        }
    };

    let max_tokens = match resolve_max_tokens(req.max_tokens) {
        Ok(n) => n,
        Err(message) => {
            write_ndjson(&mut writer, &UdsEvent::Error { message }).await?;
            return Ok(());
        }
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelOnDrop(cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let job = InferenceJob {
        messages: req.messages,
        tools: req.tools,
        template_opts: TemplateOptions {
            reasoning_effort: req.reasoning_effort,
            enable_thinking: req.enable_thinking,
            response_format: req.response_format,
        },
        gen_params: GenerateParams {
            max_tokens,
            temperature: req.temperature.unwrap_or(0.0),
            stop_token_ids: Vec::new(),
            prefill_step_size: 0,
        },
        grammar,
        session_id: req.session_id,
        cancel: cancel.clone(),
        tx,
    };

    if state.job_tx.send(job).await.is_err() {
        write_ndjson(
            &mut writer,
            &UdsEvent::Error {
                message: "worker unavailable".into(),
            },
        )
        .await?;
        return Ok(());
    }

    let mut emitted_tools = false;
    let mut discard = [0u8; 64];
    loop {
        let ev = tokio::select! {
            biased;
            read_res = buf_reader.read(&mut discard) => {
                match read_res {
                    Ok(0) | Err(_) => {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    Ok(_) => continue,
                }
            }
            maybe_ev = rx.recv() => match maybe_ev {
                Some(ev) => ev,
                None => break,
            }
        };

        let uds_ev = match ev {
            WorkerEvent::Parsed(ParsedEvent::Text(text)) | WorkerEvent::RawText(text) => {
                UdsEvent::TextDelta { text }
            }
            WorkerEvent::Parsed(ParsedEvent::Reasoning(text)) => UdsEvent::ReasoningDelta { text },
            WorkerEvent::Parsed(ParsedEvent::ToolCall {
                id,
                name,
                arguments,
            }) => {
                emitted_tools = true;
                UdsEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }
            }
            WorkerEvent::Done(done) => UdsEvent::Done {
                usage: UdsUsage {
                    prompt_tokens: done.prompt_tokens,
                    completion_tokens: done.completion_tokens,
                },
                prompt_eval_ms: done.prefill_ms,
                decode_ms: done.decode_ms,
                cache_hit_tokens: done.cache_hit_tokens,
                finish_reason: if emitted_tools {
                    "tool_calls".to_string()
                } else {
                    done.finish_reason
                },
                grammar_masked_steps: done.grammar_masked_steps,
            },
            WorkerEvent::Error(message) => UdsEvent::Error { message },
        };
        let is_terminal = matches!(uds_ev, UdsEvent::Done { .. } | UdsEvent::Error { .. });
        if write_ndjson(&mut writer, &uds_ev).await.is_err() {
            cancel.store(true, Ordering::Relaxed);
            break;
        }
        if is_terminal {
            break;
        }
    }
    Ok(())
}

async fn write_ndjson<W: AsyncWriteExt + Unpin, T: Serialize>(w: &mut W, val: &T) -> Result<()> {
    let mut s = serde_json::to_string(val)?;
    s.push('\n');
    w.write_all(s.as_bytes()).await?;
    w.flush().await?;
    Ok(())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MuseGlimmer;

    #[test]
    fn sample_batch_with_temps_handles_nan_and_mixed_temperatures() -> Result<()> {
        let logits = Array::from_slice(
            &[
                0.1f32, 4.0, -1.0, 0.0, // row 0: argmax = 1
                -2.0, 0.5, 9.0, 0.1, // row 1: argmax = 2
            ],
            &[2, 4],
        );
        let greedy = sample_batch_with_temps(&logits, &[0.0, f32::NAN])?;
        assert_eq!(read_u32_vec(&greedy)?, vec![1, 2]);

        let mixed = sample_batch_with_temps(&logits, &[f32::INFINITY, 0.7])?;
        let ids = read_u32_vec(&mixed)?;
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0], 1);
        assert!(ids[1] < 4);
        Ok(())
    }

    #[test]
    fn speculative_early_stop_rolls_back_cache_to_exact_emitted_prefix() -> Result<()> {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32)?;
        let prompt = [1i32, 2, 3, 4, 5, 6];
        let x_p = Array::from_slice(&prompt, &[1, prompt.len() as i32]);
        let mut cache = model.make_cache();
        let _ = model.forward(&x_p, &mut cache)?;
        assert_eq!(cache.offset(), 6);

        // Simulate verifying k=4 draft tokens (5 tokens fed: anchor + 4 draft),
        // where token 2 in outcome.emitted hits a stop token (emitted_count = 2 < 5).
        let prev_cache = cache.clone();
        let verify = Array::from_slice(&[7i32, 8, 9, 10, 11], &[1, 5]);
        let _ = model.forward(&verify, &mut cache)?;
        assert_eq!(cache.offset(), 11);

        let emitted_count = 2i32;
        cache.rollback_speculative(prev_cache, 5, emitted_count)?;
        // Cache must now hold exactly `prompt (6) + [anchor, draft[0]] (2) = 8`, matching
        // `prompt + generated[..len-1]` when `generated` gained 2 tokens (draft[0], stop_tok).
        assert_eq!(cache.offset(), 8);
        Ok(())
    }

    #[tokio::test]
    async fn compile_request_grammar_rejects_oversized_schemas() {
        let huge = "x".repeat(MAX_SCHEMA_BYTES + 128);
        let rf = json!({
            "type": "json_schema",
            "json_schema": { "schema": { "type": "string", "description": huge } }
        });
        let err = compile_request_grammar(None, None, Some(rf), false)
            .await
            .err()
            .expect("oversized schema must be rejected");
        assert!(err.contains("exceeds maximum allowed"), "got: {err}");
    }

    #[test]
    fn mixed_batch_stage_a_subgather_samples_exact_rows() -> Result<()> {
        let batch_logits = Array::from_slice(
            &[
                0.1f32, 5.0, -1.0, 0.0, // row 0 (Stage A): argmax = 1
                9.0, 0.0, 0.0, 0.0, // row 1 (Stage B, skipped by subgather)
                -2.0, 0.5, 0.1, 8.0, // row 2 (Stage A): argmax = 3
            ],
            &[3, 4],
        );
        let idx_arr = Array::from_slice(&[0i32, 2], &[2]);
        let sub = batch_logits.index(&idx_arr);
        let sampled = sample_batch_with_temps(&sub, &[0.0, 0.0])?;
        assert_eq!(read_u32_vec(&sampled)?, vec![1, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn read_uds_request_line_bounded_rejects_oversized_and_reads_valid() {
        let ok_data = b"{\"messages\":[]}\n";
        let mut cur = BufReader::new(&ok_data[..]);
        let line = read_uds_request_line_bounded(&mut cur, 64, std::time::Duration::from_secs(1))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(line, "{\"messages\":[]}");

        let huge = [b'a'; 128];
        let mut cur_huge = BufReader::new(&huge[..]);
        let err =
            read_uds_request_line_bounded(&mut cur_huge, 64, std::time::Duration::from_secs(1))
                .await
                .unwrap_err();
        assert!(err.to_string().contains("exceeds maximum"), "{err}");
    }
}
