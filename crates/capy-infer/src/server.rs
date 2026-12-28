use crate::chat::{ChatMessage, MuseStreamParser, ParsedEvent, TemplateOptions};
use crate::dflash::{DFlash2DraftModel, DFlashCache};
use crate::engine::{Engine, GenerateParams, GenerateResult};
use crate::grammar::{apply_mask_to_logits, sample_masked_logits, TwoStageGrammar};
use crate::kv_cache::ModelCache;
use crate::kv_store::KvDiskStore;
use crate::radix::RadixCache;
use crate::speculative::{propose_ngram, verify_proposal_logits, DraftProposal};
use anyhow::{Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures_util::stream::Stream;
use mlx_rs::{
    ops::{self, indexing::IndexOp},
    Array, Dtype,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::mpsc;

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
    session_id: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::UnboundedSender<WorkerEvent>,
}

/// Active sequence executing inside the continuous iteration-level batching loop (NG3.8).
struct ActiveSeq {
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    cache: ModelCache,
    cache_hit_tokens: usize,
    prefill_ms: f64,
    decode_start: Instant,
    prev_decoded: String,
    parser: Option<MuseStreamParser>,
    use_muse_parser: bool,
    need_raw_decode: bool,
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
    job_tx: mpsc::Sender<InferenceJob>,
}

/// Drop guard that flips the cooperative cancellation flag as soon as an HTTP SSE or UDS client disconnects.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub async fn run_server(cfg: ServeConfig) -> Result<()> {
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
    crate::model::set_batched_sdpa(cfg.batched_sdpa);
    crate::model::set_compiled_fusion(cfg.compile_fusion);
    let (job_tx, mut job_rx) = mpsc::channel::<InferenceJob>(128);

    // Dedicated Metal GPU worker thread running RadixCache + KvDiskStore + continuous batching.
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<f64>>();
    std::thread::Builder::new()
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
            let mut radix = RadixCache::new(&engine.model.config, kv_budget_bytes);
            let disk_store = kv_disk_dir.and_then(|dir| {
                let hash = KvDiskStore::compute_model_hash(&model_dir).ok()?;
                KvDiskStore::new(dir, kv_disk_budget_bytes, hash, &engine.model.config).ok()
            });
            let _ = ready_tx.send(Ok(load_s));

            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut pending: std::collections::VecDeque<InferenceJob> =
                std::collections::VecDeque::new();
            let mut lookahead: Option<PendingLookahead> = None;

            loop {
                if active.is_empty() && pending.is_empty() {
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

                if !pending.is_empty() && active.len() < max_batch_size {
                    if let Some(la) = lookahead.take() {
                        la.rollback(&mut active);
                    }
                    while active.len() < max_batch_size {
                        let Some(job) = pending.pop_front() else {
                            break;
                        };
                        if job.cancel.load(Ordering::Relaxed) {
                            continue;
                        }
                        match admit_prefill_job(
                            &engine,
                            draft_model.as_ref(),
                            draft_block_size,
                            draft_adaptive,
                            &mut radix,
                            disk_store.as_ref(),
                            default_prefill_step,
                            job,
                        ) {
                            Ok(Some(seq)) => active.push(seq),
                            Ok(None) => {}
                            Err(e) => {
                                tracing::error!(error = %e, "job prefill error");
                            }
                        }
                        while let Ok(job) = job_rx.try_recv() {
                            pending.push_back(job);
                        }
                    }
                }

                if active.is_empty() {
                    lookahead = None;
                    continue;
                }

                step_active_batch(
                    &engine,
                    draft_model.as_ref(),
                    draft_block_size,
                    draft_adaptive,
                    &mut radix,
                    disk_store.as_ref(),
                    &mut active,
                    &mut lookahead,
                    use_async_eval,
                    use_ff_tokens,
                    spec_ngram,
                );
            }
        })
        .context("spawning GPU worker thread")?;

    let load_s = ready_rx
        .await
        .context("GPU worker exited before loading model")??;
    let active_gib = mlx_rs::memory::active_memory().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    tracing::info!(
        model = %cfg.model_name,
        load_s = format_args!("{load_s:.2}"),
        mlx_active_gib = format_args!("{active_gib:.2}"),
        kv_budget_gb = cfg.kv_budget_gb,
        max_batch_size = max_batch_size,
        "capy-infer ready"
    );

    let state = AppState {
        model_name: cfg.model_name.clone(),
        job_tx,
    };

    let mut handles = Vec::new();

    if let Some(addr) = cfg.http_addr.clone() {
        let app = Router::new()
            .route("/health", get(http_health))
            .route("/v1/models", get(http_models))
            .route("/v1/chat/completions", post(http_chat_completions))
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
        if sock_path.exists() {
            let _ = std::fs::remove_file(&sock_path);
        }
        if let Some(parent) = sock_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(&sock_path)
            .with_context(|| format!("binding Unix socket {}", sock_path.display()))?;
        tracing::info!(socket = %sock_path.display(), "listening on Unix domain socket (NDJSON)");
        let uds_state = state.clone();
        handles.push(tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let st = uds_state.clone();
                        tokio::spawn(async move {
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

    anyhow::ensure!(
        !handles.is_empty(),
        "at least one of --http or --socket must be specified"
    );

    tokio::signal::ctrl_c().await?;
    tracing::info!("received Ctrl-C, shutting down capy-infer");
    if let Some(sock_path) = cfg.socket_path {
        let _ = std::fs::remove_file(sock_path);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn admit_prefill_job(
    engine: &Engine,
    draft_model: Option<&DFlash2DraftModel>,
    draft_block_size: usize,
    draft_adaptive: bool,
    radix: &mut RadixCache,
    disk_store: Option<&KvDiskStore>,
    default_prefill_step: usize,
    job: InferenceJob,
) -> Result<Option<ActiveSeq>> {
    let InferenceJob {
        messages,
        tools,
        template_opts,
        mut gen_params,
        session_id,
        cancel,
        tx,
    } = job;

    if gen_params.prefill_step_size == 0 {
        gen_params.prefill_step_size = default_prefill_step;
    }

    let (prompt_ids, use_muse_parser) = match &engine.chat_template {
        Some(tmpl) => {
            let rendered = match tmpl.render(&messages, tools.as_deref(), &template_opts) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("chat template error: {e:#}")));
                    return Ok(None);
                }
            };
            let ids = match engine.encode_chat_prompt(&rendered) {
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
            let ids = match engine.encode_prompt(&raw) {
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

    let mut grammar = match &engine.grammar_factory {
        Some(gf) => match TwoStageGrammar::new(
            gf,
            tools.as_deref(),
            template_opts.response_format.as_ref(),
            prefilled_user,
        ) {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!(error = %e, "could not compile llguidance grammar; continuing unconstrained");
                None
            }
        },
        None => None,
    };

    // 1. Check in-memory RadixAttention prefix tree first; fall back to disk KV store on `--resume`.
    let (mut cache, cache_hit_tokens) = match radix.match_prefix(&prompt_ids)? {
        Some((c, hit)) => (c, hit),
        None => {
            if let (Some(ds), Some(sid)) = (disk_store, session_id.as_deref()) {
                match ds.load(sid, &prompt_ids)? {
                    Some((c, hit)) => {
                        tracing::info!(session_id = sid, hit_tokens = hit, "restored KV cache from disk");
                        (c, hit)
                    }
                    None => (engine.model.make_cache(), 0),
                }
            } else {
                (engine.model.make_cache(), 0)
            }
        }
    };

    let uncached = &prompt_ids[cache_hit_tokens..];
    let step_size = gen_params.prefill_step_size.max(1);
    let draft_keep_start = draft_model
        .map(|dm| uncached.len().saturating_sub(dm.config.context_window_limit()))
        .unwrap_or(usize::MAX);
    let mut draft_captured_chunks: Vec<Array> = Vec::new();
    let t_prefill = Instant::now();
    let mut last_logits: Option<Array> = None;
    let mut pos = 0;
    while pos < uncached.len() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let end = (pos + step_size).min(uncached.len());
        let chunk_i32: Vec<i32> = uncached[pos..end].iter().map(|&id| id as i32).collect();
        let x = Array::from_slice(&chunk_i32, &[1, chunk_i32.len() as i32]);
        let logits = if let Some(dm) =
            draft_model.filter(|_| end > draft_keep_start && grammar.is_none())
        {
            let (l, cap) = engine.model.forward_capture_hidden(
                &x,
                &mut cache,
                &dm.config.target_layer_ids,
            )?;
            let slice_from = draft_keep_start.saturating_sub(pos) as i32;
            let cap_keep = if slice_from > 0 {
                cap.index((.., slice_from.., ..))
            } else {
                cap
            };
            draft_captured_chunks.push(cap_keep);
            l
        } else {
            engine.model.forward(&x, &mut cache)?
        };
        if end == uncached.len() {
            last_logits = Some(logits.index((0, (chunk_i32.len() - 1) as i32, ..)));
        } else {
            for lc in &cache.layers {
                let kv = match lc {
                    crate::kv_cache::LayerCache::Full(f) => f.keys_and_values().ok(),
                    crate::kv_cache::LayerCache::Sliding(s) => s.keys_and_values().ok(),
                };
                if let Some((k, v)) = kv {
                    k.eval()?;
                    v.eval()?;
                }
            }
            if let Some(last_cap) = draft_captured_chunks.last() {
                last_cap.eval()?;
            }
        }
        pos = end;
    }

    let first_logits = last_logits.expect("uncached slice was non-empty");
    let (draft_cache, draft_pending_hidden) = match draft_model.filter(|_| grammar.is_none()) {
        Some(dm) if !draft_captured_chunks.is_empty() => {
            let mut dc = dm.make_cache();
            dc.advance_all_offsets((cache_hit_tokens + draft_keep_start) as i32);
            let pending_h = if draft_captured_chunks.len() == 1 {
                draft_captured_chunks.pop().unwrap()
            } else {
                let refs: Vec<&Array> = draft_captured_chunks.iter().collect();
                ops::concatenate(&refs, 1)?
            };
            (Some(dc), Some(pending_h))
        }
        _ => (None, None),
    };
    // Immediately insert the full prompt KV into RadixCache so concurrent sibling attempts
    // waiting behind us in the batch get a 100% shared prefix hit right away!
    let _ = radix.insert(&prompt_ids, &cache);

    let first_id = sample_row(&first_logits, gen_params.temperature, grammar.as_mut())?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let stop_ids = if gen_params.stop_token_ids.is_empty() {
        engine.model.config.eos_token_ids.clone()
    } else {
        gen_params.stop_token_ids
    };

    let need_raw_decode = (use_muse_parser && !prefilled_user) || grammar.is_some();
    let parser = if use_muse_parser {
        Some(MuseStreamParser::new(prefilled_user))
    } else {
        None
    };

    let initial_block = if draft_adaptive {
        5.min(draft_block_size).max(2)
    } else {
        draft_block_size
    };

    let mut seq = ActiveSeq {
        prompt_ids,
        generated_ids: vec![first_id],
        cache,
        cache_hit_tokens,
        prefill_ms,
        decode_start: Instant::now(),
        prev_decoded: String::new(),
        parser,
        use_muse_parser,
        need_raw_decode,
        grammar,
        draft_cache,
        draft_pending_hidden,
        draft_cur_block: initial_block,
        draft_recent: std::collections::VecDeque::with_capacity(8),
        spec_drafted: 0,
        spec_accepted: 0,
        max_tokens: gen_params.max_tokens.max(1),
        temperature: gen_params.temperature,
        stop_ids,
        session_id,
        cancel,
        tx,
    };

    let keep_going = emit_step(engine, &mut seq, first_id)?;
    let hit_stop = seq.stop_ids.contains(&first_id);
    let reached_max = seq.generated_ids.len() >= seq.max_tokens;

    if hit_stop || reached_max || !keep_going || seq.cancel.load(Ordering::Relaxed) {
        let reason = if hit_stop {
            "stop"
        } else if !keep_going || seq.cancel.load(Ordering::Relaxed) {
            "cancelled"
        } else {
            "length"
        };
        finalize_seq(engine, radix, disk_store, seq, reason);
        Ok(None)
    } else {
        Ok(Some(seq))
    }
}

struct PendingLookahead {
    /// Sampled GPU token IDs `[B]` for the already-queued next decode step.
    next_tokens: Array,
    /// Copy-on-write O(1) cache snapshots from BEFORE the lookahead step ran,
    /// used to cleanly roll back if any sequence hits EOS/cancel/admission.
    prev_caches: Vec<ModelCache>,
}

impl PendingLookahead {
    fn rollback(self, active: &mut [ActiveSeq]) {
        for (seq, prev) in active.iter_mut().zip(self.prev_caches.into_iter()) {
            seq.cache = prev;
        }
    }
}

/// Sample an entire unconstrained batch `[B, vocab]` in ONE GPU kernel (no per-seq eval loop!).
fn sample_batch_unconstrained(batch_logits: &Array, active: &[ActiveSeq]) -> Result<Array> {
    let b = active.len();
    let all_greedy = active.iter().all(|s| s.temperature <= 0.0);
    if all_greedy {
        return Ok(ops::indexing::argmax_axis(batch_logits, -1, None)?);
    }
    let first_t = active[0].temperature;
    let same_pos_temp = first_t > 0.0 && active.iter().all(|s| (s.temperature - first_t).abs() < 1e-6);
    if same_pos_temp {
        let inv_t = Array::from_f32(1.0 / first_t).as_dtype(batch_logits.dtype())?;
        let scaled = batch_logits.multiply(&inv_t)?;
        return Ok(mlx_rs::random::categorical(&scaled, None, None, None)?);
    }
    // Mixed temperatures: build lazy 1D tokens and stack into one `[B]` GPU array
    let mut parts = Vec::with_capacity(b);
    for (idx, seq) in active.iter().enumerate() {
        let row = batch_logits.index((idx as i32, ..));
        let tok = if seq.temperature <= 0.0 {
            ops::indexing::argmax(&row, None)?
        } else {
            let inv_t = Array::from_f32(1.0 / seq.temperature).as_dtype(row.dtype())?;
            let scaled = row.multiply(&inv_t)?;
            mlx_rs::random::categorical(&scaled, None, None, None)?
        };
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

/// Execute ONE batched Metal decode forward pass across all active sequences simultaneously,
/// using single-sync batched GPU sampling + optional 1-step `async_eval` GPU pipelining!
#[allow(clippy::too_many_arguments)]
fn step_active_batch(
    engine: &Engine,
    draft_model: Option<&DFlash2DraftModel>,
    draft_block_size: usize,
    draft_adaptive: bool,
    radix: &mut RadixCache,
    disk_store: Option<&KvDiskStore>,
    active: &mut Vec<ActiveSeq>,
    lookahead: &mut Option<PendingLookahead>,
    use_async_eval: bool,
    use_ff_tokens: bool,
    spec_ngram: usize,
) {
    // Check if any active sequence was cancelled before stepping.
    let any_cancelled = active.iter().any(|s| s.cancel.load(Ordering::Relaxed));
    if any_cancelled {
        if let Some(la) = lookahead.take() {
            la.rollback(active);
        }
        let mut i = 0;
        while i < active.len() {
            if active[i].cancel.load(Ordering::Relaxed) {
                let seq = active.swap_remove(i);
                finalize_seq(engine, radix, disk_store, seq, "cancelled");
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            return;
        }
    }

    let all_unconstrained = active.iter().all(|s| s.grammar.is_none());

    // Lever 4 (`--spec-ngram <k>`) & Lever 5 (`--draft-model <dir>` DFlash-2):
    // Lossless speculative decoding for single unconstrained stream.
    // If both are enabled, zero-cost n-gram lookup gets first crack on verbatim repeats, and
    // DFlash-2 handles every non-matching step (keeping DFlash hidden states synchronized!).
    if active.len() == 1 && all_unconstrained && lookahead.is_none() {
        let remaining = active[0].max_tokens.saturating_sub(active[0].generated_ids.len());
        if remaining >= 2 {
            let ngram_draft = if spec_ngram > 0 {
                let max_k = spec_ngram.min(remaining - 1);
                propose_ngram(&active[0].prompt_ids, &active[0].generated_ids, max_k)
            } else {
                Vec::new()
            };

            let dflash_active = draft_model.is_some() && active[0].draft_cache.is_some();
            let mut used_dflash = false;
            let proposal = if !ngram_draft.is_empty() {
                DraftProposal {
                    tokens: ngram_draft,
                    stochastic: None,
                }
            } else if let Some(dm) = draft_model.filter(|_| dflash_active) {
                let target_bsz = if draft_adaptive {
                    active[0].draft_cur_block
                } else {
                    draft_block_size
                };
                let block_sz = target_bsz
                    .clamp(2, dm.config.block_size)
                    .min(remaining + 1);
                let anchor = *active[0].generated_ids.last().unwrap();
                let temp = active[0].temperature;
                let pending_h = active[0].draft_pending_hidden.take();
                match dm.draft_block(
                    &engine.model,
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
                        tracing::warn!(error = %e, "DFlash-2 draft step failed; disabling DFlash for sequence");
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

            if !proposal.tokens.is_empty() {
                let seq = &mut active[0];
                let k = proposal.tokens.len();
                let prev_cache = seq.cache.clone();
                let mut x_in = Vec::with_capacity(k + 1);
                x_in.push(*seq.generated_ids.last().unwrap() as i32);
                for &tok in &proposal.tokens {
                    x_in.push(tok as i32);
                }
                let x = Array::from_slice(&x_in, &[1, x_in.len() as i32]);

                let t_verify = Instant::now();
                let verify_res = if let Some(dm) = draft_model.filter(|_| seq.draft_cache.is_some()) {
                    engine
                        .model
                        .forward_capture_hidden(&x, &mut seq.cache, &dm.config.target_layer_ids)
                        .and_then(|(logits, cap)| {
                            let outcome =
                                verify_proposal_logits(&logits, &proposal, seq.temperature)?;
                            Ok((outcome, Some(cap)))
                        })
                } else {
                    engine
                        .model
                        .forward(&x, &mut seq.cache)
                        .and_then(|logits| {
                            let outcome =
                                verify_proposal_logits(&logits, &proposal, seq.temperature)?;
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
                        seq.spec_drafted += k;
                        seq.spec_accepted += outcome.accepted;
                        if used_dflash && draft_adaptive {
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
                                        (seq.draft_cur_block + 2).min(draft_block_size);
                                } else if rate < 0.45 {
                                    seq.draft_cur_block =
                                        seq.draft_cur_block.saturating_sub(1).max(3);
                                }
                            }
                        }
                        let keep_new = (outcome.accepted + 1) as i32;
                        if let Err(e) =
                            seq.cache
                                .rollback_speculative(prev_cache, (k + 1) as i32, keep_new)
                        {
                            let msg = format!("speculative rollback error: {e:#}");
                            let s = active.remove(0);
                            let _ = s.tx.send(WorkerEvent::Error(msg));
                            return;
                        }
                        if let Some(cap) = captured_opt {
                            let new_h = cap.index((.., ..keep_new, ..));
                            seq.draft_pending_hidden = match seq.draft_pending_hidden.take() {
                                Some(prev_h) => ops::concatenate(&[&prev_h, &new_h], 1).ok(),
                                None => Some(new_h),
                            };
                        }
                        let mut finish_reason: Option<&str> = None;
                        for tok in outcome.emitted {
                            seq.generated_ids.push(tok);
                            let keep = match emit_step(engine, seq, tok) {
                                Ok(k) => k,
                                Err(e) => {
                                    let _ = seq
                                        .tx
                                        .send(WorkerEvent::Error(format!("decode error: {e:#}")));
                                    false
                                }
                            };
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
                        }
                        if let Some(reason) = finish_reason {
                            let finished = active.remove(0);
                            finalize_seq(engine, radix, disk_store, finished, reason);
                        }
                        return;
                    }
                    Err(e) => {
                        seq.cache = prev_cache;
                        let msg = format!("speculative verify error: {e:#}");
                        let s = active.remove(0);
                        let _ = s.tx.send(WorkerEvent::Error(msg));
                        return;
                    }
                }
            }
        }
    }

    // If we fall through to batched decode with >1 active streams, invalidate DFlash draft caches
    // (batched decode skips hidden-state capture so c4 stays at full 57+ tok/s throughput).
    if active.len() > 1 {
        for s in active.iter_mut() {
            s.draft_cache = None;
            s.draft_pending_hidden = None;
        }
    }

    // Fast path: ALL active sequences are unconstrained -> single batched GPU sample + optional 1-step async_eval!
    let sampled_ids: Vec<u32> = if all_unconstrained {
        // 1. Obtain the GPU `[B]` token array for THIS step (either already queued by lookahead or computed now).
        let cur_tokens_gpu = match lookahead.take() {
            Some(la) => la.next_tokens,
            None => {
                let last_tokens: Vec<i32> = active
                    .iter()
                    .map(|s| *s.generated_ids.last().unwrap() as i32)
                    .collect();
                let mut cache_refs: Vec<&mut ModelCache> =
                    active.iter_mut().map(|s| &mut s.cache).collect();
                match engine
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

        // 2. If async_eval pipelining is enabled AND every sequence has >= 2 tokens left before max_tokens,
        //    immediately enqueue NEXT step's GPU graph BEFORE syncing `cur_tokens_gpu` to CPU!
        let can_pipeline = use_async_eval
            && !(spec_ngram > 0 && active.len() == 1)
            && !(draft_model.is_some() && active.len() == 1 && active[0].draft_cache.is_some())
            && active
                .iter()
                .all(|s| s.generated_ids.len() + 1 < s.max_tokens);
        if can_pipeline {
            let prev_caches: Vec<ModelCache> = active.iter().map(|s| s.cache.clone()).collect();
            let b = active.len() as i32;
            let next_in = cur_tokens_gpu
                .as_dtype(Dtype::Int32)
                .and_then(|a| a.reshape(&[b, 1]));
            if let Ok(x_next) = next_in {
                let mut cache_refs: Vec<&mut ModelCache> =
                    active.iter_mut().map(|s| &mut s.cache).collect();
                if let Ok(next_toks) = engine
                    .model
                    .forward_batch_decode_array(&x_next, &mut cache_refs)
                    .and_then(|logits| sample_batch_unconstrained(&logits, active))
                {
                    let _ = mlx_rs::transforms::async_eval([&next_toks]);
                    *lookahead = Some(PendingLookahead {
                        next_tokens: next_toks,
                        prev_caches,
                    });
                } else {
                    for (seq, prev) in active.iter_mut().zip(prev_caches.into_iter()) {
                        seq.cache = prev;
                    }
                }
            }
        }

        // 3. Now sync THIS step's `[B]` tokens to CPU (overlapped with Metal running next step!).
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
        // Mixed/constrained path: discard any lookahead.
        if let Some(la) = lookahead.take() {
            la.rollback(active);
        }

        // Lever 2 (`--ff-tokens`): if a single constrained sequence has grammar-forced
        // boilerplate tokens ready right now, feed `[prev_tok, ff[0..k]]` in ONE pass and
        // immediately sample the next token from the last position (k+1 tokens in 1 GPU pass!).
        if use_ff_tokens && active.len() == 1 {
            let ff = active[0]
                .grammar
                .as_mut()
                .filter(|g| g.is_active())
                .map(|g| g.consume_ff_tokens())
                .unwrap_or_default();
            if !ff.is_empty() {
                let seq = &mut active[0];
                let remaining = seq.max_tokens.saturating_sub(seq.generated_ids.len());
                let take_ff: Vec<u32> = ff.into_iter().take(remaining).collect();
                if !take_ff.is_empty() {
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
                    let x = Array::from_slice(&chunk_in, &[1, chunk_in.len() as i32]);
                    match engine.model.forward(&x, &mut seq.cache) {
                        Ok(logits) => {
                            let mut keep = true;
                            let mut hit_stop = false;
                            for &tok in &take_ff {
                                seq.generated_ids.push(tok);
                                if let Ok(k) = emit_step_no_grammar(engine, seq, tok) {
                                    if !k {
                                        keep = false;
                                        break;
                                    }
                                }
                                if seq.stop_ids.contains(&tok) {
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if can_sample_bonus && keep && !hit_stop && !seq.cancel.load(Ordering::Relaxed) {
                                let last_pos = (chunk_in.len() - 1) as i32;
                                let last_row = logits.index((0, last_pos, ..));
                                if let Ok(bonus_id) = sample_row(&last_row, seq.temperature, seq.grammar.as_mut()) {
                                    seq.generated_ids.push(bonus_id);
                                    if let Ok(k) = emit_step(engine, seq, bonus_id) {
                                        if !k {
                                            keep = false;
                                        }
                                    }
                                    if seq.stop_ids.contains(&bonus_id) {
                                        hit_stop = true;
                                    }
                                }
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
                                let finished = active.remove(0);
                                finalize_seq(engine, radix, disk_store, finished, reason);
                            }
                            return;
                        }
                        Err(e) => {
                            let msg = format!("fast-forward error: {e:#}");
                            let s = active.remove(0);
                            let _ = s.tx.send(WorkerEvent::Error(msg));
                            return;
                        }
                    }
                }
            }
        }

        let last_tokens: Vec<i32> = active
            .iter()
            .map(|s| *s.generated_ids.last().unwrap() as i32)
            .collect();
        let mut cache_refs: Vec<&mut ModelCache> =
            active.iter_mut().map(|s| &mut s.cache).collect();
        let batch_logits = match engine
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

        let mut ids = Vec::with_capacity(active.len());
        for (idx, seq) in active.iter_mut().enumerate() {
            let row = batch_logits.index((idx as i32, ..));
            match sample_row(&row, seq.temperature, seq.grammar.as_mut()) {
                Ok(tok) => ids.push(tok),
                Err(e) => {
                    let _ = seq
                        .tx
                        .send(WorkerEvent::Error(format!("sampling error: {e:#}")));
                    ids.push(u32::MAX);
                }
            }
        }
        ids
    };

    // Stream deltas and retire any completed / cancelled sequences.
    let mut finished_indices = Vec::new();
    for (idx, (&next_id, seq)) in sampled_ids.iter().zip(active.iter_mut()).enumerate() {
        if next_id == u32::MAX {
            finished_indices.push((idx, "error"));
            continue;
        }
        seq.generated_ids.push(next_id);
        let keep = match emit_step(engine, seq, next_id) {
            Ok(k) => k,
            Err(e) => {
                let _ = seq.tx.send(WorkerEvent::Error(format!("decode error: {e:#}")));
                false
            }
        };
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

    // If any sequence retired, roll back the 1-step lookahead so caches match exact emitted tokens!
    if !finished_indices.is_empty() {
        if let Some(la) = lookahead.take() {
            la.rollback(active);
        }
        for (idx, reason) in finished_indices.into_iter().rev() {
            let seq = active.remove(idx);
            if reason != "error" {
                finalize_seq(engine, radix, disk_store, seq, reason);
            }
        }
    }
}

fn emit_step_no_grammar(engine: &Engine, seq: &mut ActiveSeq, _token_id: u32) -> Result<bool> {
    let decoded = if seq.need_raw_decode {
        engine.decode_raw(&seq.generated_ids)?
    } else {
        engine.decode_tokens(&seq.generated_ids)?
    };
    let delta = if decoded.len() >= seq.prev_decoded.len()
        && decoded.is_char_boundary(seq.prev_decoded.len())
    {
        decoded[seq.prev_decoded.len()..].to_string()
    } else {
        String::new()
    };
    seq.prev_decoded = decoded;

    if let Some(parser) = seq.parser.as_mut() {
        for ev in parser.push(&delta) {
            if seq.tx.send(WorkerEvent::Parsed(ev)).is_err() {
                return Ok(false);
            }
        }
    } else if !seq.use_muse_parser && !delta.is_empty() {
        if seq.tx.send(WorkerEvent::RawText(delta)).is_err() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn emit_step(engine: &Engine, seq: &mut ActiveSeq, token_id: u32) -> Result<bool> {
    let decoded = if seq.need_raw_decode {
        engine.decode_raw(&seq.generated_ids)?
    } else {
        engine.decode_tokens(&seq.generated_ids)?
    };
    let delta = if decoded.len() >= seq.prev_decoded.len()
        && decoded.is_char_boundary(seq.prev_decoded.len())
    {
        decoded[seq.prev_decoded.len()..].to_string()
    } else {
        String::new()
    };
    seq.prev_decoded = decoded;

    if let Some(g) = seq.grammar.as_mut() {
        let _ = g.on_token(token_id, &delta);
    }

    if let Some(parser) = seq.parser.as_mut() {
        for ev in parser.push(&delta) {
            if seq.tx.send(WorkerEvent::Parsed(ev)).is_err() {
                return Ok(false);
            }
        }
    } else if !seq.use_muse_parser && !delta.is_empty() {
        if seq.tx.send(WorkerEvent::RawText(delta)).is_err() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn finalize_seq(
    _engine: &Engine,
    radix: &mut RadixCache,
    disk_store: Option<&KvDiskStore>,
    mut seq: ActiveSeq,
    finish_reason: &str,
) {
    let decode_ms = seq.decode_start.elapsed().as_secs_f64() * 1000.0;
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
    if cached_tokens.len() == seq.cache.offset() as usize {
        let _ = radix.insert(&cached_tokens, &seq.cache);
        if let (Some(ds), Some(sid)) = (disk_store, seq.session_id.as_deref()) {
            if let Err(e) = ds.save(sid, &cached_tokens, &seq.cache) {
                tracing::warn!(session_id = sid, error = %e, "failed to persist KV cache to disk");
            }
        }
    }

    let uncached = seq.prompt_ids.len().saturating_sub(seq.cache_hit_tokens).max(1);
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

    let _ = seq.tx.send(WorkerEvent::Done(GenerateResult {
        prompt_tokens: seq.prompt_ids.len(),
        completion_tokens: seq.generated_ids.len(),
        cache_hit_tokens: seq.cache_hit_tokens,
        generated_ids: seq.generated_ids,
        text: seq.prev_decoded,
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
}

fn sample_row(logits: &Array, temperature: f32, grammar: Option<&mut TwoStageGrammar>) -> Result<u32> {
    if let Some(g) = grammar {
        if let Some(mask) = g.compute_mask()? {
            let logits_f32 = logits.as_dtype(Dtype::Float32)?;
            logits_f32.eval()?;
            let mut host = logits_f32.as_slice::<f32>().to_vec();
            apply_mask_to_logits(&mut host, &mask);
            return Ok(sample_masked_logits(&host, temperature));
        }
    }
    let next_arr = if temperature <= 0.0 {
        ops::indexing::argmax(logits, None)?
    } else {
        let inv_temp = Array::from_f32(1.0 / temperature).as_dtype(logits.dtype())?;
        let scaled = logits.multiply(&inv_temp)?;
        mlx_rs::random::categorical(&scaled, None, None, None)?
    };
    next_arr.eval()?;
    Ok(next_arr.item_cast())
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

    let template_opts = TemplateOptions {
        reasoning_effort: req.reasoning_effort.or(kwargs_effort),
        enable_thinking,
        current_date: None,
        response_format: req.response_format,
    };

    let gen_params = GenerateParams {
        max_tokens: req
            .max_tokens
            .or(req.max_completion_tokens)
            .unwrap_or(512),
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

        while let Some(ev) = rx.recv().await {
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
                    if tx_sse.send(Ok(Event::default().data(payload.to_string()))).is_err() {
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
                    if tx_sse.send(Ok(Event::default().data(payload.to_string()))).is_err() {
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
                    if tx_sse.send(Ok(Event::default().data(payload.to_string()))).is_err() {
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
    TextDelta { text: String },
    ReasoningDelta { text: String },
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
    Error { message: String },
}

#[derive(Debug, Serialize)]
struct UdsUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
}

async fn handle_uds_client(stream: tokio::net::UnixStream, state: AppState) -> Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();
    let Some(line) = lines.next_line().await? else {
        return Ok(());
    };
    let req: UdsRequest = match serde_json::from_str(&line) {
        Ok(r) => r,
        Err(e) => {
            write_ndjson(&mut writer, &UdsEvent::Error { message: e.to_string() }).await?;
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
            current_date: None,
            response_format: req.response_format,
        },
        gen_params: GenerateParams {
            max_tokens: req.max_tokens.unwrap_or(512),
            temperature: req.temperature.unwrap_or(0.0),
            stop_token_ids: Vec::new(),
            prefill_step_size: 0,
        },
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

    while let Some(ev) = rx.recv().await {
        let uds_ev = match ev {
            WorkerEvent::Parsed(ParsedEvent::Text(text)) | WorkerEvent::RawText(text) => {
                UdsEvent::TextDelta { text }
            }
            WorkerEvent::Parsed(ParsedEvent::Reasoning(text)) => UdsEvent::ReasoningDelta { text },
            WorkerEvent::Parsed(ParsedEvent::ToolCall {
                id,
                name,
                arguments,
            }) => UdsEvent::ToolCall {
                id,
                name,
                arguments,
            },
            WorkerEvent::Done(done) => UdsEvent::Done {
                usage: UdsUsage {
                    prompt_tokens: done.prompt_tokens,
                    completion_tokens: done.completion_tokens,
                },
                prompt_eval_ms: done.prefill_ms,
                decode_ms: done.decode_ms,
                cache_hit_tokens: done.cache_hit_tokens,
                finish_reason: done.finish_reason,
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
