use crate::chat::{ChatMessage, MuseStreamParser, ParsedEvent, TemplateOptions};
use crate::engine::{Engine, GenerateParams, GenerateResult};
use crate::grammar::{apply_mask_to_logits, sample_masked_logits, TwoStageGrammar};
use crate::kv_store::KvDiskStore;
use crate::radix::RadixCache;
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
    pub ff_tokens: bool,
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
    let use_ff_tokens = cfg.ff_tokens;
    let (job_tx, mut job_rx) = mpsc::channel::<InferenceJob>(128);

    // Dedicated Metal GPU worker thread running RadixCache + KvDiskStore.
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
            let load_s = engine.load_s;
            let mut radix = RadixCache::new(&engine.model.config, kv_budget_bytes);
            let disk_store = kv_disk_dir.and_then(|dir| {
                let hash = KvDiskStore::compute_model_hash(&model_dir).ok()?;
                KvDiskStore::new(dir, kv_disk_budget_bytes, hash, &engine.model.config).ok()
            });
            let _ = ready_tx.send(Ok(load_s));

            while let Some(job) = job_rx.blocking_recv() {
                if job.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                run_single_job(
                    &engine,
                    &mut radix,
                    disk_store.as_ref(),
                    default_prefill_step,
                    use_ff_tokens,
                    job,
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

fn run_single_job(
    engine: &Engine,
    radix: &mut RadixCache,
    disk_store: Option<&KvDiskStore>,
    default_prefill_step: usize,
    use_ff_tokens: bool,
    job: InferenceJob,
) {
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
                    return;
                }
            };
            let ids = match engine.encode_chat_prompt(&rendered) {
                Ok(ids) => ids,
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Error(format!("tokenize error: {e:#}")));
                    return;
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
                    return;
                }
            };
            (ids, false)
        }
    };

    if prompt_ids.is_empty() {
        let _ = tx.send(WorkerEvent::Error("prompt tokenized to 0 tokens".into()));
        return;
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

    if let Err(e) = run_single_job_inner(
        engine,
        radix,
        disk_store,
        &prompt_ids,
        &gen_params,
        session_id.as_deref(),
        use_muse_parser,
        prefilled_user,
        &mut grammar,
        use_ff_tokens,
        cancel,
        &tx,
    ) {
        let _ = tx.send(WorkerEvent::Error(format!("inference error: {e:#}")));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_job_inner(
    engine: &Engine,
    radix: &mut RadixCache,
    disk_store: Option<&KvDiskStore>,
    prompt_ids: &[u32],
    params: &GenerateParams,
    session_key: Option<&str>,
    use_muse_parser: bool,
    prefilled_user: bool,
    grammar: &mut Option<TwoStageGrammar>,
    use_ff_tokens: bool,
    cancel: Arc<AtomicBool>,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> Result<()> {
    let stop_ids: &[u32] = if params.stop_token_ids.is_empty() {
        &engine.model.config.eos_token_ids
    } else {
        &params.stop_token_ids
    };

    // Check in-memory RadixAttention prefix tree first; fall back to disk KV store on `--resume`.
    let (mut cache, cache_hit_tokens) = match radix.match_prefix(prompt_ids)? {
        Some((c, hit)) => (c, hit),
        None => {
            if let (Some(ds), Some(sid)) = (disk_store, session_key) {
                match ds.load(sid, prompt_ids)? {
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
    let step_size = params.prefill_step_size.max(1);
    let t_prefill = Instant::now();
    let mut last_logits: Option<Array> = None;
    let mut pos = 0;
    while pos < uncached.len() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let end = (pos + step_size).min(uncached.len());
        let chunk_i32: Vec<i32> = uncached[pos..end].iter().map(|&id| id as i32).collect();
        let x = Array::from_slice(&chunk_i32, &[1, chunk_i32.len() as i32]);
        let logits = engine.model.forward(&x, &mut cache)?;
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
        }
        pos = end;
    }

    let first_logits = last_logits.expect("uncached slice was non-empty");
    let _ = radix.insert(prompt_ids, &cache);
    let first_id = sample_row(&first_logits, params.temperature, grammar.as_mut())?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let max_tokens = params.max_tokens.max(1);
    let mut generated_ids = Vec::with_capacity(max_tokens);
    let mut prev_decoded = String::new();
    let need_raw_decode = (use_muse_parser && !prefilled_user) || grammar.is_some();
    let mut parser = if use_muse_parser {
        Some(MuseStreamParser::new(prefilled_user))
    } else {
        None
    };

    let emit = |gen_ids: &[u32],
                prev: &mut String,
                parser: &mut Option<MuseStreamParser>,
                grammar: Option<&mut TwoStageGrammar>,
                tok: u32|
     -> Result<bool> {
        let decoded = if need_raw_decode {
            engine.decode_raw(gen_ids)?
        } else {
            engine.decode_tokens(gen_ids)?
        };
        let delta = if decoded.len() >= prev.len() && decoded.is_char_boundary(prev.len()) {
            decoded[prev.len()..].to_string()
        } else {
            String::new()
        };
        *prev = decoded;
        if let Some(g) = grammar {
            let _ = g.on_token(tok, &delta);
        }
        if let Some(p) = parser.as_mut() {
            for ev in p.push(&delta) {
                if tx.send(WorkerEvent::Parsed(ev)).is_err() {
                    return Ok(false);
                }
            }
        } else if !use_muse_parser && !delta.is_empty() {
            if tx.send(WorkerEvent::RawText(delta)).is_err() {
                return Ok(false);
            }
        }
        Ok(true)
    };

    generated_ids.push(first_id);
    let mut keep = emit(
        &generated_ids,
        &mut prev_decoded,
        &mut parser,
        grammar.as_mut(),
        first_id,
    )?;
    let mut finish_reason = if stop_ids.contains(&first_id) {
        "stop"
    } else if !keep || cancel.load(Ordering::Relaxed) {
        "cancelled"
    } else {
        "length"
    };

    let t_decode = Instant::now();
    while finish_reason == "length" && generated_ids.len() < max_tokens {
        if cancel.load(Ordering::Relaxed) {
            finish_reason = "cancelled";
            break;
        }

        // Lever 2 (`--ff-tokens`): feed grammar-forced boilerplate tokens in ONE pass and
        // sample the next token from the last position (k+1 tokens in 1 GPU forward pass).
        if use_ff_tokens {
            let ff = grammar
                .as_mut()
                .filter(|g| g.is_active())
                .map(|g| g.consume_ff_tokens())
                .unwrap_or_default();
            if !ff.is_empty() {
                let remaining = max_tokens.saturating_sub(generated_ids.len());
                let take_ff: Vec<u32> = ff.into_iter().take(remaining).collect();
                if !take_ff.is_empty() {
                    let prev_tok = *generated_ids.last().unwrap() as i32;
                    let can_sample_bonus = generated_ids.len() + take_ff.len() < max_tokens;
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
                    let logits = engine.model.forward(&x, &mut cache)?;
                    let mut hit_stop = false;
                    for &tok in &take_ff {
                        generated_ids.push(tok);
                        keep = emit(&generated_ids, &mut prev_decoded, &mut parser, None, tok)?;
                        if !keep {
                            break;
                        }
                        if stop_ids.contains(&tok) {
                            hit_stop = true;
                            break;
                        }
                    }
                    if can_sample_bonus && keep && !hit_stop && !cancel.load(Ordering::Relaxed) {
                        let last_row = logits.index((0, (chunk_in.len() - 1) as i32, ..));
                        let bonus_id =
                            sample_row(&last_row, params.temperature, grammar.as_mut())?;
                        generated_ids.push(bonus_id);
                        keep = emit(
                            &generated_ids,
                            &mut prev_decoded,
                            &mut parser,
                            grammar.as_mut(),
                            bonus_id,
                        )?;
                        if stop_ids.contains(&bonus_id) {
                            hit_stop = true;
                        }
                    }
                    if hit_stop {
                        finish_reason = "stop";
                    } else if !keep || cancel.load(Ordering::Relaxed) {
                        finish_reason = "cancelled";
                    }
                    continue;
                }
            }
        }

        let cur_id = *generated_ids.last().unwrap() as i32;
        let x_step = Array::from_slice(&[cur_id], &[1, 1]);
        let logits = engine.model.forward(&x_step, &mut cache)?;
        let step_logits = logits.index((0, 0, ..));
        let next_id = sample_row(&step_logits, params.temperature, grammar.as_mut())?;
        generated_ids.push(next_id);
        keep = emit(
            &generated_ids,
            &mut prev_decoded,
            &mut parser,
            grammar.as_mut(),
            next_id,
        )?;
        if stop_ids.contains(&next_id) {
            finish_reason = "stop";
        } else if !keep || cancel.load(Ordering::Relaxed) {
            finish_reason = "cancelled";
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

    if let Some(p) = parser.as_mut() {
        for ev in p.flush() {
            let _ = tx.send(WorkerEvent::Parsed(ev));
        }
    }

    let cache_bytes = cache.nbytes();
    let mut cached_tokens = Vec::with_capacity(prompt_ids.len() + generated_ids.len());
    cached_tokens.extend_from_slice(prompt_ids);
    if generated_ids.len() > 1 {
        cached_tokens.extend_from_slice(&generated_ids[..generated_ids.len() - 1]);
    }
    if cached_tokens.len() == cache.offset() as usize {
        let _ = radix.insert(&cached_tokens, &cache);
        if let (Some(ds), Some(sid)) = (disk_store, session_key) {
            if let Err(e) = ds.save(sid, &cached_tokens, &cache) {
                tracing::warn!(session_id = sid, error = %e, "failed to persist KV cache to disk");
            }
        }
    }

    let uncached_len = uncached.len().max(1);
    let prefill_tok_s = if prefill_ms > 0.0 {
        (uncached_len as f64) / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if generated_ids.len() > 1 && decode_ms > 0.0 {
        ((generated_ids.len() - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let (grammar_masked_steps, grammar_avg_mask_us, ff_tokens_skipped) = match grammar {
        Some(g) if g.masked_steps > 0 => (
            g.masked_steps,
            g.total_mask_us as f64 / g.masked_steps as f64,
            g.ff_tokens_skipped,
        ),
        Some(g) => (0, 0.0, g.ff_tokens_skipped),
        None => (0, 0.0, 0),
    };

    let _ = tx.send(WorkerEvent::Done(GenerateResult {
        prompt_tokens: prompt_ids.len(),
        completion_tokens: generated_ids.len(),
        cache_hit_tokens,
        generated_ids,
        text: prev_decoded,
        prefill_ms,
        decode_ms,
        prefill_tok_s,
        decode_tok_s,
        cache_bytes,
        finish_reason: finish_reason.to_string(),
        grammar_masked_steps,
        grammar_avg_mask_us,
        ff_tokens_skipped,
    }));
    Ok(())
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
                "ff_tokens_skipped": done.ff_tokens_skipped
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
