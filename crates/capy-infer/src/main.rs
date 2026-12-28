use anyhow::{Context, Result};
use capy_infer::engine::{Engine, GenerateParams};
use capy_infer::server::{ServeConfig, run_server};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "capy-infer",
    about = "Local MLX inference daemon for Apple Silicon"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print MLX / Metal memory & version info
    Info,
    /// Generate tokens from a prompt (NG3.1 standalone CLI)
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
    },
    /// Verify token-for-token greedy parity against Python mlx-lm oracle JSON (NG3.1)
    Parity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "bench/parity_ref.json")]
        reference: PathBuf,
    },
    /// Run the long-lived daemon (OpenAI HTTP on TCP + native NDJSON on Unix domain socket)
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "muse-glimmer-1.5-4bit")]
        model_name: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        http: Option<String>,
        #[arg(long, default_value = "/tmp/capy-infer.sock")]
        socket: Option<PathBuf>,
        #[arg(long, default_value_t = 14.0)]
        kv_budget_gb: f64,
        #[arg(long)]
        kv_disk_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 8.0)]
        kv_disk_budget_gb: f64,
        #[arg(long, default_value_t = 42.0)]
        mem_cap_gb: f64,
        #[arg(long, default_value_t = 2048)]
        prefill_step_size: usize,
        #[arg(long, default_value_t = 8)]
        max_batch_size: usize,
        #[arg(long, default_value_t = false)]
        eager_load: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        async_eval: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        ff_tokens: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        batched_sdpa: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        compile_fusion: bool,
        #[arg(long, default_value_t = 0)]
        spec_ngram: usize,
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        draft_block_size: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        draft_adaptive: bool,
        #[arg(long, default_value_t = 0)]
        interleave_prefill_chunk: usize,
    },
}

#[derive(Debug, Deserialize)]
struct ParityRef {
    cases: Vec<ParityCase>,
}

#[derive(Debug, Deserialize)]
struct ParityCase {
    prompt: String,
    prompt_ids: Vec<u32>,
    gen_ids: Vec<u32>,
    text: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "capy_infer=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Info => {
            let active = mlx_rs::memory::active_memory()? as f64 / (1u64 << 30) as f64;
            let limit = mlx_rs::memory::memory_limit()? as f64 / (1u64 << 30) as f64;
            println!(
                "capy-infer v{} | mlx active={:.3} GiB limit={:.2} GiB",
                env!("CARGO_PKG_VERSION"),
                active,
                limit
            );
        }
        Commands::Generate {
            model,
            prompt,
            max_tokens,
            temp,
        } => {
            let engine = Engine::load(&model)?;
            eprintln!("loaded model in {:.2}s", engine.load_s);
            let prompt_ids = engine.encode_prompt(&prompt)?;
            let params = GenerateParams {
                max_tokens,
                temperature: temp,
                stop_token_ids: Vec::new(),
                ..Default::default()
            };
            let res = engine.generate_ids(&prompt_ids, &params, |_tok, delta| {
                print!("{delta}");
                let _ = std::io::stdout().flush();
                true
            })?;
            println!();
            let active_gib = mlx_rs::memory::active_memory()? as f64 / (1u64 << 30) as f64;
            let peak_gib = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
            eprintln!(
                "stats: prompt={} tok ({:.1}ms, {:.1} tok/s) | completion={} tok ({:.1}ms, {:.2} tok/s) | kv={:.2} MiB | mlx active={:.2} GiB peak={:.2} GiB",
                res.prompt_tokens,
                res.prefill_ms,
                res.prefill_tok_s,
                res.completion_tokens,
                res.decode_ms,
                res.decode_tok_s,
                res.cache_bytes as f64 / (1024.0 * 1024.0),
                active_gib,
                peak_gib
            );
        }
        Commands::Parity { model, reference } => {
            let ref_data: ParityRef = serde_json::from_str(
                &std::fs::read_to_string(&reference)
                    .with_context(|| format!("reading {}", reference.display()))?,
            )?;
            let engine = Engine::load(&model)?;
            println!(
                "loaded {} in {:.2}s (mlx active={:.2} GiB)",
                model.display(),
                engine.load_s,
                mlx_rs::memory::active_memory()? as f64 / (1u64 << 30) as f64
            );

            let mut all_ok = true;
            for (i, case) in ref_data.cases.iter().enumerate() {
                let tok_ids = engine.encode_prompt(&case.prompt)?;
                let tok_match = tok_ids == case.prompt_ids;
                let params = GenerateParams {
                    max_tokens: case.gen_ids.len(),
                    temperature: 0.0,
                    stop_token_ids: Vec::new(),
                    ..Default::default()
                };
                // Run parity on exact reference prompt_ids so model math is tested independently too.
                let res = engine.generate_ids(&case.prompt_ids, &params, |_, _| true)?;
                let gen_match = res.generated_ids == case.gen_ids;
                let first_diff = res
                    .generated_ids
                    .iter()
                    .zip(case.gen_ids.iter())
                    .position(|(a, b)| a != b);

                println!(
                    "case {}: tokenizer_match={} gen_match={} first_diff={:?} prefill={:.1}ms decode={:.2} tok/s",
                    i + 1,
                    tok_match,
                    gen_match,
                    first_diff,
                    res.prefill_ms,
                    res.decode_tok_s
                );
                if !tok_match {
                    println!("  prompt_ids ref : {:?}", case.prompt_ids);
                    println!("  prompt_ids rust: {:?}", tok_ids);
                    all_ok = false;
                }
                if !gen_match {
                    println!("  gen_ids ref : {:?}", case.gen_ids);
                    println!("  gen_ids rust: {:?}", res.generated_ids);
                    println!("  text ref : {:?}", case.text);
                    println!("  text rust: {:?}", res.text);
                    all_ok = false;
                }
            }
            let peak_gib = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
            println!("peak mlx memory: {:.2} GiB", peak_gib);
            anyhow::ensure!(all_ok, "greedy parity check failed on one or more cases");
            println!(
                "ALL {} GREEDY PARITY CASES MATCHED TOKEN-FOR-TOKEN!",
                ref_data.cases.len()
            );
        }
        Commands::Serve {
            model,
            model_name,
            http,
            socket,
            kv_budget_gb,
            kv_disk_dir,
            kv_disk_budget_gb,
            mem_cap_gb,
            prefill_step_size,
            max_batch_size,
            eager_load,
            async_eval,
            ff_tokens,
            batched_sdpa,
            compile_fusion,
            spec_ngram,
            draft_model,
            draft_block_size,
            draft_adaptive,
            interleave_prefill_chunk,
        } => {
            let http_addr = http.filter(|s| !s.trim().is_empty());
            let socket_path = socket.filter(|p| !p.as_os_str().is_empty());
            run_server(ServeConfig {
                model_dir: model,
                model_name,
                http_addr,
                socket_path,
                kv_budget_gb,
                kv_disk_dir,
                kv_disk_budget_gb,
                mem_cap_gb,
                prefill_step_size,
                max_batch_size,
                eager_load,
                async_eval,
                ff_tokens,
                batched_sdpa,
                compile_fusion,
                spec_ngram,
                draft_model_dir: draft_model,
                draft_block_size,
                draft_adaptive,
                interleave_prefill_chunk,
            })
            .await?;
        }
    }
    Ok(())
}
