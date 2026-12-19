mod agent;
mod cli;
mod message;
mod ollama;
mod tools;

use clap::Parser;
use cli::{DIM, RESET};

/// capy: a small coding agent that drives a local model
#[derive(Parser, Debug)]
#[command(author, version)]
struct Args {
    #[arg(short, long, default_value = "http://localhost:11434/v1")]
    endpoint: String,

    #[arg(short, long, default_value = "qwen3.8-27b")]
    model: String,

    /// Model calls before capy gives up on the task
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: u32,

    /// Show dimmed model reasoning on stderr (pass --show-reasoning=false to hide)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    show_reasoning: bool,

    #[arg(long)]
    dry_run: bool,

    /// The task for capy, e.g. "what does this repo do?"
    task: String,
}

// Loaded at compile time; edit prompts/system.md and rebuild.
const SYSTEM_PROMPT: &str = include_str!("../prompts/system.md");

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut registry = tools::Registry::new();
    registry.register(tools::ReadFileTool::boxed());
    registry.register(tools::BashTool::boxed(tools::DEFAULT_TIMEOUT));
    registry.register(tools::GlobTool::boxed());
    registry.register(tools::GrepTool::boxed());
    registry.register(tools::WriteFileTool::boxed());
    registry.register(tools::EditFileTool::boxed());

    let args = Args::parse();

    let config = agent::Config {
        url: format!("{}/chat/completions", args.endpoint.trim_end_matches('/')),
        model: args.model,
        max_turns: args.max_turns,
        stream: true,
    };

    // Diagnostics go to stderr, so stdout holds only the answer.
    eprintln!("{DIM}→ {} @ {}{RESET}", config.model, config.url);
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let mut messages = vec![
        message::Message::System(SYSTEM_PROMPT.replace("{cwd}", &cwd)),
        message::Message::User(args.task),
    ];
    if args.dry_run {
        let payload = ollama::build_stream_request(&config.model, &messages, &registry.specs());
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    let client = reqwest::Client::new();
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let (run_res, render_res) = tokio::join!(
        agent::run(&client, &config, &registry, &mut messages, tx),
        cli::render_events(rx, args.show_reasoning),
    );
    run_res?;
    render_res?;
    Ok(())
}

#[cfg(test)]
mod testutil;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn show_reasoning_flag_defaults_true_and_accepts_false() {
        let default_args = Args::try_parse_from(["capy", "say hi"]).unwrap();
        assert!(default_args.show_reasoning);

        let hidden = Args::try_parse_from(["capy", "--show-reasoning=false", "say hi"]).unwrap();
        assert!(!hidden.show_reasoning);
    }
}
