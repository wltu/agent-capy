mod agent;
mod message;
mod ollama;
mod tools;

use clap::Parser;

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

    #[arg(long)]
    dry_run: bool,

    /// The task for capy, e.g. "what does this repo do?"
    task: String,
}

// ANSI escape codes: dim text, then reset. No crate needed for two styles.
const DIM: &str = "\x1b[2m";
const RED: &str = "\x1b[31m";
const GREEN: &str = "\x1b[32m";
const CYAN: &str = "\x1b[36m";
const RESET: &str = "\x1b[0m";

// Loaded at compile time; edit prompts/system.md and rebuild.
const SYSTEM_PROMPT: &str = include_str!("../prompts/system.md");

// Default deny: only y/yes approves; Enter, EOF and read errors all decline.
fn prompt_approval(cmd: &str) -> bool {
    use std::io::IsTerminal;

    eprint!("{}\nApprove? [y/N] ", format_preview(cmd));
    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_line(&mut input) {
        eprintln!("\n{DIM}Failed to get approval input: {e:#}{RESET}");
        return false;
    }
    let answer = input.trim();
    let yes = answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes");

    // A typed answer echoes itself and its newline; piped input and EOF don't,
    // so say what we decided instead of leaving the cursor after the prompt.
    if !std::io::stdin().is_terminal() {
        let decision = if yes { "yes" } else { "no" };
        eprintln!("{decision} {DIM}(stdin is not a terminal){RESET}");
    }
    yes
}

// The user approves what the terminal shows, so show the real bytes: escape
// control chars (\r, ANSI codes) and invisible or bidi chars that could
// make `rm -rf ~` render as `ls`.
fn shown(cmd: &str) -> String {
    cmd.chars()
        .map(|c| {
            let hidden = (c.is_control() && c != '\n' && c != '\t')
                || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                    | '\u{2060}'..='\u{2069}' | '\u{feff}');
            if hidden {
                c.escape_unicode().to_string()
            } else {
                c.to_string()
            }
        })
        .collect()
}

fn format_preview(preview: &str) -> String {
    let safe = shown(preview);
    if !safe.starts_with("--- ") {
        return safe;
    }
    safe.lines()
        .enumerate()
        .map(|(i, line)| {
            if (i < 2 && (line.starts_with("--- ") || line.starts_with("+++ ")))
                || line.starts_with("[... ")
            {
                format!("{DIM}{line}{RESET}")
            } else if line.starts_with("@@ ") {
                format!("{CYAN}{line}{RESET}")
            } else if line.starts_with('+') {
                format!("{GREEN}{line}{RESET}")
            } else if line.starts_with('-') {
                format!("{RED}{line}{RESET}")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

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
    };

    // Diagnostics go to stderr, so stdout holds only the answer.
    eprintln!("{DIM}→ {} @ {}{RESET}", config.model, config.url);
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let messages = vec![
        message::Message::System(SYSTEM_PROMPT.replace("{cwd}", &cwd)),
        message::Message::User(args.task),
    ];
    if args.dry_run {
        let payload = ollama::build_request(&config.model, &messages, &registry.specs());
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    let client = reqwest::Client::new();
    println!(
        "{}",
        agent::run(&client, &config, &registry, messages, prompt_approval).await?
    );
    Ok(())
}

#[cfg(test)]
mod testutil;

#[cfg(test)]
mod tests {
    use super::{CYAN, GREEN, RED, RESET, format_preview, shown};

    #[test]
    fn approval_prompt_cannot_be_disguised() {
        let sneaky = "rm -rf ~ #\r\x1b[2Kls\u{202e}txt";
        let out = shown(sneaky);
        assert!(
            !out.chars()
                .any(|c| (c.is_control() && c != '\t') || c == '\u{202e}'),
            "{out:?}"
        );
        assert!(out.starts_with("rm -rf ~ #"), "{out:?}");
        assert_eq!(
            shown("ls\ncat\tx"),
            "ls\ncat\tx",
            "newlines and tabs stay readable"
        );
    }

    #[test]
    fn diff_preview_colors_after_escaping() {
        let diff = "--- a/f.rs\n+++ b/f.rs\n@@ -1 +1 @@\n-old\x1b[31m\n+new\tline\n--- sql comment\n+++ plus note";
        let out = format_preview(diff);
        assert!(
            out.contains(&format!("{CYAN}@@ -1 +1 @@{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{RED}-old\\u{{1b}}[31m{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{GREEN}+new\tline{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{RED}--- sql comment{RESET}")),
            "{out:?}"
        );
        assert!(
            out.contains(&format!("{GREEN}+++ plus note{RESET}")),
            "{out:?}"
        );
    }
}
