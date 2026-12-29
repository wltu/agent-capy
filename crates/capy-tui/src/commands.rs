/// Metadata describing an interactive slash command shown in the `/` palette and `/help`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub usage: &'static str,
    pub description: &'static str,
    pub needs_args: bool,
}

pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/setup",
        aliases: &[],
        usage: "/setup",
        description: "Open settings wizard (providers, models, pricing, sandbox, perms, MCP)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/plan",
        aliases: &[],
        usage: "/plan <goal>",
        description: "Plan a project into .capy/features.json, verify.toml, and progress.md",
        needs_args: true,
    },
    SlashCommandSpec {
        name: "/features",
        aliases: &[],
        usage: "/features",
        description: "View .capy/features.json checklist and pick a feature to work on",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/feature",
        aliases: &[],
        usage: "/feature [id]",
        description: "Work on one feature (Generator + Evaluator + sprint contracts) in TUI",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/run",
        aliases: &[],
        usage: "/run [goal | resume]",
        description: "Start or resume a multi-feature autonomous run in the live dashboard",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/parallel",
        aliases: &[],
        usage: "/parallel [--attempts N] [--check \"cmd\"] <task>",
        description: "Run N isolated parallel attempts in git worktrees, judge, and merge winner",
        needs_args: true,
    },
    SlashCommandSpec {
        name: "/model",
        aliases: &[],
        usage: "/model [provider:model] [--global]",
        description: "Switch active provider/model live (persisted per folder)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/theme",
        aliases: &[],
        usage: "/theme [name]",
        description: "Switch color theme with live preview (including custom colors)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/sessions",
        aliases: &[],
        usage: "/sessions [chain <id>]",
        description: "Browse, search, rename, and resume saved sessions for this project",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/rename",
        aliases: &["/name"],
        usage: "/rename <name>",
        description: "Name or rename the current session for easier lookup",
        needs_args: true,
    },
    SlashCommandSpec {
        name: "/resume",
        aliases: &[],
        usage: "/resume <name-or-id>",
        description: "Resume a saved session by name or ID prefix",
        needs_args: true,
    },
    SlashCommandSpec {
        name: "/continue",
        aliases: &[],
        usage: "/continue",
        description: "Resume the most recent saved session for this project",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/undo",
        aliases: &[],
        usage: "/undo [n] [--steps] [--force]",
        description: "Roll back the last n prompt(s) (or --steps) and restore workspace files",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/redo",
        aliases: &[],
        usage: "/redo",
        description: "Re-apply the most recently undone prompt/step and restore its files",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/fork",
        aliases: &[],
        usage: "/fork [session] --at <step> [--no-restore-files] [--model <m>]",
        description: "Branch a session at <step> (restoring files by default) and switch into it",
        needs_args: true,
    },
    SlashCommandSpec {
        name: "/replay",
        aliases: &[],
        usage: "/replay [session] [--strict]",
        description: "Replay a saved session offline with zero API/tool side effects",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/checkpoints",
        aliases: &[],
        usage: "/checkpoints [list [session] | gc [--older-than 30d]]",
        description: "Inspect turn checkpoints or prune expired refs/CoW snapshots",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/new",
        aliases: &["/clear"],
        usage: "/new",
        description: "Start a fresh session and clear conversation history (alias: /clear)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/compact",
        aliases: &[],
        usage: "/compact",
        description: "Compact conversation context on demand (Stage 1/2)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/usage",
        aliases: &[],
        usage: "/usage",
        description: "Show session token usage, cost, and context fullness",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/config",
        aliases: &[],
        usage: "/config",
        description: "Show effective merged config and active config layers",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/doctor",
        aliases: &[],
        usage: "/doctor",
        description: "Check Ollama, API keys, OS sandbox, MCP servers, and catalog health",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/mcp",
        aliases: &[],
        usage: "/mcp",
        description: "List connected MCP servers, tool counts, and log paths",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/wasm",
        aliases: &[],
        usage: "/wasm",
        description: "List discovered WASM tools, capabilities, and approval status",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/sandbox",
        aliases: &[],
        usage: "/sandbox",
        description: "Show active OS sandbox backend, network policy, and extra paths",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/codeintel",
        aliases: &[],
        usage: "/codeintel [map]",
        description: "Show tree-sitter index & LSP server status, or print the ranked repo map",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/permissions",
        aliases: &[],
        usage: "/permissions",
        description: "Show active allow/deny rules and current session approvals",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/ide",
        aliases: &[],
        usage: "/ide [target | install <vscode|cursor|zed> | live <on|off>]",
        description: "IDE selection bridge status, target claim, and Cmd+Shift+L setup",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/clear-context",
        aliases: &[],
        usage: "/clear-context",
        description: "Clear pinned IDE code-selection context chips above the input box",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/copy",
        aliases: &[],
        usage: "/copy [code | all | <n>]",
        description: "Copy latest assistant reply (or code block / chat) to clipboard (Alt+Y)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/reasoning",
        aliases: &[],
        usage: "/reasoning",
        description: "Toggle model reasoning visibility (Alt+R)",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/help",
        aliases: &[],
        usage: "/help [cmd]",
        description: "Show available slash commands and keyboard shortcuts",
        needs_args: false,
    },
    SlashCommandSpec {
        name: "/exit",
        aliases: &["/quit"],
        usage: "/exit",
        description: "Exit capy cleanly (alias: /quit)",
        needs_args: false,
    },
];

/// Returns filtered slash commands when `input` starts with `/` as its very first
/// character (and has no whitespace yet). Returns `None` if `/` is not the first
/// character or once arguments start after whitespace.
pub fn filter_slash_commands(input: &str) -> Option<Vec<&'static SlashCommandSpec>> {
    if !input.starts_with('/') {
        return None;
    }
    if input.chars().any(char::is_whitespace) {
        return None;
    }

    let query = input[1..].to_ascii_lowercase();
    if query.is_empty() {
        return Some(SLASH_COMMANDS.iter().collect());
    }

    let mut prefix_matches = Vec::new();
    let mut name_substring_matches = Vec::new();
    let mut desc_matches = Vec::new();

    for cmd in SLASH_COMMANDS {
        let bare = cmd.name.trim_start_matches('/');
        let alias_prefix = cmd
            .aliases
            .iter()
            .any(|a| a.trim_start_matches('/').starts_with(&query));
        let alias_contains = cmd
            .aliases
            .iter()
            .any(|a| a.trim_start_matches('/').contains(&query));

        if bare.starts_with(&query) || alias_prefix {
            prefix_matches.push(cmd);
        } else if bare.contains(&query) || alias_contains {
            name_substring_matches.push(cmd);
        } else if cmd.description.to_ascii_lowercase().contains(&query) {
            desc_matches.push(cmd);
        }
    }

    prefix_matches.extend(name_substring_matches);
    prefix_matches.extend(desc_matches);
    Some(prefix_matches)
}

pub fn format_help_text(filter: Option<&str>) -> String {
    if let Some(q) = filter.map(str::trim).filter(|s| !s.is_empty()) {
        let bare = q.trim_start_matches('/').to_ascii_lowercase();
        let matched: Vec<&SlashCommandSpec> = SLASH_COMMANDS
            .iter()
            .filter(|c| {
                c.name.trim_start_matches('/') == bare
                    || c.aliases.iter().any(|a| a.trim_start_matches('/') == bare)
                    || c.name.contains(&bare)
            })
            .collect();
        if !matched.is_empty() {
            let mut out = Vec::new();
            for cmd in matched {
                out.push(format!("{} — {}", cmd.usage, cmd.description));
            }
            return out.join("\n");
        }
    }

    let mut lines = vec!["Slash commands (type / at the start of input to search):".to_string()];
    for cmd in SLASH_COMMANDS {
        lines.push(format!("  {:<28} {}", cmd.usage, cmd.description));
    }
    lines.push(String::new());
    lines.push(
        "Shortcuts: Alt+Y copy · Alt+R reasoning · F2/Alt+T tools · Ctrl+X remove chip · Cmd+Del word delete · PgUp/PgDn scroll · Ctrl-C cancel · Ctrl-D / 2x Ctrl-C exit"
            .to_string(),
    );
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triggers_only_when_slash_is_first_character() {
        assert!(filter_slash_commands("").is_none());
        assert!(filter_slash_commands("hello /setup").is_none());
        assert!(filter_slash_commands(" /setup").is_none());
        assert!(filter_slash_commands("src/main.rs").is_none());
        assert!(filter_slash_commands("/setup arg").is_none());

        let all = filter_slash_commands("/").unwrap();
        assert_eq!(all.len(), SLASH_COMMANDS.len());
    }

    #[test]
    fn filters_by_name_alias_and_description_ranking_prefix_first() {
        let s_matches = filter_slash_commands("/se").unwrap();
        assert_eq!(s_matches[0].name, "/setup");

        let q_matches = filter_slash_commands("/qu").unwrap();
        assert_eq!(q_matches.len(), 1);
        assert_eq!(q_matches[0].name, "/exit");

        let mcp_matches = filter_slash_commands("/mcp").unwrap();
        assert_eq!(mcp_matches[0].name, "/mcp");

        let none = filter_slash_commands("/zzzzz").unwrap();
        assert!(none.is_empty());
    }
}
