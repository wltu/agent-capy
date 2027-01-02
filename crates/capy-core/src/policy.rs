use crate::config::PermissionsConfig;
use serde_json::Value;
use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Ask,
    Deny(String),
}

#[derive(Debug, Default)]
pub struct Policy {
    rules: PermissionsConfig,
    session_run: HashSet<Vec<String>>,
    session_bash: HashSet<String>,
    overrides: HashMap<String, Decision>,
    headless: bool,
    allow_writes: bool,
    sandboxed_worktree: bool,
    allow_mcp: bool,
}

impl Policy {
    pub fn from_config(rules: &PermissionsConfig) -> Self {
        Self {
            rules: rules.clone(),
            ..Self::default()
        }
    }

    pub fn with_override(mut self, tool: impl Into<String>, decision: Decision) -> Self {
        self.overrides.insert(tool.into(), decision);
        self
    }

    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    pub fn with_allow_writes(mut self, allow: bool) -> Self {
        self.allow_writes = allow;
        self
    }

    /// Auto-allows `write_file`, `edit_file`, `run`, and `bash` inside an OS-sandboxed
    /// throwaway worktree while keeping all explicit `deny_tools`, `deny_run`, and `deny_bash`
    /// rules strictly enforced.
    pub fn with_sandboxed_worktree(mut self, enabled: bool) -> Self {
        self.sandboxed_worktree = enabled;
        self
    }

    /// Auto-allows configured `mcp__*` tools in headless mode (used by `--dangerously-allow-all`),
    /// while keeping explicit `deny_tools` and `overrides` strictly enforced.
    pub fn with_allow_mcp(mut self, allow: bool) -> Self {
        self.allow_mcp = allow;
        self
    }

    /// Whether pressing `a` ("always") on this tool call will be remembered for the session.
    pub fn can_allow_for_session(&self, tool: &str, input: &Value) -> bool {
        match tool {
            "run" => extract_run_argv(input).is_some(),
            "bash" => extract_bash_command(input).is_some_and(|cmd| !has_shell_metacharacters(cmd)),
            _ => false,
        }
    }

    /// Records a session-scoped approval (`a` / always).
    /// Only exact `run` argv tuples and shell-metacharacter-free `bash` commands are stored.
    pub fn allow_for_session(&mut self, tool: &str, input: &Value) {
        match tool {
            "run" => {
                if let Some(argv) = extract_run_argv(input) {
                    self.session_run.insert(argv);
                }
            }
            "bash" => {
                if let Some(cmd) = extract_bash_command(input)
                    && !has_shell_metacharacters(cmd)
                {
                    self.session_bash.insert(cmd.to_string());
                }
            }
            _ => {}
        }
    }

    pub fn rules(&self) -> &PermissionsConfig {
        &self.rules
    }

    pub fn set_rules(&mut self, rules: PermissionsConfig) {
        self.rules = rules;
    }

    pub fn allow_writes(&self) -> bool {
        self.allow_writes
    }

    pub fn clear_session_approvals(&mut self) {
        self.session_run.clear();
        self.session_bash.clear();
    }

    pub fn session_approvals(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .session_run
            .iter()
            .map(|argv| format!("run: {}", argv.join(" ")))
            .collect();
        for cmd in &self.session_bash {
            out.push(format!("bash: {cmd}"));
        }
        out.sort();
        out
    }

    /// Evaluates policy for a registered `Tool` instance.
    ///
    /// Matches `decide()`, except approved host-verified read-only `wasm__*` tools
    /// (zero write paths, zero network, and `is_read_only() == true`) auto-allow
    /// unless overridden or listed in `deny_tools`.
    pub fn decide_tool(&self, tool: &dyn crate::tool::Tool, input: &Value) -> Decision {
        let name = tool.name();
        if let Some(decision) = self.overrides.get(name) {
            return decision.clone();
        }
        if self.rules.deny_tools.iter().any(|t| t == name) {
            return Decision::Deny(format!("tool `{name}` is denied by configuration"));
        }
        if name.starts_with("wasm__") && tool.is_read_only() {
            return Decision::Allow;
        }
        self.decide(name, input)
    }

    /// Returns `true` when `tool` can never be allowed under the current policy
    /// (e.g., listed in `deny_tools`, overridden to `Deny`, or requiring interactive
    /// approval in headless mode with no matching allow rule).
    ///
    /// Used by the agent loop to omit permanently unavailable tools from the schema
    /// sent to the model so it does not waste turns calling tools that always fail.
    /// The tool stays registered in `Registry` so any hallucinated call still hits
    /// `decide_tool()` and returns a structured policy denial.
    pub fn is_tool_statically_denied(&self, tool: &dyn crate::tool::Tool) -> bool {
        let name = tool.name();
        if let Some(decision) = self.overrides.get(name) {
            return matches!(decision, Decision::Deny(_));
        }
        if self.rules.deny_tools.iter().any(|t| t == name) {
            return true;
        }
        if name.starts_with("wasm__") && tool.is_read_only() {
            return false;
        }
        if !self.headless {
            return false;
        }
        match name {
            "read_file" | "glob" | "grep" | "outline" | "find_definition" | "find_references"
            | "todo_write" => false,
            "write_file" | "edit_file" => !(self.allow_writes || self.sandboxed_worktree),
            "run" => {
                !self.sandboxed_worktree
                    && self.session_run.is_empty()
                    && self.rules.allow_run.is_empty()
            }
            "bash" | "bash_job" => {
                !self.sandboxed_worktree
                    && self.session_bash.is_empty()
                    && self.rules.allow_bash.is_empty()
            }
            tool_name if tool_name.starts_with("mcp__") => !self.allow_mcp,
            _ => true,
        }
    }

    pub fn decide(&self, tool: &str, input: &Value) -> Decision {
        if let Some(decision) = self.overrides.get(tool) {
            return decision.clone();
        }

        // Deny always wins over allow rules, session approvals, and defaults.
        if self.rules.deny_tools.iter().any(|t| t == tool) {
            return Decision::Deny(format!("tool `{tool}` is denied by configuration"));
        }

        let decision = match tool {
            "run" => {
                if let Some(argv) = extract_run_argv(input) {
                    if let Some(rule) = self
                        .rules
                        .deny_run
                        .iter()
                        .find(|pat| match_argv_pattern(pat, &argv, true))
                    {
                        return Decision::Deny(format!(
                            "command matches deny_run rule {}",
                            rule.join(" ")
                        ));
                    }
                    if self.session_run.contains(&argv)
                        || self
                            .rules
                            .allow_run
                            .iter()
                            .any(|pat| match_argv_pattern(pat, &argv, false))
                        || self.sandboxed_worktree
                    {
                        return Decision::Allow;
                    }
                }
                Decision::Ask
            }
            "bash" => {
                if let Some(cmd) = extract_bash_command(input) {
                    if let Some(rule) = self
                        .rules
                        .deny_bash
                        .iter()
                        .find(|pat| !pat.is_empty() && cmd.contains(pat.as_str()))
                    {
                        return Decision::Deny(format!("command matches deny_bash rule `{rule}`"));
                    }
                    if self.sandboxed_worktree {
                        Decision::Allow
                    } else if has_shell_metacharacters(cmd) {
                        Decision::Ask
                    } else if self.session_bash.contains(cmd)
                        || self.rules.allow_bash.iter().any(|pat| pat == cmd)
                    {
                        Decision::Allow
                    } else {
                        Decision::Ask
                    }
                } else {
                    Decision::Ask
                }
            }
            "read_file" | "glob" | "grep" | "outline" | "find_definition" | "find_references"
            | "todo_write" => Decision::Allow,
            "bash_job" => match input.get("action").and_then(Value::as_str) {
                Some("status" | "output" | "wait" | "list") => Decision::Allow,
                _ if self.sandboxed_worktree => Decision::Allow,
                _ => Decision::Ask,
            },
            "write_file" | "edit_file" if self.allow_writes || self.sandboxed_worktree => {
                Decision::Allow
            }
            tool_name if self.allow_mcp && tool_name.starts_with("mcp__") => Decision::Allow,
            // Fail closed: mutating and unknown/future tools always ask.
            _ => Decision::Ask,
        };

        if self.headless && matches!(decision, Decision::Ask) {
            Decision::Deny(format!(
                "headless mode: `{tool}` requires interactive approval \
                 (allow it in config or pass --allow-writes for file edits)"
            ))
        } else {
            decision
        }
    }
}

fn extract_run_argv(input: &Value) -> Option<Vec<String>> {
    let program = input.get("program")?.as_str()?;
    let mut argv = vec![program.to_string()];
    if let Some(args) = input.get("args") {
        let arr = args.as_array()?;
        for item in arr {
            argv.push(item.as_str()?.to_string());
        }
    }
    Some(argv)
}

fn extract_bash_command(input: &Value) -> Option<&str> {
    input.get("command")?.as_str()
}

/// Prefix argv match (ignoring an optional trailing `"*"` wildcard) for allowlists like
/// `[sandbox].allow_network_for`, where `["cargo", "fetch"]` matches `cargo fetch --locked`.
pub fn match_argv_prefix(pattern: &[String], argv: &[String]) -> bool {
    let prefix = match pattern.split_last() {
        Some((last, prefix)) if last == "*" => prefix,
        _ => pattern,
    };
    if prefix.is_empty() || argv.len() < prefix.len() {
        return false;
    }
    program_matches(&prefix[0], &argv[0], false) && argv[1..prefix.len()] == prefix[1..]
}

/// Exact argv match, with an optional trailing `"*"` wildcard matching zero or more args.
/// When `match_program_basename` is true (used for deny rules), a bare program name in
/// `pattern[0]` also matches invocations by full or relative path (e.g. `/usr/bin/git`).
fn match_argv_pattern(pattern: &[String], argv: &[String], match_program_basename: bool) -> bool {
    let (prefix, wildcard) = match pattern.split_last() {
        Some((last, prefix)) if last == "*" => (prefix, true),
        _ => (pattern, false),
    };
    if wildcard {
        if argv.len() < prefix.len() {
            return false;
        }
    } else if argv.len() != prefix.len() {
        return false;
    }
    if prefix.is_empty() {
        return true;
    }
    program_matches(&prefix[0], &argv[0], match_program_basename)
        && argv[1..prefix.len()] == prefix[1..]
}

fn program_matches(pattern_prog: &str, argv_prog: &str, match_basename: bool) -> bool {
    if pattern_prog == argv_prog {
        return true;
    }
    if match_basename
        && !pattern_prog.contains('/')
        && !pattern_prog.contains('\\')
        && Path::new(argv_prog)
            .file_name()
            .is_some_and(|name| name == pattern_prog)
    {
        return true;
    }
    false
}

fn has_shell_metacharacters(cmd: &str) -> bool {
    cmd.chars().any(|c| {
        matches!(
            c,
            '&' | ';' | '|' | '$' | '`' | '>' | '<' | '(' | ')' | '\n' | '\r'
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_decisions_for_builtin_tools() {
        let policy = Policy::default();
        for tool in ["read_file", "glob", "grep"] {
            assert_eq!(policy.decide(tool, &json!({})), Decision::Allow, "{tool}");
        }
        for tool in ["write_file", "edit_file", "run", "bash"] {
            assert_eq!(policy.decide(tool, &json!({})), Decision::Ask, "{tool}");
        }
    }

    #[test]
    fn unknown_and_future_tools_default_to_ask() {
        let policy = Policy::default();
        for tool in ["mcp__github__create_issue", "echo", "ReadFile", ""] {
            assert_eq!(policy.decide(tool, &json!({})), Decision::Ask, "{tool}");
        }
    }

    #[test]
    fn deny_beats_allow_and_session_approval() {
        let rules = PermissionsConfig {
            allow_run: vec![vec!["cargo".into(), "test".into()]],
            deny_run: vec![vec!["cargo".into(), "test".into()]],
            allow_bash: vec!["rm -rf build".into()],
            deny_bash: vec!["rm -rf".into()],
            deny_tools: vec!["read_file".into()],
            ..PermissionsConfig::default()
        };
        let mut policy = Policy::from_config(&rules);
        policy.allow_for_session("run", &json!({ "program": "cargo", "args": ["test"] }));
        policy.allow_for_session("bash", &json!({ "command": "rm -rf build" }));

        assert!(matches!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["test"] })),
            Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide("bash", &json!({ "command": "rm -rf build" })),
            Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide("read_file", &json!({ "path": "Cargo.toml" })),
            Decision::Deny(_)
        ));
    }

    #[test]
    fn allow_run_matches_exact_argv_and_trailing_wildcard() {
        let rules = PermissionsConfig {
            allow_run: vec![
                vec!["cargo".into(), "test".into()],
                vec!["git".into(), "log".into(), "*".into()],
            ],
            deny_run: vec![vec!["git".into(), "push".into(), "*".into()]],
            ..PermissionsConfig::default()
        };
        let policy = Policy::from_config(&rules);

        assert_eq!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["test"] })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["publish"] })),
            Decision::Ask
        );
        assert_eq!(
            policy.decide(
                "run",
                &json!({ "program": "cargo", "args": ["test", "--release"] })
            ),
            Decision::Ask
        );
        assert_eq!(
            policy.decide("run", &json!({ "program": "git", "args": ["log"] })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide(
                "run",
                &json!({ "program": "git", "args": ["log", "-n", "5"] })
            ),
            Decision::Allow
        );
        assert!(matches!(
            policy.decide(
                "run",
                &json!({ "program": "git", "args": ["push", "--force"] })
            ),
            Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide(
                "run",
                &json!({ "program": "/usr/bin/git", "args": ["push", "--force"] })
            ),
            Decision::Deny(_)
        ));
        assert_eq!(
            policy.decide(
                "run",
                &json!({ "program": "/usr/bin/git", "args": ["log"] })
            ),
            Decision::Ask
        );
    }

    #[test]
    fn bash_metacharacters_are_never_auto_allowed() {
        let dangerous = [
            "cargo test && rm -rf build",
            "cargo test & rm -rf build",
            "cargo test || true",
            "cargo test; ls",
            "cargo test | cat",
            "echo $(id)",
            "echo $HOME",
            "echo ${USER}",
            "echo `id`",
            "echo hi > out.txt",
            "cat < in.txt",
            "(ls)",
            "cargo test\nrm -rf build",
            "cargo test\rls",
        ];
        let rules = PermissionsConfig {
            allow_bash: std::iter::once("cargo test".to_string())
                .chain(dangerous.iter().map(|s| s.to_string()))
                .collect(),
            ..PermissionsConfig::default()
        };
        let mut policy = Policy::from_config(&rules);

        assert_eq!(
            policy.decide("bash", &json!({ "command": "cargo test" })),
            Decision::Allow
        );
        for cmd in dangerous {
            policy.allow_for_session("bash", &json!({ "command": cmd }));
            assert_eq!(
                policy.decide("bash", &json!({ "command": cmd })),
                Decision::Ask,
                "{cmd:?}"
            );
        }
    }

    #[test]
    fn session_approval_scopes_to_exact_command() {
        let mut policy = Policy::default();
        assert!(
            policy.can_allow_for_session("run", &json!({ "program": "cargo", "args": ["test"] }))
        );
        assert!(policy.can_allow_for_session("bash", &json!({ "command": "echo hi" })));
        assert!(!policy.can_allow_for_session("bash", &json!({ "command": "echo hi | cat" })));
        assert!(
            !policy
                .can_allow_for_session("write_file", &json!({ "path": "a.txt", "content": "x" }))
        );
        assert!(!policy.can_allow_for_session("edit_file", &json!({ "path": "a.txt" })));

        policy.allow_for_session("run", &json!({ "program": "cargo", "args": ["test"] }));
        assert_eq!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["test"] })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide(
                "run",
                &json!({ "program": "cargo", "args": ["test", "--all"] })
            ),
            Decision::Ask
        );

        policy.allow_for_session("bash", &json!({ "command": "echo hi" }));
        assert_eq!(
            policy.decide("bash", &json!({ "command": "echo hi" })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("bash", &json!({ "command": "echo bye" })),
            Decision::Ask
        );
    }

    #[test]
    fn headless_denies_all_ask_decisions_by_default() {
        let policy = Policy::default().with_headless(true);

        for tool in ["read_file", "glob", "grep"] {
            assert_eq!(policy.decide(tool, &json!({})), Decision::Allow, "{tool}");
        }
        for tool in [
            "write_file",
            "edit_file",
            "run",
            "bash",
            "mcp__docs__search",
        ] {
            match policy.decide(tool, &json!({})) {
                Decision::Deny(reason) => {
                    assert!(
                        reason.contains("headless mode"),
                        "expected headless reason for {tool}, got: {reason}"
                    );
                }
                other => panic!("expected Deny for {tool} in headless mode, got {other:?}"),
            }
        }
    }

    #[test]
    fn headless_respects_allow_run_and_allow_writes_while_deny_always_wins() {
        let rules = PermissionsConfig {
            allow_run: vec![vec!["cargo".into(), "test".into()]],
            deny_tools: vec!["write_file".into()],
            ..PermissionsConfig::default()
        };
        let policy = Policy::from_config(&rules)
            .with_headless(true)
            .with_allow_writes(true);

        assert_eq!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["test"] })),
            Decision::Allow
        );
        assert!(matches!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["publish"] })),
            Decision::Deny(_)
        ));
        assert_eq!(
            policy.decide("edit_file", &json!({ "path": "src/lib.rs" })),
            Decision::Allow
        );
        // deny_tools must still beat --allow-writes
        assert!(matches!(
            policy.decide("write_file", &json!({ "path": "a.txt" })),
            Decision::Deny(msg) if msg.contains("denied by configuration")
        ));
        // --allow-writes never allows bash or MCP tools
        assert!(matches!(
            policy.decide("bash", &json!({ "command": "echo hi" })),
            Decision::Deny(_)
        ));
        assert!(matches!(
            policy.decide("mcp__docs__edit", &json!({})),
            Decision::Deny(_)
        ));
    }

    #[test]
    fn headless_allow_writes_allows_both_file_edit_tools() {
        let policy = Policy::default()
            .with_headless(true)
            .with_allow_writes(true);

        assert_eq!(
            policy.decide("write_file", &json!({ "path": "a.txt" })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("edit_file", &json!({ "path": "a.txt" })),
            Decision::Allow
        );
        assert!(matches!(
            policy.decide("bash", &json!({ "command": "cargo test" })),
            Decision::Deny(_)
        ));
    }

    #[test]
    fn sandboxed_worktree_auto_allows_local_tools_but_never_overrides_denies() {
        let rules = PermissionsConfig {
            deny_tools: vec!["edit_file".into()],
            deny_run: vec![vec!["git".into(), "push".into(), "*".into()]],
            deny_bash: vec!["rm -rf".into()],
            ..PermissionsConfig::default()
        };
        let policy = Policy::from_config(&rules)
            .with_headless(true)
            .with_sandboxed_worktree(true);

        assert_eq!(
            policy.decide("write_file", &json!({ "path": "a.txt" })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("run", &json!({ "program": "cargo", "args": ["test"] })),
            Decision::Allow
        );
        assert_eq!(
            policy.decide("bash", &json!({ "command": "echo ok | cat" })),
            Decision::Allow
        );
        // Explicit deny rules MUST still win.
        assert!(matches!(
            policy.decide("edit_file", &json!({ "path": "a.txt" })),
            Decision::Deny(msg) if msg.contains("denied by configuration")
        ));
        assert!(matches!(
            policy.decide("run", &json!({ "program": "git", "args": ["push", "origin"] })),
            Decision::Deny(msg) if msg.contains("deny_run")
        ));
        assert!(matches!(
            policy.decide("bash", &json!({ "command": "rm -rf /tmp/x" })),
            Decision::Deny(msg) if msg.contains("deny_bash")
        ));
        // Malformed `run` inputs without a valid program must NOT be auto-allowed.
        assert!(matches!(
            policy.decide("run", &json!({})),
            Decision::Deny(_)
        ));
        // MCP tools remain governed by Ask/Deny even in sandboxed worktrees.
        assert!(matches!(
            policy.decide("mcp__docs__edit", &json!({})),
            Decision::Deny(_)
        ));
    }

    struct StubTool {
        name: &'static str,
        read_only: bool,
    }

    impl crate::tool::Tool for StubTool {
        fn name(&self) -> &str {
            self.name
        }
        fn spec(&self) -> crate::tool::ToolSpec {
            crate::tool::ToolSpec {
                name: self.name.into(),
                description: String::new(),
                parameters: json!({"type": "object", "properties": {}}),
            }
        }
        fn run<'a>(&'a self, _input: Value) -> crate::tool::ToolFuture<'a> {
            Box::pin(async { Ok(String::new()) })
        }
        fn preview(&self, _input: &Value) -> Result<String, crate::tool::ToolError> {
            Ok(String::new())
        }
        fn is_read_only(&self) -> bool {
            self.read_only
        }
    }

    #[test]
    fn decide_tool_auto_allows_only_host_verified_read_only_wasm_tools() {
        let ro_wasm = StubTool {
            name: "wasm__word-count",
            read_only: true,
        };
        let rw_wasm = StubTool {
            name: "wasm__writer",
            read_only: false,
        };
        let ro_mcp = StubTool {
            name: "mcp__srv__read",
            read_only: true,
        };

        let interactive = Policy::default();
        assert_eq!(
            interactive.decide_tool(&ro_wasm, &json!({})),
            Decision::Allow
        );
        assert_eq!(interactive.decide_tool(&rw_wasm, &json!({})), Decision::Ask);
        assert_eq!(interactive.decide_tool(&ro_mcp, &json!({})), Decision::Ask);

        let denied = Policy::from_config(&PermissionsConfig {
            deny_tools: vec!["wasm__word-count".into()],
            ..PermissionsConfig::default()
        });
        assert!(matches!(
            denied.decide_tool(&ro_wasm, &json!({})),
            Decision::Deny(msg) if msg.contains("denied by configuration")
        ));

        let headless = Policy::default().with_headless(true);
        assert_eq!(headless.decide_tool(&ro_wasm, &json!({})), Decision::Allow);
        assert!(matches!(
            headless.decide_tool(&rw_wasm, &json!({})),
            Decision::Deny(msg) if msg.contains("headless mode")
        ));
    }

    #[test]
    fn statically_denied_tools_are_detected_for_headless_and_deny_rules() {
        struct StubTool {
            name: &'static str,
            read_only: bool,
        }
        impl crate::tool::Tool for StubTool {
            fn name(&self) -> &str {
                self.name
            }
            fn spec(&self) -> crate::tool::ToolSpec {
                crate::tool::ToolSpec {
                    name: self.name.into(),
                    description: String::new(),
                    parameters: json!({}),
                }
            }
            fn run<'a>(&'a self, _input: Value) -> crate::tool::ToolFuture<'a> {
                Box::pin(async { Ok(String::new()) })
            }
            fn preview(&self, _input: &Value) -> Result<String, crate::tool::ToolError> {
                Ok(String::new())
            }
            fn is_read_only(&self) -> bool {
                self.read_only
            }
        }

        let read_file = StubTool {
            name: "read_file",
            read_only: true,
        };
        let write_file = StubTool {
            name: "write_file",
            read_only: false,
        };
        let run_tool = StubTool {
            name: "run",
            read_only: false,
        };
        let bash_tool = StubTool {
            name: "bash",
            read_only: false,
        };
        let ro_wasm = StubTool {
            name: "wasm__word-count",
            read_only: true,
        };
        let rw_wasm = StubTool {
            name: "wasm__writer",
            read_only: false,
        };

        // Interactive mode only statically denies explicit deny_tools / Deny overrides.
        let interactive = Policy::from_config(&PermissionsConfig {
            deny_tools: vec!["bash".into()],
            ..PermissionsConfig::default()
        });
        assert!(!interactive.is_tool_statically_denied(&read_file));
        assert!(!interactive.is_tool_statically_denied(&write_file));
        assert!(!interactive.is_tool_statically_denied(&run_tool));
        assert!(interactive.is_tool_statically_denied(&bash_tool));

        // Headless with allow_writes + allow_run keeps read/write/run and omits bash + untrusted rw wasm.
        let headless_eval = Policy::from_config(&PermissionsConfig {
            allow_run: vec![vec!["cargo".into(), "test".into(), "*".into()]],
            ..PermissionsConfig::default()
        })
        .with_headless(true)
        .with_allow_writes(true);
        assert!(!headless_eval.is_tool_statically_denied(&read_file));
        assert!(!headless_eval.is_tool_statically_denied(&write_file));
        assert!(!headless_eval.is_tool_statically_denied(&run_tool));
        assert!(headless_eval.is_tool_statically_denied(&bash_tool));
        assert!(!headless_eval.is_tool_statically_denied(&ro_wasm));
        assert!(headless_eval.is_tool_statically_denied(&rw_wasm));

        // Headless without allow_writes or allow_run omits write_file, run, and bash.
        let headless_ro = Policy::default().with_headless(true);
        assert!(!headless_ro.is_tool_statically_denied(&read_file));
        assert!(headless_ro.is_tool_statically_denied(&write_file));
        assert!(headless_ro.is_tool_statically_denied(&run_tool));
        assert!(headless_ro.is_tool_statically_denied(&bash_tool));

        // Sandboxed worktree allows run/bash/write unless in deny_tools.
        let worktree = Policy::default()
            .with_headless(true)
            .with_sandboxed_worktree(true);
        assert!(!worktree.is_tool_statically_denied(&write_file));
        assert!(!worktree.is_tool_statically_denied(&run_tool));
        assert!(!worktree.is_tool_statically_denied(&bash_tool));

        // Explicit Allow override keeps a custom tool available even in headless mode.
        let with_override = headless_ro.with_override("wasm__writer", Decision::Allow);
        assert!(!with_override.is_tool_statically_denied(&rw_wasm));

        // allow_mcp exposes and allows mcp__* tools in headless mode while preserving deny_tools.
        let mcp_nav = StubTool {
            name: "mcp__playwright__browser_navigate",
            read_only: false,
        };
        let mcp_denied = StubTool {
            name: "mcp__playwright__browser_close",
            read_only: false,
        };
        assert!(worktree.is_tool_statically_denied(&mcp_nav));
        let allow_mcp = Policy::from_config(&PermissionsConfig {
            deny_tools: vec!["mcp__playwright__browser_close".into()],
            ..PermissionsConfig::default()
        })
        .with_headless(true)
        .with_allow_mcp(true);
        assert!(!allow_mcp.is_tool_statically_denied(&mcp_nav));
        assert!(allow_mcp.is_tool_statically_denied(&mcp_denied));
        assert_eq!(allow_mcp.decide_tool(&mcp_nav, &json!({})), Decision::Allow);
        assert!(matches!(
            allow_mcp.decide_tool(&mcp_denied, &json!({})),
            Decision::Deny(msg) if msg.contains("denied by configuration")
        ));
        // Non-MCP unknown/WASM tools remain denied even when allow_mcp is enabled.
        assert!(allow_mcp.is_tool_statically_denied(&rw_wasm));
    }

    #[test]
    fn bash_job_allows_readonly_actions_and_gates_kill() {
        let interactive = Policy::default();
        for action in ["status", "output", "wait", "list"] {
            assert_eq!(
                interactive.decide("bash_job", &json!({ "action": action, "job_id": "bg-1" })),
                Decision::Allow,
                "{action} should be allowed"
            );
        }
        assert_eq!(
            interactive.decide("bash_job", &json!({ "action": "kill", "job_id": "bg-1" })),
            Decision::Ask
        );
        assert_eq!(interactive.decide("bash_job", &json!({})), Decision::Ask);

        // Strict headless mode denies `kill` while still allowing read-only inspection if exposed.
        let headless = Policy::default().with_headless(true);
        assert!(matches!(
            headless.decide("bash_job", &json!({ "action": "kill", "job_id": "bg-1" })),
            Decision::Deny(_)
        ));
        let bash_job_stub = StubTool {
            name: "bash_job",
            read_only: false,
        };
        assert!(headless.is_tool_statically_denied(&bash_job_stub));

        // Sandboxed worktree / --dangerously-allow-all allows `kill`, while deny_tools still wins.
        let worktree = Policy::default()
            .with_headless(true)
            .with_sandboxed_worktree(true);
        assert_eq!(
            worktree.decide("bash_job", &json!({ "action": "kill", "job_id": "bg-1" })),
            Decision::Allow
        );
        let denied = Policy::from_config(&PermissionsConfig {
            deny_tools: vec!["bash_job".into()],
            ..PermissionsConfig::default()
        })
        .with_sandboxed_worktree(true);
        assert!(matches!(
            denied.decide("bash_job", &json!({ "action": "status", "job_id": "bg-1" })),
            Decision::Deny(_)
        ));
    }
}
