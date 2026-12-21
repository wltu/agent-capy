use crate::config::PermissionsConfig;
use serde_json::Value;
#[cfg(test)]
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
    #[cfg(test)]
    overrides: HashMap<String, Decision>,
}

impl Policy {
    pub fn from_config(rules: &PermissionsConfig) -> Self {
        Self {
            rules: rules.clone(),
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn with_override(mut self, tool: impl Into<String>, decision: Decision) -> Self {
        self.overrides.insert(tool.into(), decision);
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

    pub fn decide(&self, tool: &str, input: &Value) -> Decision {
        #[cfg(test)]
        if let Some(decision) = self.overrides.get(tool) {
            return decision.clone();
        }

        // Deny always wins over allow rules, session approvals, and defaults.
        if self.rules.deny_tools.iter().any(|t| t == tool) {
            return Decision::Deny(format!("tool `{tool}` is denied by configuration"));
        }

        match tool {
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
                    if has_shell_metacharacters(cmd) {
                        return Decision::Ask;
                    }
                    if self.session_bash.contains(cmd)
                        || self.rules.allow_bash.iter().any(|pat| pat == cmd)
                    {
                        return Decision::Allow;
                    }
                }
                Decision::Ask
            }
            "read_file" | "glob" | "grep" => Decision::Allow,
            // Fail closed: mutating and unknown/future tools always ask.
            _ => Decision::Ask,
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
}
