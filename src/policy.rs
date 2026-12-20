use serde_json::Value;
#[cfg(test)]
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Ask,
    #[cfg_attr(not(test), allow(dead_code))]
    Deny(String),
}

#[derive(Debug, Default)]
pub struct Policy {
    #[cfg(test)]
    overrides: HashMap<String, Decision>,
}

impl Policy {
    #[cfg(test)]
    pub fn with_override(mut self, tool: impl Into<String>, decision: Decision) -> Self {
        self.overrides.insert(tool.into(), decision);
        self
    }

    pub fn decide(&self, tool: &str, _input: &Value) -> Decision {
        #[cfg(test)]
        if let Some(decision) = self.overrides.get(tool) {
            return decision.clone();
        }
        match tool {
            "read_file" | "glob" | "grep" => Decision::Allow,
            // Fail closed: mutating, shell, and unknown/future tools always ask.
            _ => Decision::Ask,
        }
    }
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
}
