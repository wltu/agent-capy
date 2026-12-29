use crate::pattern::RoutePattern;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteOutcome {
    Matched {
        handler: String,
        params: BTreeMap<String, String>,
    },
    MethodNotAllowed {
        allowed: Vec<String>,
    },
    NotFound,
}

struct Entry {
    method: String,
    pattern: RoutePattern,
    handler: String,
}

#[derive(Default)]
pub struct Router {
    entries: Vec<Entry>,
}

impl Router {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, method: &str, pattern: &str, handler: &str) {
        self.entries.push(Entry {
            method: method.to_ascii_uppercase(),
            pattern: RoutePattern::parse(pattern),
            handler: handler.to_string(),
        });
    }

    pub fn resolve(&self, method: &str, path: &str) -> RouteOutcome {
        let m = method.to_ascii_uppercase();
        for e in &self.entries {
            if e.method == m
                && let Some(params) = e.pattern.match_path(path)
            {
                return RouteOutcome::Matched {
                    handler: e.handler.clone(),
                    params,
                };
            }
        }
        RouteOutcome::NotFound
    }
}
