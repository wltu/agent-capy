use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Default, Clone)]
pub struct DiGraph {
    pub adj: BTreeMap<String, Vec<String>>,
    pub nodes: BTreeSet<String>,
}

impl DiGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: impl Into<String>) {
        let n = node.into();
        self.nodes.insert(n.clone());
        self.adj.entry(n).or_default();
    }

    pub fn add_edge(&mut self, from: impl Into<String>, to: impl Into<String>) {
        let f = from.into();
        let t = to.into();
        self.nodes.insert(f.clone());
        self.nodes.insert(t.clone());
        self.adj.entry(f).or_default().push(t.clone());
        self.adj.entry(t).or_default();
    }
}
