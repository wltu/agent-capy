use crate::graph::DiGraph;
use std::collections::{BTreeMap, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleError {
    pub cycle: Vec<String>,
}

pub fn topo_sort(graph: &DiGraph) -> Result<Vec<String>, CycleError> {
    let mut indeg: BTreeMap<String, usize> =
        graph.nodes.iter().map(|n| (n.clone(), 0)).collect();
    for neighbors in graph.adj.values() {
        for dst in neighbors {
            *indeg.entry(dst.clone()).or_insert(0) += 1;
        }
    }

    let mut q: VecDeque<String> = indeg
        .iter()
        .filter(|&(_, &d)| d == 0)
        .map(|(n, _)| n.clone())
        .collect();

    let mut out = Vec::with_capacity(graph.nodes.len());
    while let Some(u) = q.pop_front() {
        out.push(u.clone());
        if let Some(neighbors) = graph.adj.get(&u) {
            for v in neighbors {
                let d = indeg.get_mut(v).unwrap();
                *d -= 1;
                if *d == 0 {
                    q.push_back(v.clone());
                }
            }
        }
    }

    if out.len() == graph.nodes.len() {
        Ok(out)
    } else {
        Err(CycleError { cycle: Vec::new() })
    }
}
