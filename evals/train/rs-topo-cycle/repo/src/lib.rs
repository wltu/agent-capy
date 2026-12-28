pub mod graph;
pub mod sort;

pub use graph::DiGraph;
pub use sort::{CycleError, topo_sort};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_simple_chain() {
        let mut g = DiGraph::new();
        g.add_edge("a", "b");
        g.add_edge("b", "c");
        assert_eq!(topo_sort(&g).unwrap(), vec!["a", "b", "c"]);
    }
}
