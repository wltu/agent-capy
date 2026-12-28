use topo_cycle::{DiGraph, topo_sort};

#[test]
fn lexicographically_smallest_with_duplicate_edges_and_isolated() {
    let mut g = DiGraph::new();
    g.add_node("z_iso");
    g.add_edge("d", "a");
    g.add_edge("d", "a"); // duplicate edge
    g.add_edge("b", "c");
    // Ready initially: b, d, z_iso -> pick b (unlocks c) -> ready: c, d, z_iso -> pick c -> pick d (unlocks a) -> pick a -> pick z_iso
    assert_eq!(topo_sort(&g).unwrap(), vec!["b", "c", "d", "a", "z_iso"]);
}

#[test]
fn reports_normalized_cycle_path_even_with_non_cycle_prefix() {
    let mut g = DiGraph::new();
    g.add_edge("entry", "m");
    g.add_edge("m", "x");
    g.add_edge("x", "c");
    g.add_edge("c", "m");
    g.add_edge("m", "tail");

    let err = topo_sort(&g).unwrap_err();
    // Cycle is c -> m -> x -> c (rotated to smallest node 'c')
    assert_eq!(err.cycle, vec!["c", "m", "x", "c"]);
}

#[test]
fn detects_self_loop() {
    let mut g = DiGraph::new();
    g.add_edge("a", "b");
    g.add_edge("b", "b");
    let err = topo_sort(&g).unwrap_err();
    assert_eq!(err.cycle, vec!["b", "b"]);
}
