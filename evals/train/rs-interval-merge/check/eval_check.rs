use interval_cal::{Calendar, Range, merge_ranges};

#[test]
fn rejects_empty_and_inverted_ranges() {
    assert_eq!(Range::new(5, 5), None);
    assert_eq!(Range::new(10, 2), None);
    assert_eq!(Range::new(0, 1), Some(Range { start: 0, end: 1 }));
}

#[test]
fn merges_adjacent_unsorted_and_contained_ranges() {
    let input = vec![
        Range::new(10, 12).unwrap(),
        Range::new(3, 5).unwrap(),
        Range::new(1, 3).unwrap(),
        Range::new(4, 6).unwrap(),
        Range::new(6, 10).unwrap(),
        Range::new(2, 4).unwrap(),
    ];
    assert_eq!(merge_ranges(&input), vec![Range::new(1, 12).unwrap()]);
}

#[test]
fn calendar_free_splits_interior_and_trims_edges() {
    let mut cal = Calendar::new();
    cal.block(Range::new(0, 10).unwrap());
    cal.block(Range::new(10, 20).unwrap());
    assert_eq!(cal.blocked(), &[Range::new(0, 20).unwrap()]);

    // Interior split
    cal.free(Range::new(5, 8).unwrap());
    assert_eq!(
        cal.blocked(),
        &[Range::new(0, 5).unwrap(), Range::new(8, 20).unwrap()]
    );

    // Cross-interval cut
    cal.free(Range::new(3, 12).unwrap());
    assert_eq!(
        cal.blocked(),
        &[Range::new(0, 3).unwrap(), Range::new(12, 20).unwrap()]
    );
    assert_eq!(cal.total_blocked(), 11);

    // Exact removal & non-overlapping no-op
    cal.free(Range::new(0, 3).unwrap());
    cal.free(Range::new(20, 25).unwrap());
    assert_eq!(cal.blocked(), &[Range::new(12, 20).unwrap()]);
}
