use interval_subtract::{Range, normalize_ranges, subtract_ranges};

#[test]
fn drops_empty_and_inverted_and_merges_adjacent() {
    let input = [
        Range::new(10, 10),
        Range::new(8, 3),
        Range::new(5, 8),
        Range::new(1, 3),
        Range::new(3, 5),
        Range::new(12, 15),
    ];
    assert_eq!(
        normalize_ranges(&input),
        vec![Range::new(1, 8), Range::new(12, 15)]
    );
}

#[test]
fn subtract_punches_multiple_holes_and_trims_edges() {
    let base = [Range::new(0, 20), Range::new(25, 30)];
    let cut = [
        Range::new(-5, 2),
        Range::new(5, 7),
        Range::new(7, 10),
        Range::new(18, 27),
        Range::new(30, 35),
    ];
    assert_eq!(
        subtract_ranges(&base, &cut),
        vec![Range::new(2, 5), Range::new(10, 18), Range::new(27, 30)]
    );
}

#[test]
fn subtract_handles_full_coverage_and_extremes_without_overflow() {
    assert_eq!(
        subtract_ranges(&[Range::new(1, 10)], &[Range::new(0, 11)]),
        vec![]
    );
    assert_eq!(
        subtract_ranges(
            &[Range::new(i64::MIN, i64::MAX)],
            &[Range::new(0, 10), Range::new(i64::MIN, i64::MIN + 1)]
        ),
        vec![
            Range::new(i64::MIN + 1, 0),
            Range::new(10, i64::MAX),
        ]
    );
}

#[test]
fn subtract_ignores_empty_cuts_and_unsorted_inputs() {
    let base = [Range::new(10, 20), Range::new(0, 5), Range::new(5, 10)];
    let cut = [Range::new(8, 8), Range::new(12, 4), Range::new(6, 14)];
    assert_eq!(
        subtract_ranges(&base, &cut),
        vec![Range::new(0, 6), Range::new(14, 20)]
    );
}
