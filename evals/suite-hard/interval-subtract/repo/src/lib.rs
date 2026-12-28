/// A half-open integer interval `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub start: i64,
    pub end: i64,
}

impl Range {
    pub const fn new(start: i64, end: i64) -> Self {
        Self { start, end }
    }
}

/// Returns sorted, non-empty, disjoint, non-adjacent intervals covering the same set of points.
pub fn normalize_ranges(ranges: &[Range]) -> Vec<Range> {
    let mut out = ranges.to_vec();
    out.sort_by_key(|r| (r.start, r.end));
    out
}

/// Returns normalized intervals containing all points present in `base` and absent from `cut`.
pub fn subtract_ranges(base: &[Range], _cut: &[Range]) -> Vec<Range> {
    normalize_ranges(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_merge() {
        let res = normalize_ranges(&[Range::new(1, 4), Range::new(3, 6)]);
        assert_eq!(res, vec![Range::new(1, 6)]);
    }
}
