pub mod apply;
pub mod diff;

pub use apply::apply_unified_diff;
pub use diff::{Hunk, HunkLine, parse_hunks};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_single_replacement_hunk() {
        let orig = "a\nb\nc\n";
        let patch = "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n";
        assert_eq!(apply_unified_diff(orig, patch).unwrap(), "a\nB\nc\n");
    }
}
