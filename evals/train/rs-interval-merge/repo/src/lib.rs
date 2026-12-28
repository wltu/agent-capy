pub mod calendar;
pub mod range;

pub use calendar::Calendar;
pub use range::{Range, merge_ranges};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_basic_overlap() {
        let r1 = Range::new(1, 5).unwrap();
        let r2 = Range::new(3, 8).unwrap();
        assert_eq!(merge_ranges(&[r1, r2]), vec![Range::new(1, 8).unwrap()]);
    }
}
