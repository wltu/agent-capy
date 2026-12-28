pub mod buffer;
pub mod query;

pub use buffer::{LogEvent, RingLog};
pub use query::{Page, read_since};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pushes_and_reads_basic() {
        let mut log = RingLog::new(4);
        assert_eq!(log.push("a"), 0);
        assert_eq!(log.push("b"), 1);
        let page = read_since(&log, 0, 10);
        assert_eq!(page.events.len(), 2);
        assert_eq!(page.next_cursor, 2);
        assert_eq!(page.dropped, 0);
    }
}
