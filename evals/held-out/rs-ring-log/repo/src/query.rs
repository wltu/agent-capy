use crate::buffer::{LogEvent, RingLog};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    pub events: Vec<LogEvent>,
    pub next_cursor: u64,
    pub dropped: u64,
}

pub fn read_since(log: &RingLog, cursor: u64, limit: usize) -> Page {
    let events: Vec<LogEvent> = log
        .iter()
        .filter(|e| e.seq >= cursor)
        .take(limit)
        .cloned()
        .collect();
    let next_cursor = events.last().map(|e| e.seq + 1).unwrap_or(cursor);
    Page {
        events,
        next_cursor,
        dropped: 0,
    }
}
