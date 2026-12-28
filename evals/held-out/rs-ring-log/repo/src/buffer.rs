use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEvent {
    pub seq: u64,
    pub payload: String,
}

#[derive(Debug, Clone)]
pub struct RingLog {
    capacity: usize,
    next_seq: u64,
    buf: VecDeque<LogEvent>,
}

impl RingLog {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            next_seq: 0,
            buf: VecDeque::with_capacity(capacity),
        }
    }

    pub fn push(&mut self, payload: impl Into<String>) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        if self.buf.len() == self.capacity {
            self.buf.pop_front();
        }
        self.buf.push_back(LogEvent {
            seq,
            payload: payload.into(),
        });
        seq
    }

    pub fn earliest_seq(&self) -> u64 {
        self.buf.front().map(|e| e.seq).unwrap_or(0)
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn iter(&self) -> impl Iterator<Item = &LogEvent> {
        self.buf.iter()
    }
}
