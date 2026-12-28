use crate::range::{Range, merge_ranges};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Calendar {
    blocked: Vec<Range>,
}

impl Calendar {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn blocked(&self) -> &[Range] {
        &self.blocked
    }

    pub fn block(&mut self, range: Range) {
        self.blocked.push(range);
        self.blocked = merge_ranges(&self.blocked);
    }

    pub fn free(&mut self, cut: Range) {
        let mut next = Vec::new();
        for r in &self.blocked {
            if cut.end <= r.start || cut.start >= r.end {
                next.push(*r);
            } else if cut.start <= r.start && cut.end >= r.end {
                // completely removed
            } else if cut.start <= r.start {
                next.push(Range {
                    start: cut.end,
                    end: r.end,
                });
            } else {
                // BUG: forgets right remainder when cut is strictly inside r
                next.push(Range {
                    start: r.start,
                    end: cut.start,
                });
            }
        }
        self.blocked = next;
    }

    pub fn total_blocked(&self) -> i64 {
        self.blocked.iter().map(Range::len).sum()
    }
}
