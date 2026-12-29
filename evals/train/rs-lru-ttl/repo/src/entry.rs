#[derive(Debug, Clone)]
pub struct Entry<V> {
    pub value: V,
    pub expires_at: u64,
    pub last_used_seq: u64,
}

impl<V> Entry<V> {
    pub fn is_expired(&self, now: u64) -> bool {
        now > self.expires_at
    }
}
