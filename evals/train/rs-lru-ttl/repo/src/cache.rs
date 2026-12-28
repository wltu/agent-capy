use crate::entry::Entry;
use std::collections::HashMap;
use std::hash::Hash;

pub struct LruTtlCache<K, V> {
    capacity: usize,
    seq: u64,
    map: HashMap<K, Entry<V>>,
}

impl<K: Eq + Hash + Clone, V> LruTtlCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            seq: 0,
            map: HashMap::new(),
        }
    }

    pub fn len(&self, _now: u64) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self, now: u64) -> bool {
        self.len(now) == 0
    }

    pub fn get(&mut self, key: &K, now: u64) -> Option<&V> {
        let expired = self.map.get(key)?.is_expired(now);
        if expired {
            return None;
        }
        Some(&self.map.get(key)?.value)
    }

    pub fn put(&mut self, key: K, value: V, now: u64, ttl: u64) {
        if self.capacity == 0 {
            return;
        }
        if self.map.len() >= self.capacity {
            if let Some(victim) = self
                .map
                .iter()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(k, _)| k.clone())
            {
                self.map.remove(&victim);
            }
        }
        self.seq += 1;
        self.map.insert(
            key,
            Entry {
                value,
                expires_at: now.saturating_add(ttl),
                last_used_seq: self.seq,
            },
        );
    }
}
