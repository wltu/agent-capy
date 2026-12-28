pub mod cache;
pub mod clock;
pub mod entry;

pub use cache::LruTtlCache;
pub use clock::ManualClock;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_put_and_get() {
        let mut c = LruTtlCache::new(2);
        c.put("a", 1, 0, 100);
        assert_eq!(c.get(&"a", 10), Some(&1));
    }
}
