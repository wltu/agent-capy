use lru_ttl::LruTtlCache;

#[test]
fn expiry_boundary_and_zero_ttl() {
    let mut c = LruTtlCache::new(3);
    c.put("a", 1, 10, 5); // expires at 15
    assert_eq!(c.get(&"a", 14), Some(&1));
    assert_eq!(c.get(&"a", 15), None);
    assert_eq!(c.len(15), 0);

    c.put("zero", 99, 20, 0);
    assert_eq!(c.get(&"zero", 20), None);
    assert_eq!(c.len(20), 0);
}

#[test]
fn purges_expired_before_evicting_live_lru() {
    let mut c = LruTtlCache::new(2);
    c.put("live_old", 1, 0, 100);
    c.put("short_new", 2, 1, 5); // expires at 6
    // At t=10, short_new is expired so inserting "c" must NOT evict "live_old"!
    c.put("c", 3, 10, 100);
    assert_eq!(c.get(&"live_old", 10), Some(&1));
    assert_eq!(c.get(&"c", 10), Some(&3));
    assert_eq!(c.get(&"short_new", 10), None);
}

#[test]
fn get_and_update_refresh_recency_without_over_evicting() {
    let mut c = LruTtlCache::new(2);
    c.put("a", 1, 0, 100);
    c.put("b", 2, 1, 100);
    // Touch "a" via get -> "b" is now LRU
    assert_eq!(c.get(&"a", 2), Some(&1));
    // Updating existing key "a" at capacity must NOT evict "b"
    c.put("a", 10, 3, 100);
    assert_eq!(c.len(3), 2);
    assert_eq!(c.get(&"b", 4), Some(&2));
    // Now "a" is LRU; inserting "c" evicts "a" and keeps "b"
    c.put("c", 3, 5, 100);
    assert_eq!(c.get(&"a", 6), None);
    assert_eq!(c.get(&"b", 6), Some(&2));
    assert_eq!(c.get(&"c", 6), Some(&3));
}
