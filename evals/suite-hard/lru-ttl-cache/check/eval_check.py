import unittest
from cache import LruTtlCache


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += dt


class LruTtlEvalCheck(unittest.TestCase):
    def test_expired_entries_purged_before_live_lru_eviction(self):
        clk = FakeClock()
        c = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk)
        c.put("a", 1, ttl=5.0)
        c.put("b", 2, ttl=20.0)
        clk.advance(6.0)  # 'a' is expired, 'b' is live
        c.put("c", 3, ttl=20.0)
        self.assertEqual(c.get("b"), 2)
        self.assertEqual(c.get("c"), 3)
        self.assertIsNone(c.get("a"))
        st = c.stats()
        self.assertEqual(st["evictions"], 0)
        self.assertEqual(st["expirations"], 1)
        self.assertEqual(st["size"], 2)

    def test_lru_evicts_least_recently_used_live_entry(self):
        clk = FakeClock()
        c = LruTtlCache(capacity=2, default_ttl=100.0, clock=clk)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)  # 'a' becomes MRU, 'b' is LRU
        c.put("c", 3)
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)
        st = c.stats()
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["hits"], 3)
        self.assertEqual(st["misses"], 1)

    def test_sliding_ttl_refreshes_on_get(self):
        clk = FakeClock()
        c = LruTtlCache(capacity=2, default_ttl=10.0, sliding=True, clock=clk)
        c.put("x", 42)
        clk.advance(7.0)
        self.assertEqual(c.get("x"), 42)  # refreshes expiry to 107 + 10 = 117
        clk.advance(7.0)  # now 114 < 117 -> still alive!
        self.assertEqual(c.get("x"), 42)
        clk.advance(11.0)  # now 125 > 124 -> expired!
        self.assertIsNone(c.get("x"))
        self.assertEqual(c.stats()["expirations"], 1)

    def test_zero_capacity_and_nonpositive_ttl(self):
        clk = FakeClock()
        c0 = LruTtlCache(capacity=0, clock=clk)
        c0.put("a", 1)
        self.assertIsNone(c0.get("a"))
        self.assertEqual(c0.stats()["size"], 0)

        c = LruTtlCache(capacity=2, default_ttl=10.0, clock=clk)
        c.put("a", 1)
        c.put("a", 2, ttl=0.0)  # immediately expired / removed
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.stats()["size"], 0)


if __name__ == "__main__":
    unittest.main()
