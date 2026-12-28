import unittest
from cache import LruTtlCache


class BasicCacheTest(unittest.TestCase):
    def test_basic_put_get(self):
        c = LruTtlCache(capacity=2)
        c.put("a", 1)
        self.assertEqual(c.get("a"), 1)


if __name__ == "__main__":
    unittest.main()
