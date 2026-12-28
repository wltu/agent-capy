import unittest
from clock import FakeClock
from limiter import RateLimiter


class SmokeTests(unittest.TestCase):
    def test_allows_up_to_capacity(self):
        clk = FakeClock(0.0)
        rl = RateLimiter(2.0, 1.0, clk)
        self.assertEqual(rl.try_acquire("t1", 1.0), (True, 0.0))
        self.assertEqual(rl.try_acquire("t1", 1.0), (True, 0.0))
