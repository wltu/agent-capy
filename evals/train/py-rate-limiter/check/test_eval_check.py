import unittest
from clock import FakeClock
from limiter import RateLimiter


class RateLimiterEvalTests(unittest.TestCase):
    def test_fractional_refill_does_not_lose_sub_token_progress(self):
        clk = FakeClock(0.0)
        rl = RateLimiter(2.0, 1.0, clk)
        self.assertTrue(rl.try_acquire("a", 2.0)[0])
        # Four 0.25s ticks should add up to 1.0 full token (int truncation bug gives 0!)
        for _ in range(4):
            clk.advance(0.25)
            rl.try_acquire("a", 2.0)  # rejected, must NOT consume tokens
        ok, wait = rl.try_acquire("a", 1.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(wait, 0.0)

    def test_atomic_rejection_and_exact_retry_after(self):
        clk = FakeClock(10.0)
        rl = RateLimiter(5.0, 2.0, clk)
        self.assertTrue(rl.try_acquire("a", 3.0)[0])  # 2.0 left
        ok, wait = rl.try_acquire("a", 4.0)  # needs 2.0 more at 2/s => 1.0s
        self.assertFalse(ok)
        self.assertAlmostEqual(wait, 1.0)
        # 2.0 tokens must still remain available!
        self.assertTrue(rl.try_acquire("a", 2.0)[0])

    def test_backward_clock_jump_and_invalid_cost_and_override_update(self):
        clk = FakeClock(100.0)
        rl = RateLimiter(5.0, 1.0, clk)
        self.assertTrue(rl.try_acquire("a", 2.0)[0])  # 3.0 left
        clk.advance(-50.0)  # clock moved backwards
        ok, _ = rl.try_acquire("a", 3.0)
        self.assertTrue(ok)

        with self.assertRaises(ValueError):
            rl.try_acquire("a", 6.0)

        # Tenant override applies even if tenant already had a bucket; advancing 2.0s
        # refills to the new 10.0 capacity at 5.0/s whether or not override resets tokens.
        rl.set_tenant_limit("a", 10.0, 5.0)
        clk.advance(2.0)
        self.assertTrue(rl.try_acquire("a", 8.0)[0])
