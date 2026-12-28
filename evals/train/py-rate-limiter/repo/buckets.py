class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float, now: float) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = capacity
        self.last_refill = now

    def refill(self, now: float) -> None:
        elapsed = now - self.last_refill
        added = int(elapsed * self.refill_per_sec)
        self.tokens = min(self.capacity, self.tokens + added)
        self.last_refill = now

    def try_acquire(self, cost: float, now: float) -> tuple[bool, float]:
        self.refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        # BUG: partially drains tokens and returns wrong retry_after
        self.tokens = 0.0
        return False, 1.0
