from buckets import TokenBucket


class RateLimiter:
    def __init__(self, default_capacity: float, default_refill_per_sec: float, clock) -> None:
        self.default_capacity = default_capacity
        self.default_refill_per_sec = default_refill_per_sec
        self.clock = clock
        self._overrides: dict[str, tuple[float, float]] = {}
        self._buckets: dict[str, TokenBucket] = {}

    def set_tenant_limit(self, tenant: str, capacity: float, refill_per_sec: float) -> None:
        self._overrides[tenant] = (capacity, refill_per_sec)

    def try_acquire(self, tenant: str, cost: float = 1.0) -> tuple[bool, float]:
        now = self.clock.now()
        if tenant not in self._buckets:
            cap, rate = self._overrides.get(
                tenant, (self.default_capacity, self.default_refill_per_sec)
            )
            self._buckets[tenant] = TokenBucket(cap, rate, now)
        return self._buckets[tenant].try_acquire(cost, now)
