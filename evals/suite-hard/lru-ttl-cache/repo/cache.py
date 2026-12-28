import time


class LruTtlCache:
    def __init__(self, capacity: int, default_ttl=None, sliding: bool = False, clock=time.monotonic):
        self.capacity = capacity
        self.default_ttl = default_ttl
        self.sliding = sliding
        self.clock = clock
        self._data = {}

    def put(self, key, value, ttl=None):
        self._data[key] = value

    def get(self, key, default=None):
        return self._data.get(key, default)

    def stats(self) -> dict:
        return {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0, "size": len(self._data)}
