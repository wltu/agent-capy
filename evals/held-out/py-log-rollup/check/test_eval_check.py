import json
import unittest
from rollup import rollup_logs


class LogRollupEvalTests(unittest.TestCase):
    def test_timezone_conversion_out_of_order_and_nearest_rank(self):
        # 2026-01-01T05:30:10+05:30 == 2026-01-01T00:00:10Z (same bucket!)
        # 2025-12-31T20:00:50-04:00 == 2026-01-01T00:00:50Z (same bucket!)
        lines = [
            json.dumps({"ts": "2026-01-01T05:30:10+05:30", "service": "api", "latency_ms": 100, "status": 500}),
            json.dumps({"ts": "2025-12-31T20:00:50-04:00", "service": "api", "latency_ms": 10, "status": 200}),
            json.dumps({"ts": "2026-01-01T00:00:20Z", "service": "api", "latency_ms": 20, "status": 200}),
            json.dumps({"ts": "2026-01-01T00:00:30Z", "service": "api", "latency_ms": 30, "status": 200}),
            "not valid json",
            json.dumps({"ts": "2026-01-01T00:00:30Z", "service": "api", "latency_ms": -5, "status": 200}),
            json.dumps({"ts": "2026-01-01T00:01:05Z", "service": "auth", "latency_ms": 5, "status": 503}),
        ]
        rep = rollup_logs("\n".join(lines), bucket_secs=60)
        self.assertEqual(rep.malformed_lines, 2)
        self.assertEqual(len(rep.buckets), 2)
        # Sorted by (bucket_start_utc, service)
        b0, b1 = rep.buckets
        self.assertEqual(b0.service, "api")
        self.assertEqual(b0.count, 4)
        self.assertEqual(b0.error_count, 1)
        # Sorted latencies: [10, 20, 30, 100] -> nearest rank p50=ceil(2)=20, p95=ceil(3.8)=100, p99=100
        self.assertEqual(b0.p50, 20.0)
        self.assertEqual(b0.p95, 100.0)
        self.assertEqual(b0.p99, 100.0)
        self.assertEqual(b1.service, "auth")
        self.assertEqual(b1.error_count, 1)
