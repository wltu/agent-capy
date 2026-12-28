import unittest
from rollup import rollup_logs


class SmokeTests(unittest.TestCase):
    def test_single_utc_line(self):
        raw = '{"ts":"2026-01-01T00:00:15Z","service":"api","latency_ms":42,"status":200}\n'
        rep = rollup_logs(raw, bucket_secs=60)
        self.assertEqual(len(rep.buckets), 1)
        self.assertEqual(rep.buckets[0].p50, 42.0)
