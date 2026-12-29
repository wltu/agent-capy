import unittest
from patch import apply_patch


class SmokeTests(unittest.TestCase):
    def test_add_key(self):
        out = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(out, {"a": 1, "b": 2})
