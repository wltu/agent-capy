import unittest
from matcher import IgnoreMatcher


class SmokeTests(unittest.TestCase):
    def test_simple_extension(self):
        m = IgnoreMatcher("*.log\n")
        self.assertTrue(m.is_ignored("app.log"))
        self.assertFalse(m.is_ignored("app.py"))
