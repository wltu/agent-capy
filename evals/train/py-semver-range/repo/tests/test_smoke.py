import unittest
from resolver import select_highest
from version import Version


class SmokeTests(unittest.TestCase):
    def test_basic_caret(self):
        self.assertEqual(
            select_highest(["1.0.0", "1.4.2", "2.0.0"], "^1.2.0"),
            Version.parse("1.4.2"),
        )
