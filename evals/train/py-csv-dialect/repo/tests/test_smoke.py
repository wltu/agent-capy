import unittest
from scanner import parse_csv


class SmokeTests(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(parse_csv("a,b\n1,2\n"), [["a", "b"], ["1", "2"]])
