import unittest
from search import suggest
from trie import WeightedTrie


class SmokeTests(unittest.TestCase):
    def test_basic_prefix(self):
        t = WeightedTrie()
        t.insert("apple", 10)
        t.insert("apricot", 5)
        self.assertEqual(suggest(t, "ap", 2), ["apple", "apricot"])
