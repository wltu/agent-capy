import unittest
from search import suggest
from trie import WeightedTrie


class TrieEvalTests(unittest.TestCase):
    def test_case_insensitive_tiebreak_and_pruning(self):
        t = WeightedTrie()
        t.insert("Rust", 10)
        t.insert("ruby", 10)
        t.insert("run", 20)
        self.assertEqual(suggest(t, "RU", 3), ["run", "ruby", "Rust"])

        base_nodes = t.node_count()
        t.insert("xylophone", 1)
        self.assertGreater(t.node_count(), base_nodes)
        self.assertTrue(t.remove("XYLOPHONE"))
        self.assertEqual(t.node_count(), base_nodes)
        self.assertFalse(t.remove("xylophone"))

    def test_fuzzy_damerau_levenshtein_fallback(self):
        t = WeightedTrie()
        t.insert("python", 30)
        t.insert("pytest", 20)
        t.insert("pylon", 10)
        t.insert("rust", 50)
        # Transposition typo 'pyhton' -> matches 'python' via edit distance 1
        self.assertEqual(suggest(t, "pyhton", 3, fuzzy=True), ["python"])
        # Exact prefix 'pyt' gets ['python', 'pytest'], plus fuzzy distance-1 'pylon' ('pyl' vs 'pyt')
        self.assertEqual(suggest(t, "pyt", 3, fuzzy=True), ["python", "pytest", "pylon"])
        # Without fuzzy, only exact prefix matches returned
        self.assertEqual(suggest(t, "pyt", 3, fuzzy=False), ["python", "pytest"])
