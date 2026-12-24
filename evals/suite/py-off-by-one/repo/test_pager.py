import unittest

from pager import paginate


class TestPager(unittest.TestCase):
    def test_exact_multiple_pages(self):
        p = paginate([1, 2, 3, 4], page=1, page_size=2)
        self.assertEqual(p.items, [1, 2])
        self.assertEqual(p.total_pages, 2)
        self.assertTrue(p.has_next)

    def test_empty_list(self):
        p = paginate([], page=1, page_size=5)
        self.assertEqual(p.items, [])
        self.assertEqual(p.total_pages, 0)
        self.assertFalse(p.has_next)


if __name__ == "__main__":
    unittest.main()
