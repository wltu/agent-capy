import unittest

from pager import paginate


class EvalCheckPager(unittest.TestCase):
    def test_exact_multiple_boundary(self):
        items = [10, 20, 30, 40, 50, 60]
        p1 = paginate(items, page=1, page_size=3)
        self.assertEqual(p1.items, [10, 20, 30])
        self.assertEqual(p1.total_pages, 2)
        self.assertTrue(p1.has_next)

        p2 = paginate(items, page=2, page_size=3)
        self.assertEqual(p2.items, [40, 50, 60])
        self.assertEqual(p2.total_pages, 2)
        self.assertFalse(p2.has_next)

    def test_partial_last_page_and_out_of_range(self):
        items = [1, 2, 3, 4, 5]
        p3 = paginate(items, page=3, page_size=2)
        self.assertEqual(p3.items, [5])
        self.assertEqual(p3.total_pages, 3)
        self.assertFalse(p3.has_next)

        p4 = paginate(items, page=4, page_size=2)
        self.assertEqual(p4.items, [])
        self.assertEqual(p4.total_pages, 3)
        self.assertFalse(p4.has_next)

    def test_empty_and_validation(self):
        p = paginate([], page=1, page_size=3)
        self.assertEqual(p.items, [])
        self.assertEqual(p.total_pages, 0)
        self.assertFalse(p.has_next)
        with self.assertRaises(ValueError):
            paginate([1], page=0, page_size=2)
        with self.assertRaises(ValueError):
            paginate([1], page=1, page_size=0)


if __name__ == "__main__":
    unittest.main()
