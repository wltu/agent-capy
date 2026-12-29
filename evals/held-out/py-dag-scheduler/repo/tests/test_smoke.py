import unittest
from graph import TaskSpec
from simulator import simulate


class SmokeTests(unittest.TestCase):
    def test_single_task(self):
        res = simulate([TaskSpec("a", 5)], max_workers=1)
        self.assertEqual(res.makespan, 5)
        self.assertEqual(res.assignments["a"], (0, 5))
