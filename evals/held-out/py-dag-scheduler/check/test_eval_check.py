import unittest
from graph import TaskSpec
from simulator import simulate


class DagSchedulerEvalTests(unittest.TestCase):
    def test_parallel_workers_priority_and_tiebreak(self):
        tasks = [
            TaskSpec("a", duration=3, priority=1),
            TaskSpec("b", duration=2, priority=5),
            TaskSpec("c", duration=4, priority=5),
            TaskSpec("d", duration=2, priority=10, deps=("b",)),
        ]
        # With 2 workers:
        # t=0: ready=[a(1), b(5), c(5)] -> pick b and c (tie-break 'b' < 'c')
        # t=2: b finishes -> unlocks d(10); ready=[d(10), a(1)] -> pick d on freed worker (2..4)
        # t=4: c and d finish -> pick a (4..7)
        res = simulate(tasks, max_workers=2)
        self.assertEqual(res.assignments["b"], (0, 2))
        self.assertEqual(res.assignments["c"], (0, 4))
        self.assertEqual(res.assignments["d"], (2, 4))
        self.assertEqual(res.assignments["a"], (4, 7))
        self.assertEqual(res.makespan, 7)
        self.assertEqual(res.critical_path_time, 4)

    def test_rejects_cycles_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate([TaskSpec("a", 1, deps=("b",)), TaskSpec("b", 1, deps=("a",))], 2)
        with self.assertRaises(ValueError):
            simulate([TaskSpec("a", 0)], 1)
        with self.assertRaises(ValueError):
            simulate([TaskSpec("a", 1)], 0)
