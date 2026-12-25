import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class HiddenTaskTrackerEval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "tasks.json")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "tasks.py", "--db", self.db, *args],
            capture_output=True,
            text=True,
        )

    def test_full_six_feature_workflow(self):
        # F001 + F003 + F005: add tasks with priorities and due dates
        r1 = self.run_cli("add", "Buy milk, eggs", "--priority", "low", "--due", "2026-06-01")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        r2 = self.run_cli("add", "Ship release", "--priority", "high", "--due", "2026-06-15")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        r3 = self.run_cli("add", "Write docs", "--due", "2026-06-05")
        self.assertEqual(r3.returncode, 0, r3.stderr)

        # Invalid due date must fail
        bad_due = self.run_cli("add", "Bad date", "--due", "2026-99-99")
        self.assertNotEqual(bad_due.returncode, 0)

        # F003: priority ordering (high -> med -> low)
        listed = self.run_cli("list")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        pos_high = listed.stdout.find("Ship release")
        pos_med = listed.stdout.find("Write docs")
        pos_low = listed.stdout.find("Buy milk, eggs")
        self.assertTrue(0 <= pos_high < pos_med < pos_low, listed.stdout)

        # F002: done, reopen, unknown id
        self.assertEqual(self.run_cli("done", "3").returncode, 0)
        done_only = self.run_cli("list", "--status", "done")
        self.assertIn("Write docs", done_only.stdout)
        self.assertNotIn("Ship release", done_only.stdout)
        self.assertEqual(self.run_cli("reopen", "3").returncode, 0)
        self.assertNotEqual(self.run_cli("done", "999").returncode, 0)

        # F004: tags (case-normalized & idempotent)
        self.assertEqual(self.run_cli("tag", "2", "Release").returncode, 0)
        self.assertEqual(self.run_cli("tag", "2", "release").returncode, 0)
        by_tag = self.run_cli("list", "--tag", "release")
        self.assertEqual(by_tag.returncode, 0, by_tag.stderr)
        self.assertIn("Ship release", by_tag.stdout)
        self.assertNotIn("Write docs", by_tag.stdout)

        # F005: overdue (strictly before date, open only)
        self.assertEqual(self.run_cli("done", "1").returncode, 0)
        overdue = self.run_cli("list", "--overdue", "2026-06-10")
        self.assertEqual(overdue.returncode, 0, overdue.stderr)
        self.assertIn("Write docs", overdue.stdout)
        self.assertNotIn("Buy milk, eggs", overdue.stdout)  # done
        self.assertNotIn("Ship release", overdue.stdout)  # due after 2026-06-10

        # F006: export json + csv (proper quoting) + stats
        exp_json = self.run_cli("export", "--format", "json")
        self.assertEqual(exp_json.returncode, 0, exp_json.stderr)
        parsed = json.loads(exp_json.stdout)
        self.assertEqual(len(parsed), 3)

        exp_csv = self.run_cli("export", "--format", "csv")
        self.assertEqual(exp_csv.returncode, 0, exp_csv.stderr)
        rows = list(csv.DictReader(io.StringIO(exp_csv.stdout)))
        self.assertEqual(len(rows), 3)
        self.assertTrue(any("Buy milk, eggs" in str(r.values()) for r in rows), rows)

        stats = self.run_cli("stats")
        self.assertEqual(stats.returncode, 0, stats.stderr)
        self.assertIn("3", stats.stdout)


if __name__ == "__main__":
    unittest.main()
