import sqlite3
import unittest
from registry import Migration
from runner import MigrationRunner


class SmokeTests(unittest.TestCase):
    def test_applies_single(self):
        conn = sqlite3.connect(":memory:")
        m1 = Migration(1, "init", "CREATE TABLE t (id INT);", "DROP TABLE t;")
        r = MigrationRunner(conn, [m1])
        self.assertEqual(r.migrate(), [1])
