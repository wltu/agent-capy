import sqlite3
import unittest
from registry import Migration
from runner import ChecksumError, MigrationRunner


class MigrationEvalTests(unittest.TestCase):
    def test_numeric_ordering_and_duplicate_rejection(self):
        conn = sqlite3.connect(":memory:")
        ms = [
            Migration(10, "ten", "CREATE TABLE t10 (id INT);", "DROP TABLE t10;"),
            Migration(2, "two", "CREATE TABLE t2 (id INT);", "DROP TABLE t2;"),
            Migration(1, "one", "CREATE TABLE t1 (id INT);", "DROP TABLE t1;"),
        ]
        r = MigrationRunner(conn, ms)
        self.assertEqual(r.migrate(), [1, 2, 10])
        self.assertEqual(r.applied_versions(), [1, 2, 10])

        with self.assertRaises(ValueError):
            MigrationRunner(conn, [ms[0], Migration(10, "dup", "SELECT 1;", "SELECT 1;")])

    def test_checksum_tamper_detection_and_atomic_failure(self):
        conn = sqlite3.connect(":memory:")
        m1 = Migration(1, "users", "CREATE TABLE users (id INT);", "DROP TABLE users;")
        m2_bad = Migration(
            2,
            "broken",
            "CREATE TABLE half (id INT); INSERT INTO nonexistent VALUES (1);",
            "DROP TABLE half;",
        )
        r = MigrationRunner(conn, [m1, m2_bad])
        with self.assertRaises(sqlite3.Error):
            r.migrate()
        # m1 succeeded, m2 rolled back completely (no 'half' table!)
        self.assertEqual(r.applied_versions(), [1])
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        self.assertIn("users", tables)
        self.assertNotIn("half", tables)

        # Tampering with m1's SQL must raise ChecksumError
        m1_tampered = Migration(1, "users", "CREATE TABLE users (id INT, x INT);", "DROP TABLE users;")
        r2 = MigrationRunner(conn, [m1_tampered])
        with self.assertRaises(ChecksumError):
            r2.migrate()

    def test_rollback_reverse_order(self):
        conn = sqlite3.connect(":memory:")
        ms = [
            Migration(1, "a", "CREATE TABLE a (id INT);", "DROP TABLE a;"),
            Migration(2, "b", "CREATE TABLE b (id INT);", "DROP TABLE b;"),
            Migration(3, "c", "CREATE TABLE c (id INT);", "DROP TABLE c;"),
        ]
        r = MigrationRunner(conn, ms)
        r.migrate()
        self.assertEqual(r.rollback(2), [3, 2])
        self.assertEqual(r.applied_versions(), [1])
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        self.assertIn("a", tables)
        self.assertNotIn("b", tables)
        self.assertNotIn("c", tables)
