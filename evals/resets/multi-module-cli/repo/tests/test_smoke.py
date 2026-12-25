import tempfile
import unittest
from pathlib import Path

from notes_app.cli import run_cli


class SmokeTests(unittest.TestCase):
    def test_add_list_and_archive_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = str(Path(tmp) / "notes.json")
            out = run_cli(
                [
                    "--store",
                    store,
                    "add",
                    "--id",
                    "N1",
                    "--title",
                    "Setup CI",
                    "--priority",
                    "high",
                    "--date",
                    "2026-10-01",
                    "--tag",
                    "ops",
                ]
            )
            self.assertEqual(out, "added N1")
            listed = run_cli(["--store", store, "list"])
            self.assertIn("N1 (high) Setup CI", listed)
            arch = run_cli(["--store", store, "archive", "N1"])
            self.assertEqual(arch, "archived N1")
            self.assertEqual(run_cli(["--store", store, "list"]), "(no notes)")


if __name__ == "__main__":
    unittest.main()
