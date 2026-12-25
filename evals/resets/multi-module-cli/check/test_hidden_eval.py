import json
import tempfile
import unittest
from pathlib import Path

from notes_app.cli import run_cli
from notes_app.models import Note
from notes_app.storage import NoteStore


class HiddenEvalTests(unittest.TestCase):
    def test_empty_match_and_tagless_markdown_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "notes.json"
            NoteStore(store_path).save_all(
                [
                    Note("B1", "Plain note", "low", "2026-11-01", []),
                    Note("A1", "Same priority earlier", "low", "2026-11-01", []),
                ]
            )
            md = run_cli(["--store", str(store_path), "report", "--format", "markdown"])
            lines = [line for line in md.strip().splitlines() if line.strip()]
            self.assertEqual(lines[1], "Total: 2 | Score: 2 (high=0, medium=0, low=2)")
            # Tie on weight & date breaks by note_id ascending, and no trailing space when tagless.
            self.assertEqual(lines[2], "- [A1] (low) Same priority earlier [2026-11-01]")
            self.assertEqual(lines[3], "- [B1] (low) Plain note [2026-11-01]")

            empty_json = json.loads(
                run_cli(
                    [
                        "--store",
                        str(store_path),
                        "report",
                        "--tag",
                        "nonexistent",
                        "--format",
                        "json",
                    ]
                )
            )
            self.assertEqual(empty_json["total"], 0)
            self.assertEqual(empty_json["score"], 0)
            self.assertEqual(empty_json["notes"], [])


if __name__ == "__main__":
    unittest.main()
