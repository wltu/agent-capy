import json
import tempfile
import unittest
from pathlib import Path

from notes_app.cli import run_cli
from notes_app.models import Note
from notes_app.storage import NoteStore


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store_path = Path(self.tmp.name) / "notes.json"
        store = NoteStore(self.store_path)
        store.save_all(
            [
                Note("N1", "Fix parser", "high", "2026-10-05", ["Core", "bug"]),
                Note("N2", "Write docs", "low", "2026-10-02", ["docs"]),
                Note("N3", "Add cache", "medium", "2026-10-10", ["core", "perf"]),
                Note("N4", "Old incident", "high", "2026-09-20", ["core", "bug"], archived=True),
                Note("N5", "Core cleanup", "high", "2026-10-01", ["core"]),
            ]
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_report_markdown_filters_tags_dates_and_sorts(self) -> None:
        out = run_cli(
            [
                "--store",
                str(self.store_path),
                "report",
                "--tag",
                "core",
                "--since",
                "2026-10-01",
                "--until",
                "2026-10-10",
            ]
        )
        lines = [line for line in out.strip().splitlines() if line.strip()]
        self.assertEqual(lines[0], "# Notes Report")
        self.assertEqual(lines[1], "Total: 3 | Score: 8 (high=2, medium=1, low=0)")
        self.assertEqual(lines[2], "- [N5] (high) Core cleanup [2026-10-01] #core")
        self.assertEqual(lines[3], "- [N1] (high) Fix parser [2026-10-05] #bug #core")
        self.assertEqual(lines[4], "- [N3] (medium) Add cache [2026-10-10] #core #perf")

    def test_report_json_and_include_archived_and_multi_tag_and(self) -> None:
        raw = run_cli(
            [
                "--store",
                str(self.store_path),
                "report",
                "--tag",
                "CORE",
                "--tag",
                "bug",
                "--include-archived",
                "--format",
                "json",
            ]
        )
        data = json.loads(raw)
        self.assertEqual(data["total"], 2)
        self.assertEqual(data["score"], 6)
        self.assertEqual(data["by_priority"], {"high": 2, "medium": 0, "low": 0})
        self.assertEqual([n["id"] for n in data["notes"]], ["N4", "N1"])


if __name__ == "__main__":
    unittest.main()
