"""CLI entrypoint for notes_app."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .filters import FilterSpec, filter_notes
from .formatter import format_plain_list, format_report_json, format_report_markdown
from .models import Note
from .storage import NoteStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="notes")
    parser.add_argument("--store", required=True, help="Path to JSON note store")
    sub = parser.add_subparsers(dest="command", required=True)

    add_p = sub.add_parser("add", help="Add a new note")
    add_p.add_argument("--id", required=True, dest="note_id")
    add_p.add_argument("--title", required=True)
    add_p.add_argument("--priority", default="medium", choices=["high", "medium", "low"])
    add_p.add_argument("--date", required=True, dest="created_date")
    add_p.add_argument("--tag", action="append", default=[], dest="tags")

    list_p = sub.add_parser("list", help="List all notes")
    list_p.add_argument("--include-archived", action="store_true")

    arch_p = sub.add_parser("archive", help="Archive a note by ID")
    arch_p.add_argument("note_id")

    # TODO(F001): Add `report` subcommand with --tag (repeatable), --since,
    # --until, --include-archived, and --format (markdown|json).
    return parser


def run_cli(argv: Optional[List[str]] = None) -> str:
    parser = build_parser()
    ns = parser.parse_args(argv)
    store = NoteStore(Path(ns.store))

    if ns.command == "add":
        note = Note(
            note_id=ns.note_id,
            title=ns.title,
            priority=ns.priority,
            created_date=ns.created_date,
            tags=ns.tags,
        )
        store.add(note)
        return f"added {note.note_id}"

    if ns.command == "list":
        notes = store.load_all()
        if not ns.include_archived:
            notes = [n for n in notes if not n.archived]
        return format_plain_list(notes)

    if ns.command == "archive":
        ok = store.archive(ns.note_id)
        return f"archived {ns.note_id}" if ok else f"not found: {ns.note_id}"

    _ = (FilterSpec, filter_notes, format_report_json, format_report_markdown)
    raise SystemExit(f"unsupported command: {ns.command}")


if __name__ == "__main__":
    print(run_cli())
