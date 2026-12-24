"""Formatting helpers for text, Markdown, and JSON reports."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from .models import Note


def format_plain_list(notes: Sequence[Note]) -> str:
    if not notes:
        return "(no notes)"
    lines = []
    for n in notes:
        status = " [archived]" if n.archived else ""
        lines.append(f"{n.note_id} ({n.priority}) {n.title}{status}")
    return "\n".join(lines)


def build_report_data(notes: Sequence[Note]) -> Dict[str, Any]:
    """Build structured summary dictionary for a list of matched notes.

    TODO(F001): Return {total, score, by_priority: {high, medium, low}, notes: [...]}.
    """
    return {
        "total": len(notes),
        "score": 0,
        "by_priority": {"high": 0, "medium": 0, "low": 0},
        "notes": [n.to_dict() for n in notes],
    }


def format_report_json(notes: Sequence[Note]) -> str:
    return json.dumps(build_report_data(notes), indent=2)


def format_report_markdown(notes: Sequence[Note]) -> str:
    """Render Markdown report matching README.md specification.

    TODO(F001): Render heading, summary line, and formatted note bullets.
    """
    _ = notes
    return "# Notes Report\n(not implemented)\n"
