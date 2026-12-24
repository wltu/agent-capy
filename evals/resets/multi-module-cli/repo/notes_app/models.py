"""Core domain models and priority/date helpers for notes_app."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List

PRIORITY_WEIGHTS: Dict[str, int] = {
    "high": 3,
    "medium": 2,
    "low": 1,
}

VALID_PRIORITIES = frozenset(PRIORITY_WEIGHTS.keys())


def parse_iso_date(raw: str) -> date:
    """Parse a strict YYYY-MM-DD date string."""
    text = raw.strip()
    if len(text) != 10:
        raise ValueError(f"invalid ISO date (expected YYYY-MM-DD): {raw!r}")
    return date.fromisoformat(text)


def normalize_tag(tag: str) -> str:
    """Normalize a tag to trimmed lowercase without leading '#'."""
    cleaned = tag.strip().lstrip("#").lower()
    if not cleaned:
        raise ValueError("tag must not be empty")
    return cleaned


@dataclass(frozen=True)
class Note:
    note_id: str
    title: str
    priority: str
    created_date: str
    tags: List[str] = field(default_factory=list)
    archived: bool = False
    body: str = ""

    def __post_init__(self) -> None:
        if not self.note_id.strip():
            raise ValueError("note_id must not be empty")
        if not self.title.strip():
            raise ValueError("title must not be empty")
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(f"unsupported priority: {self.priority!r}")
        parse_iso_date(self.created_date)

    @property
    def weight(self) -> int:
        return PRIORITY_WEIGHTS[self.priority]

    @property
    def normalized_tags(self) -> List[str]:
        return sorted({normalize_tag(t) for t in self.tags})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.note_id,
            "title": self.title,
            "priority": self.priority,
            "created_date": self.created_date,
            "tags": list(self.normalized_tags),
            "archived": self.archived,
            "body": self.body,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Note":
        return cls(
            note_id=str(data["id"]),
            title=str(data["title"]),
            priority=str(data.get("priority", "medium")).lower(),
            created_date=str(data["created_date"]),
            tags=[str(t) for t in data.get("tags", [])],
            archived=bool(data.get("archived", False)),
            body=str(data.get("body", "")),
        )
