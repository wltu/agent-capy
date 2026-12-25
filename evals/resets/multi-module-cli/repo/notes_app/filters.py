"""Composable filtering and sorting predicates for notes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .models import Note, normalize_tag, parse_iso_date


@dataclass(frozen=True)
class FilterSpec:
    tags: Sequence[str] = ()
    since: Optional[str] = None
    until: Optional[str] = None
    include_archived: bool = False


def filter_notes(notes: Iterable[Note], spec: FilterSpec) -> List[Note]:
    """Filter and sort notes according to `spec`.

    TODO(F001): Implement archived exclusion, repeatable case-insensitive AND
    tag filtering, inclusive --since/--until ISO date bounds, and deterministic
    sorting by (-weight, created_date, note_id).
    """
    _ = (normalize_tag, parse_iso_date)
    return list(notes)
