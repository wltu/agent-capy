"""JSON-backed note storage and basic CRUD operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from .models import Note


class NoteStore:
    """Manages reading and writing notes in a JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load_all(self) -> List[Note]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"expected JSON list in {self.path}")
        return [Note.from_dict(item) for item in raw]

    def save_all(self, notes: List[Note]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [note.to_dict() for note in notes]
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def add(self, note: Note) -> Note:
        notes = self.load_all()
        if any(existing.note_id == note.note_id for existing in notes):
            raise ValueError(f"duplicate note id: {note.note_id}")
        notes.append(note)
        self.save_all(notes)
        return note

    def find(self, note_id: str) -> Optional[Note]:
        for note in self.load_all():
            if note.note_id == note_id:
                return note
        return None

    def archive(self, note_id: str) -> bool:
        notes = self.load_all()
        updated: List[Note] = []
        changed = False
        for note in notes:
            if note.note_id == note_id and not note.archived:
                updated.append(
                    Note(
                        note_id=note.note_id,
                        title=note.title,
                        priority=note.priority,
                        created_date=note.created_date,
                        tags=note.tags,
                        archived=True,
                        body=note.body,
                    )
                )
                changed = True
            else:
                updated.append(note)
        if changed:
            self.save_all(updated)
        return changed
