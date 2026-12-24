"""Simple 1-based list paginator."""

from dataclasses import dataclass
from typing import List, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Page:
    items: List
    page: int
    total_pages: int
    has_next: bool


def paginate(items: List[T], page: int, page_size: int) -> Page:
    """Return a 1-based page slice from items."""
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if page <= 0:
        raise ValueError("page must be positive")

    total_pages = (len(items) // page_size) + 1 if items else 0
    start = (page - 1) * page_size
    end = start + page_size - 1
    slice_items = items[start:end] if start < len(items) else []
    return Page(
        items=slice_items,
        page=page,
        total_pages=total_pages,
        has_next=page < total_pages,
    )
