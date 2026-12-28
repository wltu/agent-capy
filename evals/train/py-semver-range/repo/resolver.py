from ranges import satisfies
from version import Version


def select_highest(raw_versions: list[str], expr: str) -> Version | None:
    parsed = [Version.parse(v) for v in raw_versions]
    matches = [v for v in parsed if satisfies(v, expr)]
    return max(matches) if matches else None
