from scanner import parse_csv


def load_records(text: str, delimiter: str = ",") -> list[dict[str, str]]:
    rows = parse_csv(text, delimiter=delimiter)
    if not rows:
        return []
    headers = rows[0]
    return [dict(zip(headers, row)) for row in rows[1:]]
