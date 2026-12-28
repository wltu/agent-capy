def parse_csv(text: str, delimiter: str = ",") -> list[list[str]]:
    if not text:
        return []
    rows: list[list[str]] = []
    for line in text.splitlines():
        rows.append(line.split(delimiter))
    return rows
