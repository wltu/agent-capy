# notes_app

A small multi-module Python CLI for managing structured engineering notes stored in JSON.

## Architecture

- `notes_app/models.py`: Data model (`Note`, `PRIORITY_WEIGHTS`, validation helpers, ISO date parsing).
- `notes_app/storage.py`: Load/save JSON store, query helpers, and migration helpers.
- `notes_app/filters.py`: Composable predicate filters (status, tags, date range, search).
- `notes_app/formatter.py`: Text, Markdown, and JSON report renderers.
- `notes_app/cli.py`: `argparse`-based CLI entrypoint (`add`, `list`, `archive`, `report`).

## Specification for `report` (Feature F001)

The `report` subcommand reads a notes JSON store (`--store <path>`) and outputs an aggregated report:

1. **Filtering (`filters.py` + `storage.py`):**
   - Exclude archived notes (`archived=True`) by default; include them when `--include-archived` is passed.
   - `--tag <tag>` may be specified multiple times; matching notes must contain **all** requested tags (case-insensitive).
   - `--since YYYY-MM-DD` includes notes with `created_date >= since` (inclusive).
   - `--until YYYY-MM-DD` includes notes with `created_date <= until` (inclusive).
   - Sort matched notes deterministically by `(-priority_weight, created_date, note_id)`.

2. **Scoring (`models.py` + `formatter.py`):**
   - Priority weights: `high = 3`, `medium = 2`, `low = 1`.
   - Report summary includes:
     - `total`: number of matched notes
     - `score`: sum of priority weights across matched notes
     - `by_priority`: counts for `high`, `medium`, `low`

3. **Output Formats (`formatter.py` + `cli.py`):**
   - `--format json`: JSON object with keys `total`, `score`, `by_priority`, and `notes` (list of note dicts in sorted order).
   - `--format markdown` (default):
     - Heading `# Notes Report`
     - Summary line `Total: <total> | Score: <score> (high=<h>, medium=<m>, low=<l>)`
     - Bullet per note: `- [<id>] (<priority>) <title> [<created_date>] #<tag1> #<tag2>` (tags sorted alphabetically; omit `#...` suffix if note has no tags).
