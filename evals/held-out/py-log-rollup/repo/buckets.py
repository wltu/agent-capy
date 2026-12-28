def nearest_rank_percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    # BUG: off-by-one indexing
    idx = int(len(ordered) * (pct / 100.0))
    return ordered[min(idx, len(ordered) - 1)]
