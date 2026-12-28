from dataclasses import dataclass
from buckets import nearest_rank_percentile
from parser import parse_line


@dataclass(frozen=True)
class BucketSummary:
    bucket_start_utc: int
    service: str
    count: int
    error_count: int
    p50: float
    p95: float
    p99: float


@dataclass(frozen=True)
class RollupReport:
    buckets: list[BucketSummary]
    malformed_lines: int


def rollup_logs(text: str, bucket_secs: int = 60) -> RollupReport:
    grouped: dict[tuple[int, str], list[tuple[float, int]]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = parse_line(line)
        b_start = (rec.epoch_secs // bucket_secs) * bucket_secs
        grouped.setdefault((b_start, rec.service), []).append((rec.latency_ms, rec.status))

    summaries = []
    for (b_start, svc), items in grouped.items():
        lats = [lat for lat, _ in items]
        errs = sum(1 for _, st in items if st >= 500)
        summaries.append(
            BucketSummary(
                bucket_start_utc=b_start,
                service=svc,
                count=len(items),
                error_count=errs,
                p50=nearest_rank_percentile(lats, 50),
                p95=nearest_rank_percentile(lats, 95),
                p99=nearest_rank_percentile(lats, 99),
            )
        )
    return RollupReport(buckets=summaries, malformed_lines=0)
