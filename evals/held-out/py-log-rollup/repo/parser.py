from dataclasses import dataclass
from datetime import datetime, timezone
import json


@dataclass(frozen=True)
class LogRecord:
    epoch_secs: int
    service: str
    latency_ms: float
    status: int


def parse_line(line: str) -> LogRecord:
    obj = json.loads(line)
    # BUG: strips timezone offset instead of converting to UTC!
    ts_raw = obj["ts"].rstrip("Z")
    dt = datetime.fromisoformat(ts_raw).replace(tzinfo=timezone.utc)
    return LogRecord(
        epoch_secs=int(dt.timestamp()),
        service=str(obj["service"]),
        latency_ms=float(obj["latency_ms"]),
        status=int(obj["status"]),
    )
