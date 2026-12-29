from graph import TaskSpec


def compute_critical_path(by_id: dict[str, TaskSpec]) -> int:
    # BUG: just returns max single task duration
    return max((t.duration for t in by_id.values()), default=0)
