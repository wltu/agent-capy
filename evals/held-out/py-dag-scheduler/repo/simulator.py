from dataclasses import dataclass
from graph import TaskSpec, validate_dag
from planner import compute_critical_path


@dataclass
class ScheduleResult:
    assignments: dict[str, tuple[int, int]]
    makespan: int
    critical_path_time: int


def simulate(tasks: list[TaskSpec], max_workers: int) -> ScheduleResult:
    by_id = validate_dag(tasks)
    # BUG: runs everything sequentially ignoring max_workers and priority
    t_now = 0
    assignments: dict[str, tuple[int, int]] = {}
    for spec in tasks:
        assignments[spec.task_id] = (t_now, t_now + spec.duration)
        t_now += spec.duration
    return ScheduleResult(assignments, t_now, compute_critical_path(by_id))
