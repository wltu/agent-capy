from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    duration: int
    priority: int = 0
    deps: tuple[str, ...] = field(default_factory=tuple)


def validate_dag(tasks: list[TaskSpec]) -> dict[str, TaskSpec]:
    by_id = {t.task_id: t for t in tasks}
    for t in tasks:
        for d in t.deps:
            if d not in by_id:
                raise ValueError(f"missing dep {d}")
    return by_id
