"""Loading the task definitions off disk.

A task is a fixture directory (what the agent starts from), a description
(what it is asked to do), and a check (how we decide it worked). The check
lives beside the task definition and never beside the fixture, which is what
keeps it out of the agent's reach.
"""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

EVALS_ROOT = Path(__file__).resolve().parent
FIXTURES_ROOT = EVALS_ROOT / "fixtures"
TASKS_ROOT = EVALS_ROOT / "tasks"


@dataclass(slots=True)
class Task:
    id: str
    description: str
    expected_output: str
    expected_files: set[str]
    max_steps: int
    fixture: Path
    directory: Path
    solved: Callable[[dict[str, str]], str | None]
    verify_tests: Path | None

    @property
    def runs_code(self) -> bool:
        """Whether deciding this task means executing what the agent wrote."""
        return self.verify_tests is not None


def _load_check(path: Path, task_id: str) -> Callable[[dict[str, str]], str | None]:
    spec = importlib.util.spec_from_file_location(f"evals.check.{task_id}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the check for {task_id}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solved = getattr(module, "solved", None)
    if solved is None:
        raise RuntimeError(f"{path} does not define solved()")
    return solved


def load_task(task_id: str) -> Task:
    directory = TASKS_ROOT / task_id
    definition = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    tests = directory / "verify"
    return Task(
        id=task_id,
        description=definition["description"],
        expected_output=definition["expected_output"],
        expected_files=set(definition["expected_files"]),
        max_steps=int(definition.get("max_steps", 8)),
        fixture=FIXTURES_ROOT / task_id,
        directory=directory,
        solved=_load_check(directory / "check.py", task_id),
        verify_tests=tests if tests.is_dir() else None,
    )


def load_tasks() -> list[Task]:
    """Every task, in a stable order so runs line up against each other."""
    ids = sorted(path.name for path in TASKS_ROOT.iterdir() if (path / "task.json").is_file())
    return [load_task(task_id) for task_id in ids]


__all__ = ["EVALS_ROOT", "FIXTURES_ROOT", "TASKS_ROOT", "Task", "load_task", "load_tasks"]
