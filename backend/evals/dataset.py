"""The Langfuse dataset: one item per task, created once and then reused.

Item ids are derived from the task id, so running this twice updates the same
six items rather than making six more. `create_dataset_item` upserts when it is
given an id, which is what makes that work.
"""

import logging

from evals.registry import Task, load_tasks

logger = logging.getLogger(__name__)

DATASET_NAME = "sandcastle-smoke"
DATASET_DESCRIPTION = (
    "Six small coding tasks against fixture repositories, checked by code rather "
    "than by a judge. One task's correct answer is to change nothing."
)


def item_id(task: Task) -> str:
    """Stable per task, so re-running upserts instead of duplicating."""
    return f"{DATASET_NAME}:{task.id}"


def item_payload(task: Task) -> dict:
    return {
        "id": item_id(task),
        "dataset_name": DATASET_NAME,
        "input": {"task_id": task.id, "description": task.description},
        "expected_output": task.expected_output,
        "metadata": {
            "expected_files": sorted(task.expected_files),
            "max_steps": task.max_steps,
            "runs_code": task.runs_code,
        },
    }


def upsert(client, tasks: list[Task] | None = None) -> list[str]:
    """Create the dataset if needed, then write every item. Safe to repeat."""
    tasks = tasks or load_tasks()
    try:
        client.create_dataset(name=DATASET_NAME, description=DATASET_DESCRIPTION)
    except Exception:  # noqa: BLE001 - already existing is the common case
        logger.info("dataset %s already exists", DATASET_NAME)

    written = []
    for task in tasks:
        client.create_dataset_item(**item_payload(task))
        written.append(task.id)
    return written


__all__ = ["DATASET_DESCRIPTION", "DATASET_NAME", "item_id", "item_payload", "upsert"]
