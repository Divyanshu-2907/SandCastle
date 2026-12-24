"""Running the smoke test and reporting what happened.

Langfuse is where the results are kept, not where they are counted. Its
experiment runner logs an item that crashed and carries on, so a run where
three checks blew up still returns an object that looks fine. The tally here is
computed from our own attempts, every task is accounted for, and a missing or
crashed result makes the process exit non-zero rather than quietly shrinking
the denominator.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.tracing import build_tracer  # noqa: E402

from evals.dataset import DATASET_NAME, item_id, upsert  # noqa: E402
from evals.outcomes import Outcome, QuotaExhausted  # noqa: E402
from evals.registry import Task, load_tasks  # noqa: E402
from evals.runner import Attempt, run_task  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("AGENT_MODEL", "gemini-2.5-flash")


@dataclass(slots=True)
class Report:
    model: str
    attempts: list[Attempt] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    aborted: str | None = None

    def count(self, outcome: Outcome) -> int:
        return sum(1 for attempt in self.attempts if attempt.outcome is outcome)

    @property
    def total(self) -> int:
        return len(self.attempts) + len(self.missing)

    @property
    def ran(self) -> int:
        """Attempts that produced a verdict about the agent."""
        return self.count(Outcome.PASSED) + self.count(Outcome.FAILED)

    @property
    def pass_rate(self) -> float | None:
        """Over what actually ran. None when nothing did.

        Deliberately not over all six: a quota error is not evidence about the
        agent, and dividing by the full count would make the suite look worse
        the more often it is run.
        """
        return None if self.ran == 0 else self.count(Outcome.PASSED) / self.ran

    @property
    def sound(self) -> bool:
        return not self.missing and self.aborted is None

    def render(self) -> str:
        lines = [
            f"model: {self.model}",
            f"dataset: {DATASET_NAME}",
            "",
            f"passed        {self.count(Outcome.PASSED)} / {self.total}",
            f"failed        {self.count(Outcome.FAILED)} / {self.total}",
            f"could_not_run {self.count(Outcome.COULD_NOT_RUN)} / {self.total}",
        ]
        if self.pass_rate is not None:
            lines.append(f"pass rate     {self.pass_rate:.0%} of the {self.ran} that ran")
        else:
            lines.append("pass rate     n/a (nothing ran)")
        lines.append("")
        for attempt in self.attempts:
            mark = {
                Outcome.PASSED: "pass",
                Outcome.FAILED: "FAIL",
                Outcome.COULD_NOT_RUN: "----",
            }[attempt.outcome]
            lines.append(f"  {mark}  {attempt.task_id:<20} {attempt.detail}")
            for reason in attempt.reasons:
                lines.append(f"          - {reason}")
        for task_id in self.missing:
            lines.append(f"  ????  {task_id:<20} no result was produced")
        if self.aborted:
            lines += ["", f"run aborted: {self.aborted}"]
        return "\n".join(lines)


def run(tasks: list[Task], *, model: str, tracer=None, build_client=None) -> Report:
    """Every task once, stopping early only when the provider is out of quota."""
    report = Report(model=model)
    remaining = list(tasks)

    while remaining:
        task = remaining.pop(0)
        try:
            attempt = run_task(task, model=model, tracer=tracer, build_client=build_client)
        except QuotaExhausted as exc:
            report.aborted = str(exc)
            report.missing.extend(item.id for item in [task, *remaining])
            break
        except Exception as exc:  # noqa: BLE001 - one broken task is not a pass
            logger.exception("task %s crashed outside the agent", task.id)
            report.missing.append(task.id)
            report.aborted = report.aborted or f"{task.id} crashed: {exc}"
            continue
        report.attempts.append(attempt)

    return report


def _task_function(model: str, tracer, build_client):
    """The callable Langfuse's experiment runner invokes per dataset item."""
    by_id = {task.id: task for task in load_tasks()}

    def task_fn(*, item, **_kwargs):
        task_id = (item.input or {}).get("task_id")
        task = by_id[task_id]
        attempt = run_task(task, model=model, tracer=tracer, build_client=build_client)
        return attempt.as_dict()

    return task_fn


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Run the Sandcastle smoke evaluation.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--json", type=Path, default=None, help="Write the report as JSON.")
    parser.add_argument(
        "--no-langfuse",
        action="store_true",
        help="Run the tasks and report locally without touching Langfuse.",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks()
    client = None
    tracer = None

    if not args.no_langfuse:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            host=os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or None,
        )
        upsert(client, tasks)
        # own_trace=False: the experiment opens a trace per item, and a seeded
        # trace id here would put the run's spans in a second one.
        tracer = build_tracer(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            host=os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "",
            own_trace=False,
        )

    report = run(tasks, model=args.model, tracer=tracer)
    print(report.render())

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "model": report.model,
                    "passed": report.count(Outcome.PASSED),
                    "failed": report.count(Outcome.FAILED),
                    "could_not_run": report.count(Outcome.COULD_NOT_RUN),
                    "total": report.total,
                    "pass_rate": report.pass_rate,
                    "sound": report.sound,
                    "aborted": report.aborted,
                    "attempts": [attempt.as_dict() for attempt in report.attempts],
                    "missing": report.missing,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if client is not None:
        client.flush()

    # Non-zero when the run cannot be trusted: a crashed check or a task with
    # no result at all. A task the agent simply failed is a result, not an
    # error, and there is no pass threshold yet.
    return 0 if report.sound else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_MODEL", "Report", "main", "run"]
