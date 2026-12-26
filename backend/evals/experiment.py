"""Running the smoke test and reporting what happened.

Langfuse is where the results are kept, not where they are counted. Its
experiment runner logs an item that crashed and carries on, so a run where
three checks blew up still returns an object that looks fine. Every task is run
exactly once, inside the experiment, and the tally is built from our own
attempts as they come back.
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

from evals.dataset import DATASET_NAME, upsert  # noqa: E402
from evals.outcomes import Outcome, QuotaExhausted  # noqa: E402
from evals.registry import Task, load_tasks  # noqa: E402
from evals.runner import Attempt, run_task  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("AGENT_MODEL", "gemini-2.5-flash")

# One at a time. The default is 50, which on a free tier would spend the whole
# quota in a burst and report six could_not_run results.
MAX_CONCURRENCY = 1

LANGFUSE_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGFUSE_BASE_URL")


def clean_langfuse_env(environ: dict[str, str]) -> dict[str, str]:
    """A copy with blank Langfuse variables removed."""
    cleaned = dict(environ)
    for name in LANGFUSE_VARS:
        if name in cleaned and not cleaned[name].strip():
            del cleaned[name]
    return cleaned


def scrub_langfuse_env() -> list[str]:
    """Delete blank Langfuse variables from the real environment.

    An unset GitHub secret arrives as an empty string rather than being absent,
    and the SDK reads the environment itself whenever `host` is None. A blank
    `LANGFUSE_BASE_URL` wins over the default and leaves `_base_url` empty, so
    every request is built against nothing and fails with "Request URL is
    missing an 'http://' or 'https://' protocol".

    Cleaning a copy is not enough: the SDK never sees the copy. Measured on
    langfuse 5.2.0, a blank LANGFUSE_HOST is harmless and a blank
    LANGFUSE_BASE_URL is not, so both go.
    """
    removed = []
    for name in LANGFUSE_VARS:
        value = os.environ.get(name)
        if value is not None and not value.strip():
            del os.environ[name]
            removed.append(name)
    return removed


def langfuse_host(environ: dict[str, str]) -> str | None:
    """The configured host, or None to let the SDK use its own default."""
    cleaned = clean_langfuse_env(environ)
    host = cleaned.get("LANGFUSE_HOST") or cleaned.get("LANGFUSE_BASE_URL")
    return host.strip() if host and host.strip() else None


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
    def harness_faults(self) -> list[Attempt]:
        """Attempts that failed because our own code did, not the agent's."""
        return [attempt for attempt in self.attempts if attempt.harness_fault]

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
        """Whether the numbers can be believed.

        A task the agent failed is a result. A check that crashed, a task with
        no result, or a run cut short is not, and the process exits non-zero so
        a broken harness is never read as a bad agent.
        """
        return not self.missing and self.aborted is None and not self.harness_faults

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
        if self.harness_faults:
            broken = ", ".join(attempt.task_id for attempt in self.harness_faults)
            lines += ["", f"harness problem, results not trustworthy: {broken}"]
        if self.aborted:
            lines += ["", f"run aborted: {self.aborted}"]
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "passed": self.count(Outcome.PASSED),
            "failed": self.count(Outcome.FAILED),
            "could_not_run": self.count(Outcome.COULD_NOT_RUN),
            "total": self.total,
            "pass_rate": self.pass_rate,
            "sound": self.sound,
            "aborted": self.aborted,
            "attempts": [attempt.as_dict() for attempt in self.attempts],
            "missing": self.missing,
        }


def _not_run(task: Task, model: str, detail: str) -> Attempt:
    """A task that never got its turn still has to appear in the counts."""
    return Attempt(
        task_id=task.id,
        model=model,
        outcome=Outcome.COULD_NOT_RUN,
        detail=detail,
    )


def _scores(attempt: Attempt) -> list[tuple[str, object, str]]:
    """(name, value, data_type) for one attempt.

    `outcome` is sent for every item, so a filtered view in Langfuse never
    silently drops the ones that could not run. `task_passed` is sent only when
    there is something to say: scoring a quota error 0 would pull the average
    down for a reason that has nothing to do with the agent.
    """
    scores: list[tuple[str, object, str]] = [
        ("outcome", attempt.outcome.value, "CATEGORICAL"),
        ("steps_used", attempt.steps_used, "NUMERIC"),
        ("tool_error_count", attempt.tool_error_count, "NUMERIC"),
        ("requests", attempt.requests, "NUMERIC"),
    ]
    if attempt.outcome is not Outcome.COULD_NOT_RUN:
        scores.append(("task_passed", 1 if attempt.passed else 0, "NUMERIC"))
    return scores


def build_task_function(report: Report, *, model: str, tracer, build_client, by_id):
    """The callable the experiment runner invokes once per dataset item.

    It runs the task, records the attempt on our own report, and hands back the
    scores for Langfuse. There is no second local pass: this is the only place
    a task is run.
    """
    from langfuse import Evaluation

    def task_fn(*, item, **_kwargs):
        task_id = _task_id_of(item)
        task = by_id.get(task_id)
        if task is None:
            report.missing.append(str(task_id))
            return {"error": f"unknown task {task_id!r}"}

        # Everything is handled here rather than around the runner. Langfuse
        # gathers the items with return_exceptions=True, so anything raised
        # from this function is logged against its item and never reaches the
        # caller: an exception escaping would abort nothing and record nothing.
        if report.aborted:
            attempt = _not_run(task, model, "not attempted: the run was stopped")
        else:
            try:
                attempt = run_task(task, model=model, tracer=tracer, build_client=build_client)
            except QuotaExhausted as exc:
                report.aborted = str(exc)
                attempt = _not_run(task, model, "the provider quota ran out")
            except Exception as exc:  # noqa: BLE001 - our bug, not a verdict
                logger.exception("task %s crashed outside the agent", task.id)
                report.aborted = report.aborted or f"{task.id} crashed: {exc}"
                attempt = _not_run(task, model, f"the harness crashed: {exc}")
                attempt.harness_fault = True

        report.attempts.append(attempt)
        return attempt.as_dict()

    def evaluator(*, output, **_kwargs):
        if not isinstance(output, dict) or "task_id" not in output:
            return []
        attempt = next(
            (a for a in report.attempts if a.task_id == output["task_id"]), None
        )
        if attempt is None:
            return []
        return [
            Evaluation(
                name=name,
                value=value,
                data_type=data_type,
                metadata={"task_id": attempt.task_id},
            )
            for name, value, data_type in _scores(attempt)
        ]

    return task_fn, evaluator


def _task_id_of(item) -> str | None:
    """The task id, whichever shape the runner hands over.

    A dataset item carries `.input`; a local item passed as `data=` arrives as
    a plain dict.
    """
    payload = getattr(item, "input", None)
    if payload is None and isinstance(item, dict):
        payload = item.get("input")
    return payload.get("task_id") if isinstance(payload, dict) else None


def run_locally(tasks: list[Task], *, model: str, tracer=None, build_client=None) -> Report:
    """Every task once, without Langfuse. Used by --no-langfuse and the tests."""
    report = Report(model=model)
    remaining = list(tasks)

    while remaining:
        task = remaining.pop(0)
        try:
            attempt = run_task(task, model=model, tracer=tracer, build_client=build_client)
        except QuotaExhausted as exc:
            # The task that hit it, and everything after it, still has to be
            # counted: a report of 0/0/0 out of 6 says nothing happened.
            report.aborted = str(exc)
            report.attempts.append(_not_run(task, model, "the provider quota ran out"))
            report.attempts.extend(
                _not_run(later, model, "not attempted: the run was stopped")
                for later in remaining
            )
            break
        except Exception as exc:  # noqa: BLE001 - a broken task is not a pass
            logger.exception("task %s crashed outside the agent", task.id)
            report.missing.append(task.id)
            report.aborted = report.aborted or f"{task.id} crashed: {exc}"
            continue
        report.attempts.append(attempt)

    return report


def run_experiment(client, tasks: list[Task], *, model: str, tracer=None, build_client=None):
    """Run the whole suite as a Langfuse experiment, one item at a time."""
    report = Report(model=model)
    by_id = {task.id: task for task in tasks}
    task_fn, evaluator = build_task_function(
        report, model=model, tracer=tracer, build_client=build_client, by_id=by_id
    )

    dataset = client.get_dataset(DATASET_NAME)
    try:
        dataset.run_experiment(
            name=DATASET_NAME,
            description=f"Sandcastle smoke evaluation on {model}",
            task=task_fn,
            evaluators=[evaluator],
            max_concurrency=MAX_CONCURRENCY,
            metadata={"model": model},
        )
    except Exception as exc:  # noqa: BLE001 - reported, never mistaken for a result
        # Not where a task's own failure arrives: the runner catches those per
        # item. This is the runner itself falling over.
        logger.exception("the experiment runner failed")
        report.aborted = report.aborted or f"the experiment runner failed: {exc}"

    attempted = {attempt.task_id for attempt in report.attempts}
    for task in tasks:
        if task.id not in attempted:
            detail = (
                "the provider quota ran out" if report.aborted else "no result was produced"
            )
            if report.aborted:
                report.attempts.append(_not_run(task, model, detail))
            else:
                report.missing.append(task.id)
    return report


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

    # Same as run_agent.py: a local run should pick up the keys in .env.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # pragma: no cover - python-dotenv is a dependency
        pass

    # Before any client is built: the SDK reads these itself.
    scrubbed = scrub_langfuse_env()
    if scrubbed:
        logger.info("ignoring blank %s", ", ".join(scrubbed))
    environ = dict(os.environ)
    tasks = load_tasks()
    client = None
    tracer = None

    if not args.no_langfuse:
        missing = [
            name
            for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
            if name not in environ
        ]
        if missing:
            print(f"error: {', '.join(missing)} is not set. Use --no-langfuse to run without it.")
            return 2

        from langfuse import Langfuse

        host = langfuse_host(environ)
        client = Langfuse(
            public_key=environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=environ["LANGFUSE_SECRET_KEY"],
            host=host,
        )
        upsert(client, tasks)
        # own_trace=False: the experiment opens a trace per item, and a seeded
        # trace id here would put the run's spans in a second one.
        tracer = build_tracer(
            public_key=environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=environ["LANGFUSE_SECRET_KEY"],
            host=host or "",
            own_trace=False,
        )

    if client is None:
        report = run_locally(tasks, model=args.model, tracer=tracer)
    else:
        report = run_experiment(client, tasks, model=args.model, tracer=tracer)

    print(report.render())

    if args.json:
        args.json.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")

    if client is not None:
        client.flush()

    return 0 if report.sound else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MODEL",
    "MAX_CONCURRENCY",
    "Report",
    "clean_langfuse_env",
    "scrub_langfuse_env",
    "langfuse_host",
    "main",
    "run_experiment",
    "run_locally",
]
