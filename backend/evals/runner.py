"""Running one task: drive the agent, take the workspace, decide what happened.

Calls `AgentLoop` and `sandbox_for` directly rather than going through
`run_agent.py`. The CLI passes no tracer, so a run through it would be
invisible in Langfuse, and it prints to stdout before the JSON. Each sandbox
gets a fresh UUID, so two tasks can never collide on a container name.
"""

import logging
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from agent.loop import AgentLoop
from agent.sandbox import SandboxError, sandbox_for
from agent.tracing import Tracer
from agent.workspace import prepare_git_identity

from evals.checks import CheckResult, snapshot
from evals.outcomes import CallRecord, Outcome, QuotaExhausted, RecordingClient, classify
from evals.registry import Task
from evals.sandbox_io import copy_workspace_out, stage_for_verification

logger = logging.getLogger(__name__)

# The system prompt tells the agent it is working in a git checkout, and the
# guardrails exempt git from the network rules on that basis. A fixture copied
# in as loose files is not one, so `git status` and `git diff` fail for a
# reason that has nothing to do with the task. Fixtures are stored without a
# .git directory -- nesting repositories inside this one causes more trouble
# than it saves -- so one is made here instead.
INIT_COMMANDS = (
    "git init --quiet",
    "git add -A",
    "git commit --quiet -m 'fixture' --allow-empty",
)

# Long enough for a small task, short enough that a looping agent is noticed.
VERIFY_TIMEOUT_SECONDS = 120

# Returned when the check itself could not produce a verdict. Distinct from a
# failed check: this one is our bug, and the run is not trustworthy.
CHECK_CRASHED = object()


@dataclass(slots=True)
class Attempt:
    """Everything one run of one task produced."""

    task_id: str
    model: str
    outcome: Outcome
    detail: str
    stop_reason: str = ""
    error: str | None = None
    steps_used: int = 0
    tool_error_count: int = 0
    requests: int = 0
    changed_files: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    # True when the verdict is missing because our own code failed -- a check
    # that raised, or hidden tests that could not be run -- rather than because
    # the provider did. The run's numbers cannot be trusted either way, but
    # only this one is our bug, and it has to make the process exit non-zero.
    harness_fault: bool = False

    @property
    def passed(self) -> bool:
        return self.outcome is Outcome.PASSED

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "outcome": self.outcome.value,
            "detail": self.detail,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "steps_used": self.steps_used,
            "tool_error_count": self.tool_error_count,
            "requests": self.requests,
            "changed_files": self.changed_files,
            "reasons": self.reasons,
            "harness_fault": self.harness_fault,
        }


def initialise_repo(backend) -> None:
    """Make the seeded workspace a git repository with one commit.

    The identity is configured between `git init` and the commit, not before:
    `prepare_git_identity` writes repo-local config, and there is no repository
    to write it into until init has run. The production path never notices,
    because there the workspace arrives as a clone that already has one.
    """
    init, *rest = INIT_COMMANDS
    _run_or_raise(backend, init)
    prepare_git_identity(backend)
    for command in rest:
        _run_or_raise(backend, command)


def _run_or_raise(backend, command: str) -> None:
    outcome = backend.run(command, timeout=60)
    if outcome.exit_code != 0:
        raise SandboxError(
            f"could not prepare the fixture repository ({command}): "
            f"{(outcome.stderr or outcome.stdout).strip()}"
        )


def run_task(
    task: Task,
    *,
    model: str,
    tracer: Tracer | None = None,
    build_client=None,
) -> Attempt:
    """One attempt at one task, start to finish.

    `build_client` exists for the tests: they hand in a scripted model so the
    whole path can be exercised without a provider.
    """
    root = Path(tempfile.mkdtemp(prefix=f"eval-{task.id}-"))
    record = CallRecord()
    try:
        return _attempt(task, model=model, tracer=tracer, build_client=build_client,
                        root=root, record=record)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _attempt(task, *, model, tracer, build_client, root, record) -> Attempt:
    before = snapshot(task.fixture)
    run_id = uuid.uuid4()

    client = None
    if build_client is not None:
        client = RecordingClient(build_client(model=model))
        record = client.record

    try:
        with sandbox_for(run_id, source=task.fixture) as box:
            backend = box.backend()
            initialise_repo(backend)

            loop = AgentLoop(
                workspace=None,
                description=task.description,
                repo_url=f"fixture:{task.id}",
                model=model,
                max_steps=task.max_steps,
                backend=backend,
                run_id=str(run_id),
                tracer=tracer,
                client=client,
            )
            if client is None:
                # AgentLoop built its own client; wrap it so the statuses are
                # still recorded, which is what the classification reads.
                loop.client = RecordingClient(loop.client)
                record = loop.client.record

            result = loop.run()
            # Before teardown: the volume goes when the container does.
            workspace = copy_workspace_out(box.container, root / "out")
            timed_out = box.timed_out
            time_limit = getattr(box.limits, "wall_clock_seconds", None)
    except SandboxError as exc:
        outcome, detail = classify(
            stop_reason="error", error=str(exc), record=record,
            check_passed=None, sandbox_failed=True,
        )
        return Attempt(task_id=task.id, model=model, outcome=outcome, detail=detail,
                       error=str(exc), requests=record.requests)

    stop_reason = "sandbox_timeout" if timed_out else result.stop_reason
    check = _check(task, before=before, workspace=workspace, root=root, model=model)
    broken = check is CHECK_CRASHED
    if broken:
        check = None

    outcome, detail = classify(
        stop_reason=stop_reason,
        error=result.error,
        record=record,
        check_passed=None if check is None else check.passed,
        time_limit_seconds=time_limit,
    )
    _raise_if_out_of_quota(record, outcome)

    return Attempt(
        task_id=task.id,
        model=model,
        outcome=outcome,
        detail=detail,
        stop_reason=stop_reason,
        error=result.error,
        steps_used=result.step_count,
        tool_error_count=sum(
            1 for step in result.steps if (step.tool_output or {}).get("error")
        ),
        requests=record.requests,
        changed_files=[] if check is None else check.changed,
        reasons=[] if check is None else check.reasons,
        harness_fault=broken,
    )


def _raise_if_out_of_quota(record: CallRecord, outcome: Outcome) -> None:
    """Abort the whole experiment rather than burn the rest of it.

    Every retry is already spent by the time this is reached: `_retry` makes up
    to MAX_RETRIES attempts per turn. A turn that still came back 429 means the
    quota is gone, and on a daily quota every remaining task would only record
    another could_not_run.
    """
    if outcome is Outcome.COULD_NOT_RUN and record.final_status == 429:
        raise QuotaExhausted("the provider is still refusing after every retry; stopping the run")


def _check(task: Task, *, before, workspace: Path, root: Path, model: str) -> CheckResult | None:
    """The files the agent left, judged. None when the check could not run."""
    from evals.checks import run_check

    try:
        after = snapshot(workspace)
        result = run_check(
            before=before,
            after=after,
            expected_files=task.expected_files,
            solved=task.solved,
        )
    except Exception:  # noqa: BLE001 - reported as could_not_run, never as a failure
        logger.exception("the check for %s crashed", task.id)
        return CHECK_CRASHED

    if not result.passed or not task.runs_code:
        return result

    # The task is only done if the code still works, and finding that out means
    # executing what the agent wrote -- which happens in a second sandbox, never
    # on this machine.
    verdict = run_hidden_tests(task, workspace=workspace, root=root)
    if verdict is None:
        return CHECK_CRASHED
    if verdict is not True:
        return CheckResult.no([verdict], result.changed)
    return result


def run_hidden_tests(task: Task, *, workspace: Path, root: Path) -> bool | str | None:
    """Execute the task's hidden tests against the agent's result.

    A fresh sandbox, with its own UUID and no network, seeded with the agent's
    workspace plus the tests. The agent never saw these files and this container
    is not the one it worked in. True when they pass, a reason when they fail,
    None when they could not be run at all.
    """
    staged = stage_for_verification(workspace, task.verify_tests, root / "staging")
    try:
        with sandbox_for(uuid.uuid4(), source=staged) as box:
            # python3, not python: the sandbox image installs Debian's
            # python3 package, which provides no unversioned `python`.
            outcome = box.backend().run(
                "python3 -m pytest _evaltests -q", timeout=VERIFY_TIMEOUT_SECONDS
            )
    except SandboxError:
        logger.exception("could not run the hidden tests for %s", task.id)
        return None

    if outcome.timed_out:
        return "the hidden tests did not finish"
    if outcome.exit_code == 0:
        return True
    tail = (outcome.stdout or outcome.stderr or "").strip().splitlines()
    return "hidden tests failed: " + (tail[-1] if tail else "no output")


__all__ = ["VERIFY_TIMEOUT_SECONDS", "Attempt", "run_hidden_tests", "run_task"]
