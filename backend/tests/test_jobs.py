"""`run_agent_task` itself, rather than the stub the API tests swap in.

Everything the task orchestrates is real here: the database, `AgentLoop`,
`StepRecorder`, the status transitions and the diff writes. Only the four things
that would reach outside the process are faked -- the model, the clone, the
sandbox and the Redis publish -- so these run in the ordinary backend CI job
with no Docker and no network.

The task commits through its own `SessionLocal`, so the rolled-back `db` fixture
cannot be used to set a run up: the task would not see it. Rows are committed
here and deleted afterwards instead.
"""

import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
from celery.exceptions import SoftTimeLimitExceeded

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.llm import LLMClient, LLMError, LLMResponse, LLMToolCall, ToolOutcome  # noqa: E402
from agent.sandbox import SandboxError  # noqa: E402
from agent.schemas import ToolResult  # noqa: E402
from agent.workspace import WorkspaceError  # noqa: E402


# -- fakes ----------------------------------------------------------------


class FakeClient(LLMClient):
    """Replays scripted turns, or raises whatever it was handed."""

    provider = "fake"

    def __init__(self, responses=None, raises: Exception | None = None) -> None:
        super().__init__(model="fake-model", system_prompt="", tools=[])
        self.responses = list(responses or [])
        self.raises = raises

    def start(self, user_text: str) -> None:
        return None

    def advance(self) -> LLMResponse:
        if self.raises is not None:
            raise self.raises
        if self.responses:
            return self.responses.pop(0)
        # Never stops asking, so max_steps is reachable.
        return LLMResponse(
            tool_calls=[LLMToolCall(id="c", name="list_files", arguments={"directory": "."})],
            stop_reason="tool_use",
        )

    def submit_tool_results(self, outcomes: list[ToolOutcome]) -> None:
        return None


class FakeBackend:
    """A workspace that answers tools without a container."""

    def run(self, command: str, timeout: int = 30):
        from agent.executors import CommandOutcome

        return CommandOutcome(command=command, exit_code=0, stdout="", stderr="", timed_out=False)

    def read_file(self, path: str) -> str:
        return "contents\n"

    def write_file(self, path: str, content: str) -> bool:
        return True

    def list_dir(self, path: str, recursive: bool = False) -> list[str]:
        return ["README.md"]


class FakeBox:
    """Stands in for the sandbox context manager's value."""

    def __init__(self, timed_out: bool = False) -> None:
        self.timed_out = timed_out
        self.limits = type("Limits", (), {"wall_clock_seconds": 300})()
        self.entered = False
        self.exited = False

    def backend(self):
        return FakeBackend()


@pytest.fixture(autouse=True)
def _task_uses_the_test_database(engine):
    """Point the app's own SessionLocal at the disposable test database.

    conftest sets DATABASE_URL, but other test modules import app code during
    collection, so `settings.database_url` -- and the engine SessionLocal is
    bound to -- are already fixed by then. Without this the task under test
    writes to whatever database the environment named, which locally is the dev
    one and in CI is an empty one.
    """
    from sqlalchemy import text

    from app.db.session import SessionLocal

    original = SessionLocal.kw["bind"]
    SessionLocal.configure(bind=engine)
    try:
        with SessionLocal() as db:
            name = db.scalar(text("SELECT current_database()"))
        assert name.startswith("sandcastle_test_"), f"refusing to run against {name!r}"
        yield
    finally:
        SessionLocal.configure(bind=original)


@pytest.fixture
def wiring(monkeypatch):
    """Replace only what would leave the process, and record what happened.

    Returns a dict the test can read afterwards: which sandboxes were entered
    and exited, which temp roots were created, and every status event that would
    have gone to Redis.
    """
    import agent.loop as loop_module
    import app.jobs as jobs

    state: dict = {
        "boxes": [],
        "roots": [],
        "statuses": [],
        "steps": [],
        "clone_calls": 0,
        "client": FakeClient(),
        "box": FakeBox(),
        "clone_error": None,
        "sandbox_error": None,
        "diffs": [("README.md", "diff --git a/README.md b/README.md\n+hello\n")],
    }

    # The model. Patched at build_client so AgentLoop itself stays real.
    monkeypatch.setattr(loop_module, "build_client", lambda **_kw: state["client"])

    def fake_clone(repo_url: str, dest: Path):
        state["clone_calls"] += 1
        if state["clone_error"] is not None:
            raise state["clone_error"]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "README.md").write_text("# Demo\n", encoding="utf-8")
        return dest

    monkeypatch.setattr(jobs, "clone_repo", fake_clone)
    monkeypatch.setattr(jobs, "prepare_git_identity", lambda _backend: None)

    @contextmanager
    def fake_sandbox(run_id, source=None, **_kw):
        if state["sandbox_error"] is not None:
            raise state["sandbox_error"]
        box = state["box"]
        box.entered = True
        state["boxes"].append(box)
        try:
            yield box
        finally:
            box.exited = True

    monkeypatch.setattr(jobs, "sandbox_for", fake_sandbox)

    def fake_diffs(_backend):
        from agent.workspace import FileDiff

        return [FileDiff(file_path=p, diff_text=t) for p, t in state["diffs"]]

    monkeypatch.setattr(jobs, "collect_file_diffs_via", fake_diffs)

    # Redis. Captured rather than published.
    monkeypatch.setattr(
        jobs, "publish_status", lambda rid, status, **kw: state["statuses"].append((status, kw))
    )
    monkeypatch.setattr(jobs, "publish_step", lambda rid, step: state["steps"].append(step))

    # Watch the temp workspace so cleanup can be asserted on every path.
    real_mkdtemp = jobs.tempfile.mkdtemp

    def watched_mkdtemp(*args, **kwargs):
        made = real_mkdtemp(*args, **kwargs)
        state["roots"].append(Path(made))
        return made

    monkeypatch.setattr(jobs.tempfile, "mkdtemp", watched_mkdtemp)
    return state


@pytest.fixture
def queued_run(engine):
    """A committed task + run, visible to the task's own session. Cleaned up after."""
    from app.db.session import SessionLocal
    from app.models import Run, RunStatus, Task, User

    ids: dict = {}
    with SessionLocal() as db:
        user = User(email=f"jobs-{uuid.uuid4().hex[:8]}@example.com", hashed_password="x")
        db.add(user)
        db.flush()
        task = Task(user_id=user.id, repo_url="https://example.com/r.git", description="do it")
        db.add(task)
        db.flush()
        run = Run(task_id=task.id, status=RunStatus.QUEUED, agent_model="fake-model", max_steps=3)
        db.add(run)
        db.commit()
        ids = {"run_id": str(run.id), "task_id": task.id, "user_id": user.id}

    yield ids

    with SessionLocal() as db:
        db.execute(
            __import__("sqlalchemy").text("DELETE FROM users WHERE id = :uid"),
            {"uid": ids["user_id"]},
        )
        db.commit()


def load(run_id: str):
    """Re-read a run the way anything outside the task would."""
    from app.db.session import SessionLocal
    from app.models import Run

    with SessionLocal() as db:
        run = db.get(Run, uuid.UUID(run_id))
        db.refresh(run)
        return {
            "status": run.status,
            "stop_reason": run.stop_reason,
            "error_message": run.error_message,
            "started_at": run.started_at,
            "completed_at": run.completed_at,
            "steps": len(run.steps),
            "diffs": len(run.diffs),
        }


# -- the suspected bug ----------------------------------------------------


def test_a_task_timeout_inside_the_agent_is_recorded_as_task_timeout(
    wiring, queued_run
) -> None:
    """Celery's soft limit fires inside the model call.

    `jobs.py` has an `except SoftTimeLimitExceeded` that sets stop_reason
    "task_timeout". This asserts the run actually ends up with it.
    """
    from app.jobs import run_agent_task

    wiring["client"] = FakeClient(raises=SoftTimeLimitExceeded())

    run_agent_task(queued_run["run_id"])

    from app.models import RunStatus

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert saved["stop_reason"] == "task_timeout"
    assert "time limit" in (saved["error_message"] or "")


# -- success --------------------------------------------------------------


def test_a_successful_run_is_recorded_whole(wiring, queued_run) -> None:
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["client"] = FakeClient([LLMResponse(text=["all done"], stop_reason="end_turn")])

    result = run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.COMPLETED
    assert saved["stop_reason"] == "end_turn"
    assert saved["error_message"] is None
    assert saved["started_at"] is not None
    assert saved["completed_at"] is not None
    assert saved["completed_at"] >= saved["started_at"]
    assert saved["steps"] >= 1
    assert saved["diffs"] == 1
    assert result["status"] == "completed"

    # running first, then the terminal status: a client watching the socket
    # must not see the end before the beginning.
    assert [s for s, _ in wiring["statuses"]] == ["running", "completed"]


def test_steps_are_published_as_they_are_committed(wiring, queued_run) -> None:
    from app.jobs import run_agent_task

    wiring["client"] = FakeClient(
        [
            LLMResponse(
                tool_calls=[LLMToolCall(id="c1", name="list_files", arguments={"directory": "."})],
                stop_reason="tool_use",
            ),
            LLMResponse(text=["done"], stop_reason="end_turn"),
        ]
    )

    run_agent_task(queued_run["run_id"])

    assert wiring["steps"], "no steps reached the publisher"
    # Every published step must already be in the database: a subscriber that
    # reacts by re-reading the run has to find it there.
    assert load(queued_run["run_id"])["steps"] == len(wiring["steps"])


# -- the ways a run ends badly --------------------------------------------


def test_the_step_limit_completes_with_max_steps(wiring, queued_run) -> None:
    """Running out of turns is not an error, and must not be stored as one."""
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["client"] = FakeClient()  # never stops asking for a tool

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.COMPLETED
    assert saved["stop_reason"] == "max_steps"
    assert saved["error_message"] is None


def test_an_llm_error_fails_the_run(wiring, queued_run) -> None:
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["client"] = FakeClient(raises=LLMError("the provider is down"))

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert saved["stop_reason"] == "error"
    assert "provider is down" in saved["error_message"]


def test_a_clone_failure_fails_the_run_before_any_sandbox(wiring, queued_run) -> None:
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["clone_error"] = WorkspaceError("repository not found")

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert "repository not found" in saved["error_message"]
    assert wiring["boxes"] == [], "a sandbox was started for a repo that never cloned"


def test_a_sandbox_that_will_not_start_fails_the_run(wiring, queued_run) -> None:
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["sandbox_error"] = SandboxError("no such image")

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert "Sandbox failure" in saved["error_message"]
    assert "no such image" in saved["error_message"]


def test_the_watchdog_overrides_whatever_the_agent_said(wiring, queued_run) -> None:
    """The container was killed underneath the agent, so its own account of
    how it finished is less true than the timeout."""
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["client"] = FakeClient([LLMResponse(text=["all done"], stop_reason="end_turn")])
    wiring["box"] = FakeBox(timed_out=True)

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert saved["stop_reason"] == "sandbox_timeout"
    assert "wall-clock" in saved["error_message"]
    # Diffs are read out of the container; a killed one has nothing to give.
    assert saved["diffs"] == 0


# -- the status fence -----------------------------------------------------


@pytest.mark.parametrize("status_name", ["RUNNING", "COMPLETED", "FAILED"])
def test_a_run_that_is_not_queued_is_left_alone(wiring, queued_run, status_name) -> None:
    """Guards a duplicate delivery from re-running finished work."""
    from app.db.session import SessionLocal
    from app.jobs import run_agent_task
    from app.models import Run, RunStatus

    with SessionLocal() as db:
        run = db.get(Run, uuid.UUID(queued_run["run_id"]))
        run.status = getattr(RunStatus, status_name)
        run.error_message = "set beforehand"
        db.commit()

    result = run_agent_task(queued_run["run_id"])

    assert result["status"] == status_name.lower()
    saved = load(queued_run["run_id"])
    assert saved["status"] is getattr(RunStatus, status_name)
    assert saved["error_message"] == "set beforehand"
    assert saved["steps"] == 0
    assert wiring["clone_calls"] == 0, "work started for a run that was not queued"
    assert wiring["statuses"] == [], "a skipped run published a status change"


def test_a_missing_run_id_is_reported_not_raised(wiring) -> None:
    from app.jobs import run_agent_task

    result = run_agent_task(str(uuid.uuid4()))

    assert result["status"] == "missing"
    assert wiring["clone_calls"] == 0


# -- cleanup --------------------------------------------------------------


def test_the_sandbox_and_workspace_are_released_on_success(wiring, queued_run) -> None:
    from app.jobs import run_agent_task

    wiring["client"] = FakeClient([LLMResponse(text=["done"], stop_reason="end_turn")])

    run_agent_task(queued_run["run_id"])

    assert wiring["boxes"] and all(b.exited for b in wiring["boxes"])
    assert wiring["roots"], "no workspace was created"
    assert all(not root.exists() for root in wiring["roots"])


def test_the_sandbox_and_workspace_are_released_on_failure(wiring, queued_run) -> None:
    """The failure path is where a leak would actually happen."""
    from app.jobs import run_agent_task

    wiring["client"] = FakeClient(raises=LLMError("boom"))

    run_agent_task(queued_run["run_id"])

    assert wiring["boxes"] and all(b.exited for b in wiring["boxes"])
    assert all(not root.exists() for root in wiring["roots"])


def test_the_workspace_is_removed_even_when_the_clone_fails(wiring, queued_run) -> None:
    from app.jobs import run_agent_task

    wiring["clone_error"] = WorkspaceError("nope")

    run_agent_task(queued_run["run_id"])

    assert wiring["roots"], "no workspace was created"
    assert all(not root.exists() for root in wiring["roots"])


# -- claiming the run -----------------------------------------------------


def test_claiming_a_queued_run_succeeds_once(queued_run) -> None:
    from datetime import UTC, datetime

    from app.db.session import SessionLocal
    from app.jobs import _claim_queued
    from app.models import RunStatus

    run_uuid = uuid.UUID(queued_run["run_id"])
    with SessionLocal() as db:
        assert _claim_queued(db, run_uuid, datetime.now(UTC)) is True
        # Second attempt on a row that is no longer queued.
        assert _claim_queued(db, run_uuid, datetime.now(UTC)) is False

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.RUNNING
    assert saved["started_at"] is not None


def test_two_workers_racing_for_one_run_produce_exactly_one_winner(queued_run) -> None:
    """The reason the claim is a conditional UPDATE rather than a check.

    Both sessions reach the statement together. Under READ COMMITTED the loser
    blocks on the row lock, then re-evaluates its WHERE against the committed
    row and matches nothing -- which is the whole point: a check-then-set would
    have let both through, because both would have read `queued` first.
    """
    import threading
    from datetime import UTC, datetime

    from app.db.session import SessionLocal
    from app.jobs import _claim_queued

    run_uuid = uuid.UUID(queued_run["run_id"])
    at_the_line = threading.Barrier(2, timeout=20)
    outcomes: list[bool] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            with SessionLocal() as db:
                at_the_line.wait()
                claimed = _claim_queued(db, run_uuid, datetime.now(UTC))
            with lock:
                outcomes.append(claimed)
        except BaseException as exc:  # noqa: BLE001 - reported from the main thread
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=40)
        assert not thread.is_alive(), "a claim deadlocked"

    assert not errors, f"a worker raised: {errors}"
    assert sorted(outcomes) == [False, True], f"expected one winner, got {outcomes}"


def test_the_loser_reports_the_status_the_winner_set(wiring, queued_run) -> None:
    """`run_agent_task` on a run another worker already claimed does no work."""
    from datetime import UTC, datetime

    from app.db.session import SessionLocal
    from app.jobs import _claim_queued, run_agent_task

    run_uuid = uuid.UUID(queued_run["run_id"])
    with SessionLocal() as db:
        assert _claim_queued(db, run_uuid, datetime.now(UTC)) is True

    result = run_agent_task(queued_run["run_id"])

    assert result["status"] == "running"
    assert wiring["clone_calls"] == 0, "work started for a run another worker holds"
    assert wiring["statuses"] == [], "a skipped run published a status change"


def test_a_timeout_starting_the_sandbox_is_recorded_as_task_timeout(
    wiring, queued_run
) -> None:
    """The limit can fire while Docker is still starting the container, before
    the agent exists to report anything."""
    from app.jobs import run_agent_task
    from app.models import RunStatus

    wiring["sandbox_error"] = SoftTimeLimitExceeded()

    run_agent_task(queued_run["run_id"])

    saved = load(queued_run["run_id"])
    assert saved["status"] is RunStatus.FAILED
    assert saved["stop_reason"] == "task_timeout"
    assert "time limit" in (saved["error_message"] or "")
    # The workspace is still released: the finally clause runs on this path too.
    assert all(not root.exists() for root in wiring["roots"])
