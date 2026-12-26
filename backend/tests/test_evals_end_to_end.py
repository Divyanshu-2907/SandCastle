"""The whole harness, driven by a scripted model and a fake Langfuse.

Nothing here reaches a provider or the network. The sandbox is a directory on
disk, the model replays fixed turns, and the Langfuse client records instead of
sending. What is exercised is the wiring: that each task runs exactly once
inside the experiment, that the counts always add up to six, that a crashed
check cannot exit zero, and that running out of quota still reports six
results rather than nothing at all.
"""

import io
import shutil
import sys
import tarfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.llm import LLMClient, LLMResponse, LLMToolCall, ToolOutcome  # noqa: E402

from evals.outcomes import Outcome, QuotaExhausted  # noqa: E402
from evals.registry import load_task, load_tasks  # noqa: E402
from evals.variants import apply_variant  # noqa: E402

TASK_IDS = [task.id for task in load_tasks()]


# -- a sandbox that is only a directory -----------------------------------


class FakeBackend:
    """Enough of WorkspaceBackend for the loop; writes land on disk."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, command: str, timeout: int = 30):
        from agent.executors import CommandOutcome

        return CommandOutcome(command=command, exit_code=0, stdout="", stderr="", timed_out=False)

    def read_file(self, path: str) -> str:
        return (self.root / path).read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> bool:
        target = self.root / path
        existed = target.is_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return existed

    def list_dir(self, path: str, recursive: bool = False) -> list[str]:
        return [child.name for child in (self.root / path).iterdir()]


class FakeContainer:
    """Hands the workspace back as a tar, the way get_archive does."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get_archive(self, path: str):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            archive.add(self.root, arcname="workspace")
        return [buffer.getvalue()], {}


class FakeBox:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.container = FakeContainer(root)
        self.timed_out = False
        self.limits = type("Limits", (), {"wall_clock_seconds": 300})()

    def backend(self) -> FakeBackend:
        return FakeBackend(self.root)


@pytest.fixture
def fake_sandbox(monkeypatch, tmp_path):
    """No containers: the workspace is a directory and the tests always pass."""
    import evals.runner as runner

    @contextmanager
    def fake_sandbox_for(run_id, source=None, **_kwargs):
        root = tmp_path / f"box-{uuid.uuid4().hex[:8]}"
        if source is not None:
            shutil.copytree(source, root)
        else:
            root.mkdir()
        yield FakeBox(root)

    monkeypatch.setattr(runner, "sandbox_for", fake_sandbox_for)
    monkeypatch.setattr(runner, "prepare_git_identity", lambda _backend: None)
    monkeypatch.setattr(runner, "initialise_repo", lambda _backend: None)
    monkeypatch.setattr(runner, "run_hidden_tests", lambda task, **_kw: True)


# -- a model that writes the known-good answer ----------------------------


def _solution_files(task_id: str, tmp_path: Path) -> dict[str, str]:
    """The files the `solution` variant changes, as the agent would write them."""
    from evals.checks import as_text, compare, snapshot

    task = load_task(task_id)
    staging = tmp_path / f"sol-{task_id}-{uuid.uuid4().hex[:6]}"
    solved = apply_variant(task, "solution", staging)
    diff = compare(snapshot(task.fixture), snapshot(solved))
    texts = as_text(snapshot(solved))
    return {name: texts[name] for name in [*diff.added, *diff.modified]}


class ScriptedSolver(LLMClient):
    """Writes the solution on its first turn, then says it is done."""

    provider = "scripted"

    def __init__(self, *, task_id: str, solve: bool, tmp_path: Path) -> None:
        super().__init__(model="scripted", system_prompt="", tools=[])
        self.task_id = task_id
        self.solve = solve
        self.tmp_path = tmp_path
        self.turn = 0

    def start(self, user_text: str) -> None:
        return None

    def advance(self) -> LLMResponse:
        self.turn += 1
        if self.turn == 1 and self.solve:
            calls = [
                LLMToolCall(
                    id=f"c{index}",
                    name="write_file",
                    arguments={"path": name, "content": text},
                )
                for index, (name, text) in enumerate(
                    _solution_files(self.task_id, self.tmp_path).items()
                )
            ]
            if calls:
                return LLMResponse(tool_calls=calls, stop_reason="tool_use")
        return LLMResponse(text=["done"], stop_reason="end_turn")

    def submit_tool_results(self, outcomes: list[ToolOutcome]) -> None:
        return None


# -- a Langfuse that records instead of sending ---------------------------


class FakeItem:
    def __init__(self, task_id: str) -> None:
        self.id = f"sandcastle-smoke:{task_id}"
        self.input = {"task_id": task_id, "description": task_id}


class FakeDataset:
    def __init__(self, recorder: "FakeLangfuse") -> None:
        self.recorder = recorder

    def run_experiment(self, *, name, task, evaluators, max_concurrency, **kwargs):
        self.recorder.experiments.append(
            {"name": name, "max_concurrency": max_concurrency, "metadata": kwargs.get("metadata")}
        )
        for item in [FakeItem(task_id) for task_id in TASK_IDS]:
            output = task(item=item)
            for evaluator in evaluators:
                for evaluation in evaluator(output=output, item=item):
                    self.recorder.scores.append(
                        (item.input["task_id"], evaluation.name, evaluation.value)
                    )
        return {"ok": True}


class FakeLangfuse:
    def __init__(self) -> None:
        self.experiments: list[dict] = []
        self.scores: list[tuple[str, str, object]] = []
        self.flushed = False

    def get_dataset(self, name: str) -> FakeDataset:
        return FakeDataset(self)

    def flush(self) -> None:
        self.flushed = True


def run_suite(tmp_path: Path, monkeypatch, *, fails: set[str] | None = None):
    """The full experiment, with every task solved except those in `fails`."""
    import evals.experiment as experiment

    fails = fails or set()
    seen: dict[str, str] = {}
    real_run_task = experiment.run_task

    def tracked(task, **kwargs):
        seen["task_id"] = task.id
        kwargs["build_client"] = lambda **_kw: ScriptedSolver(
            task_id=task.id, solve=task.id not in fails, tmp_path=tmp_path
        )
        return real_run_task(task, **kwargs)

    monkeypatch.setattr(experiment, "run_task", tracked)

    client = FakeLangfuse()
    report = experiment.run_experiment(client, load_tasks(), model="scripted")
    return report, client


# -- the four cases -------------------------------------------------------


def test_every_task_passes(fake_sandbox, tmp_path, monkeypatch) -> None:
    report, client = run_suite(tmp_path, monkeypatch)
    print("\n" + report.render())

    assert report.count(Outcome.PASSED) == 6, report.render()
    assert report.total == 6
    assert report.pass_rate == 1.0
    assert report.sound

    # One experiment, one item at a time, each task run exactly once.
    assert len(client.experiments) == 1
    assert client.experiments[0]["max_concurrency"] == 1
    assert client.experiments[0]["metadata"] == {"model": "scripted"}
    assert sorted(a.task_id for a in report.attempts) == sorted(TASK_IDS)

    # outcome for every item; task_passed only where there is a verdict.
    outcomes = [score for score in client.scores if score[1] == "outcome"]
    assert len(outcomes) == 6
    assert {score[2] for score in outcomes} == {"passed"}
    assert len([score for score in client.scores if score[1] == "task_passed"]) == 6


def test_one_task_fails(fake_sandbox, tmp_path, monkeypatch) -> None:
    report, client = run_suite(tmp_path, monkeypatch, fails={"add-gitignore"})
    print("\n" + report.render())

    assert report.count(Outcome.PASSED) == 5
    assert report.count(Outcome.FAILED) == 1
    assert report.total == 6
    assert report.pass_rate == pytest.approx(5 / 6)
    assert report.sound, "a task the agent failed is a result, not a harness problem"

    failed = next(a for a in report.attempts if a.outcome is Outcome.FAILED)
    assert failed.task_id == "add-gitignore"
    assert ("add-gitignore", "task_passed", 0) in client.scores


def test_a_crashed_check_cannot_exit_zero(fake_sandbox, tmp_path, monkeypatch) -> None:
    def exploding_check(**_kwargs):
        raise RuntimeError("the check is broken")

    monkeypatch.setattr("evals.checks.run_check", exploding_check)
    report, client = run_suite(tmp_path, monkeypatch)
    print("\n" + report.render())

    assert report.count(Outcome.COULD_NOT_RUN) == 6
    assert report.total == 6
    assert report.pass_rate is None
    assert not report.sound, "a crashed check must make the run exit non-zero"
    assert len(report.harness_faults) == 6
    assert "harness problem" in report.render()

    # Still recorded as outcomes, and still no task_passed to average.
    assert len([s for s in client.scores if s[1] == "outcome"]) == 6
    assert [s for s in client.scores if s[1] == "task_passed"] == []


def test_running_out_of_quota_still_reports_six(fake_sandbox, tmp_path, monkeypatch) -> None:
    """It used to print 0 / 0 / 0 out of 6, which says nothing happened."""
    import evals.experiment as experiment

    real_run_task = experiment.run_task
    calls = {"n": 0}

    def quota_after_two(task, **kwargs):
        calls["n"] += 1
        if calls["n"] > 2:
            raise QuotaExhausted("the provider is still refusing after every retry")
        kwargs["build_client"] = lambda **_kw: ScriptedSolver(
            task_id=task.id, solve=True, tmp_path=tmp_path
        )
        return real_run_task(task, **kwargs)

    monkeypatch.setattr(experiment, "run_task", quota_after_two)

    client = FakeLangfuse()
    report = experiment.run_experiment(client, load_tasks(), model="scripted")
    print("\n" + report.render())

    assert report.total == 6, report.render()
    assert report.count(Outcome.PASSED) == 2
    assert report.count(Outcome.COULD_NOT_RUN) == 4
    assert not report.sound, "an aborted run must exit non-zero"
    assert "aborted" in report.render()


def _scripted_main(monkeypatch, tmp_path, *, solve: bool):
    """main(--no-langfuse) with the scripted model wired in.

    Without this `main` would build a real client and call Gemini.
    """
    import evals.experiment as experiment

    real_run_task = experiment.run_task

    def scripted(task, **kwargs):
        kwargs["build_client"] = lambda **_kw: ScriptedSolver(
            task_id=task.id, solve=solve, tmp_path=tmp_path
        )
        return real_run_task(task, **kwargs)

    monkeypatch.setattr(experiment, "run_task", scripted)
    return experiment.main(["--no-langfuse", "--model", "scripted"])


def test_main_exits_non_zero_when_the_harness_breaks(
    fake_sandbox, tmp_path, monkeypatch, capsys
) -> None:
    """The exit code is what CI reads."""

    def exploding_check(**_kwargs):
        raise RuntimeError("the check is broken")

    monkeypatch.setattr("evals.checks.run_check", exploding_check)
    code = _scripted_main(monkeypatch, tmp_path, solve=True)

    out = capsys.readouterr().out
    print(out)
    assert "could_not_run 6 / 6" in out, out
    assert code == 1


def test_main_exits_zero_when_the_agent_merely_fails(
    fake_sandbox, tmp_path, monkeypatch, capsys
) -> None:
    """A failing agent is a result; only a broken harness is an error.

    An agent that changes nothing still passes already-correct, which is the
    task that exists to catch the opposite habit.
    """
    code = _scripted_main(monkeypatch, tmp_path, solve=False)

    out = capsys.readouterr().out
    print(out)
    assert "passed        1 / 6" in out, out
    assert "failed        5 / 6" in out, out
    assert code == 0, "the agent failing is not a harness error"


# -- the environment ------------------------------------------------------


def test_blank_langfuse_variables_are_dropped() -> None:
    """An unset GitHub secret arrives as "", and host="" breaks the SDK's URLs."""
    from evals.experiment import clean_langfuse_env, langfuse_host

    environ = {
        "LANGFUSE_PUBLIC_KEY": "pk",
        "LANGFUSE_SECRET_KEY": "sk",
        "LANGFUSE_HOST": "",
        "LANGFUSE_BASE_URL": "   ",
        "OTHER": "kept",
    }
    cleaned = clean_langfuse_env(environ)

    assert "LANGFUSE_HOST" not in cleaned
    assert "LANGFUSE_BASE_URL" not in cleaned
    assert cleaned["OTHER"] == "kept"
    assert langfuse_host(environ) is None


def test_a_configured_host_is_kept() -> None:
    from evals.experiment import langfuse_host

    assert langfuse_host({"LANGFUSE_HOST": "https://self.hosted:3000"}) == "https://self.hosted:3000"
    assert langfuse_host({"LANGFUSE_BASE_URL": "https://cloud.langfuse.com"}) == (
        "https://cloud.langfuse.com"
    )


def test_a_blank_host_still_produces_a_usable_client() -> None:
    """What the cleaning actually buys, measured rather than assumed.

    langfuse 5.2.0 already falls back to its default host when given "", so a
    blank LANGFUSE_HOST is not the breakage it looks like. Dropping it is kept
    because it costs nothing and does not rely on that fallback staying, but
    the test asserts the behaviour that is real rather than one that is not.
    """
    from langfuse import Langfuse

    from evals.experiment import langfuse_host

    cleaned = Langfuse(
        public_key="pk-lf-x",
        secret_key="sk-lf-y",
        host=langfuse_host({"LANGFUSE_HOST": ""}),
    )
    assert cleaned._base_url.startswith("http"), cleaned._base_url
    assert cleaned.api._client_wrapper.get_base_url().startswith("http")


def test_a_blank_key_is_treated_as_missing(monkeypatch, capsys) -> None:
    """The part that does matter.

    An unset GitHub secret arrives as "", and passing that as a public key
    would build a client that authenticates as nobody and fails per request.
    """
    import evals.experiment as experiment

    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
        monkeypatch.setenv(name, "")

    code = experiment.main(["--model", "scripted"])
    out = capsys.readouterr().out

    assert code == 2
    assert "LANGFUSE_PUBLIC_KEY" in out
    assert "--no-langfuse" in out
