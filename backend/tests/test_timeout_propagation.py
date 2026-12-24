"""Celery's soft time limit has to reach `run_agent_task`.

When the limit fires, Celery raises `SoftTimeLimitExceeded` inside whatever the
task is doing at that moment. It subclasses `Exception`, so every broad
`except Exception` on the way out is a place it can be caught and turned into
something else -- a tool error reported to the model, an `LLMError`, a
`FileNotFound`, a swallowed log line. The run is then recorded as whatever that
layer decided, and the only record that the worker was being stopped is lost.

Each test here fires the timeout at one such layer and asserts it comes back
out. None of them need Docker or a network: the one Gemini test uses the real
client with only the SDK call replaced.
"""

import sys
import uuid
from pathlib import Path

import pytest
from celery.exceptions import SoftTimeLimitExceeded

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.backends import DockerBackend, FileNotFound  # noqa: E402
from agent.llm import LLMClient, LLMError, LLMResponse  # noqa: E402
from agent.loop import AgentLoop  # noqa: E402
from agent.schemas import AgentStep  # noqa: E402
from agent.tools import TOOL_DEFINITIONS, Toolbox  # noqa: E402


def _timeout(*_args, **_kwargs):
    raise SoftTimeLimitExceeded()


# -- the model client -----------------------------------------------------


def test_gemini_advance_lets_the_timeout_through(monkeypatch) -> None:
    """The real client, with only the SDK call replaced.

    `advance()` wraps the request in `except Exception` to normalise provider
    errors into `LLMError`. A timeout caught there is reported to the agent as a
    failed model call, and the agent carries on into its next turn.
    """
    from agent.llm import GeminiClient

    client = GeminiClient(
        model="gemini-2.5-flash",
        system_prompt="system",
        tools=TOOL_DEFINITIONS,
        api_key="not-a-real-key",
        requests_per_minute=0,
    )
    client.start("do the thing")
    monkeypatch.setattr(client._client.models, "generate_content", _timeout)

    with pytest.raises(SoftTimeLimitExceeded):
        client.advance()


# -- the tools ------------------------------------------------------------


class TimingOutBackend:
    """A workspace whose every operation is interrupted by the time limit."""

    def run(self, command: str, timeout: int = 30):
        raise SoftTimeLimitExceeded()

    def read_file(self, path: str) -> str:
        raise SoftTimeLimitExceeded()

    def write_file(self, path: str, content: str) -> bool:
        raise SoftTimeLimitExceeded()

    def list_dir(self, path: str, recursive: bool = False) -> list[str]:
        raise SoftTimeLimitExceeded()


def test_toolbox_dispatch_lets_the_timeout_through() -> None:
    """`dispatch` turns any exception into a ToolResult the model reads as a
    failed tool. A timeout reported that way is answered with another turn."""
    toolbox = Toolbox(TimingOutBackend())

    with pytest.raises(SoftTimeLimitExceeded):
        toolbox.dispatch("read_file", {"path": "README.md"})


# -- the agent loop -------------------------------------------------------


class TimingOutClient(LLMClient):
    provider = "fake"

    def __init__(self) -> None:
        super().__init__(model="fake", system_prompt="", tools=[])

    def start(self, user_text: str) -> None:
        return None

    def advance(self) -> LLMResponse:
        raise SoftTimeLimitExceeded()

    def submit_tool_results(self, outcomes) -> None:
        return None


def test_agent_loop_run_lets_the_timeout_through(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()

    loop = AgentLoop(
        workspace=workspace,
        description="d",
        model="m",
        max_steps=3,
        client=TimingOutClient(),
    )
    with pytest.raises(SoftTimeLimitExceeded):
        loop.run()


def test_agent_loop_emit_lets_the_timeout_through(tmp_path: Path) -> None:
    """`_emit` swallows a failing step sink on purpose, so a broken listener
    cannot kill a run. The timeout is not a broken listener."""
    workspace = tmp_path / "repo"
    workspace.mkdir()

    def on_step(_step: AgentStep) -> None:
        raise SoftTimeLimitExceeded()

    loop = AgentLoop(
        workspace=workspace,
        description="d",
        model="m",
        max_steps=3,
        client=TimingOutClient(),
        on_step=on_step,
    )
    with pytest.raises(SoftTimeLimitExceeded):
        loop._emit("thought", content="anything")


# -- the sandbox backend --------------------------------------------------


class TimingOutContainer:
    """Only the one call the test exercises; the rest would not be reached."""

    id = "deadbeef"
    short_id = "deadbeef"

    def get_archive(self, path):
        raise SoftTimeLimitExceeded()


def test_docker_read_file_lets_the_timeout_through() -> None:
    """`read_file` maps any failure to FileNotFound, because the Docker SDK
    raises the same error for a missing file and a missing container. A timeout
    reported as "no such file" sends the agent looking for the wrong problem."""
    backend = DockerBackend(TimingOutContainer())

    with pytest.raises(SoftTimeLimitExceeded):
        backend.read_file("README.md")


# -- saving the diff ------------------------------------------------------


def test_save_diffs_lets_the_timeout_through(monkeypatch) -> None:
    """A missing diff must not fail an otherwise good run, so this swallows.
    A timeout here would be swallowed on the way out of a finished run."""
    import app.jobs as jobs

    monkeypatch.setattr(jobs, "collect_file_diffs_via", _timeout)

    with pytest.raises(SoftTimeLimitExceeded):
        jobs._save_diffs(uuid.uuid4(), object())


def test_a_real_missing_diff_is_still_swallowed(monkeypatch) -> None:
    """The guard must not become "re-raise everything": an ordinary failure to
    read the diff out of a container still must not fail the run."""
    import app.jobs as jobs

    def boom(_backend):
        raise RuntimeError("container already gone")

    monkeypatch.setattr(jobs, "collect_file_diffs_via", boom)

    jobs._save_diffs(uuid.uuid4(), object())  # does not raise


def test_an_ordinary_tool_failure_is_still_reported_to_the_model() -> None:
    """Same guard, from the other side: a normal exception inside a tool is
    still turned into a ToolResult rather than killing the run."""

    class BrokenBackend(TimingOutBackend):
        def read_file(self, path: str) -> str:
            raise RuntimeError("disk is unhappy")

    result = Toolbox(BrokenBackend()).dispatch("read_file", {"path": "README.md"})
    assert result.is_error
    assert "disk is unhappy" in result.text
