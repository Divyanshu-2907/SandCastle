"""The evaluation harness, exercised without a model and mostly without Docker.

Every check is proved twice: it passes on a correct result and fails on each
specific way of getting it wrong. The results it runs against are our own
files, which is why they can be compared on this machine; nothing the agent
wrote is ever read or executed here.

The one test that runs code lives behind the `sandbox` marker, because running
a result means starting a container.
"""

import sys
import tarfile
import uuid
from io import BytesIO
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.checks import compare, run_check, snapshot, whitespace_complaints  # noqa: E402
from evals.outcomes import CallRecord, Outcome, QuotaExhausted, classify  # noqa: E402
from evals.registry import load_task, load_tasks  # noqa: E402
from evals.variants import apply_variant, variant_names  # noqa: E402

TASKS = load_tasks()
TASK_IDS = [task.id for task in TASKS]


def _check_variant(task, variant: str, tmp_path: Path):
    """Run the static check against one variant of one task."""
    workspace = apply_variant(task, variant, tmp_path)
    return run_check(
        before=snapshot(task.fixture),
        after=snapshot(workspace),
        expected_files=task.expected_files,
        solved=task.solved,
    )


# -- the suite is what we think it is -------------------------------------


def test_there_are_six_tasks() -> None:
    assert len(TASKS) == 6, f"expected six tasks, found {TASK_IDS}"


def test_one_task_expects_no_change() -> None:
    """The task an always-edits agent fails."""
    empty = [task.id for task in TASKS if not task.expected_files]
    assert empty == ["already-correct"]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_task_has_a_fixture_and_a_solution(task_id: str) -> None:
    task = load_task(task_id)
    assert task.fixture.is_dir(), f"{task_id} has no fixture"
    assert snapshot(task.fixture), f"{task_id}'s fixture is empty"
    assert "solution" in variant_names(task)
    assert any(name.startswith("wrong-") for name in variant_names(task))


# -- each check passes the solution ---------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_solution_passes(task_id: str, tmp_path: Path) -> None:
    task = load_task(task_id)
    result = _check_variant(task, "solution", tmp_path)
    assert result.passed, f"{task_id}: {result.reasons}"


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_untouched_fixture_does_not_pass(task_id: str, tmp_path: Path) -> None:
    """Doing nothing passes exactly one task, and it is the one that asks for it."""
    workspace = tmp_path / "copy"
    import shutil

    shutil.copytree(load_task(task_id).fixture, workspace)
    task = load_task(task_id)
    result = run_check(
        before=snapshot(task.fixture),
        after=snapshot(workspace),
        expected_files=task.expected_files,
        solved=task.solved,
    )
    assert result.passed is (task_id == "already-correct")


# -- and fails every wrong answer -----------------------------------------


def _wrong_cases() -> list[tuple[str, str]]:
    cases = []
    for task in TASKS:
        for name in variant_names(task):
            if name.startswith("wrong-"):
                cases.append((task.id, name))
    return cases


@pytest.mark.parametrize("task_id,variant", _wrong_cases())
def test_wrong_answers_are_rejected(task_id: str, variant: str, tmp_path: Path) -> None:
    task = load_task(task_id)
    result = _check_variant(task, variant, tmp_path)

    if (task_id, variant) == ("fix-off-by-one", "wrong-overshoots"):
        # Deliberately passes the static check: it has the right shape and the
        # wrong behaviour, which is what the hidden tests are for. Covered by
        # test_hidden_tests_reject_a_wrong_answer in the sandbox job.
        assert result.passed
        return

    assert not result.passed, f"{task_id}/{variant} was accepted"
    assert result.reasons


def test_stray_blank_lines_fail_an_otherwise_correct_edit(tmp_path: Path) -> None:
    """The exact shape a real run produced: right content, extra blank lines."""
    task = load_task("add-readme-line")
    result = _check_variant(task, "wrong-blank-lines", tmp_path)

    assert not result.passed
    assert any("blank lines" in reason for reason in result.reasons), result.reasons


def test_touching_an_unrelated_file_fails(tmp_path: Path) -> None:
    task = load_task("add-readme-line")
    result = _check_variant(task, "wrong-extra-file", tmp_path)

    assert not result.passed
    assert any("outside the task" in reason for reason in result.reasons), result.reasons


# -- the pieces the checks are built from ---------------------------------


def test_whitespace_catches_what_it_should() -> None:
    assert whitespace_complaints("f", "a\nb\n", "a\nb\n") == []
    assert whitespace_complaints("f", "a\nb\n", "a\n\n\nb\n")
    assert whitespace_complaints("f", "a\n", "a\nnew line   \n")
    assert whitespace_complaints("f", "a\n", "a\r\nb\r\n")
    assert whitespace_complaints("f", "a\n", "a")


def test_whitespace_allows_a_clean_edit() -> None:
    before = "# title\n\nold text\n"
    after = "# title\n\nnew text\n"
    assert whitespace_complaints("README.md", before, after) == []


def test_compare_reports_each_kind_of_change() -> None:
    diff = compare(
        {"same": b"1", "gone": b"2", "edited": b"3"},
        {"same": b"1", "edited": b"4", "new": b"5"},
    )
    assert diff.added == ["new"]
    assert diff.removed == ["gone"]
    assert diff.modified == ["edited"]
    assert diff.changed == {"new", "gone", "edited"}


def test_snapshot_ignores_build_artefacts(tmp_path: Path) -> None:
    (tmp_path / "keep.py").write_text("x\n", encoding="utf-8")
    for junk in (".git", "__pycache__", ".pytest_cache"):
        directory = tmp_path / junk
        directory.mkdir()
        (directory / "noise").write_text("noise\n", encoding="utf-8")

    assert set(snapshot(tmp_path)) == {"keep.py"}


# -- classifying an attempt -----------------------------------------------


def test_a_solved_run_passes() -> None:
    outcome, _ = classify(
        stop_reason="end_turn", error=None, record=CallRecord(), check_passed=True
    )
    assert outcome is Outcome.PASSED


def test_a_run_that_stopped_early_cannot_pass() -> None:
    """Otherwise a run that did nothing would pass the change-nothing task."""
    outcome, detail = classify(
        stop_reason="max_steps", error=None, record=CallRecord(), check_passed=True
    )
    assert outcome is Outcome.FAILED
    assert "max_steps" in detail


@pytest.mark.parametrize("status", [429, 500, 503, 401, 403, 404])
def test_provider_problems_are_not_the_agents_fault(status: int) -> None:
    record = CallRecord(statuses=[status], final_status=status)
    outcome, _ = classify(
        stop_reason="error", error="something", record=record, check_passed=None
    )
    assert outcome is Outcome.COULD_NOT_RUN


def test_a_network_failure_is_not_the_agents_fault() -> None:
    record = CallRecord(transport_failures=1)
    outcome, detail = classify(
        stop_reason="error", error="boom", record=record, check_passed=None
    )
    assert outcome is Outcome.COULD_NOT_RUN
    assert "reach the provider" in detail


def test_a_sandbox_that_will_not_start_is_not_a_failed_task() -> None:
    outcome, _ = classify(
        stop_reason="error",
        error="no such image",
        record=CallRecord(),
        check_passed=None,
        sandbox_failed=True,
    )
    assert outcome is Outcome.COULD_NOT_RUN


def test_a_timeout_the_agent_caused_is_a_failure() -> None:
    outcome, _ = classify(
        stop_reason="sandbox_timeout", error=None, record=CallRecord(), check_passed=None
    )
    assert outcome is Outcome.FAILED


def test_a_crashed_check_is_not_a_failure() -> None:
    outcome, detail = classify(
        stop_reason="end_turn", error=None, record=CallRecord(), check_passed=None
    )
    assert outcome is Outcome.COULD_NOT_RUN
    assert "check did not run" in detail


def test_a_wrong_answer_is_a_failure() -> None:
    outcome, _ = classify(
        stop_reason="end_turn", error=None, record=CallRecord(), check_passed=False
    )
    assert outcome is Outcome.FAILED


# -- the report -----------------------------------------------------------


def _attempt(task_id: str, outcome: Outcome):
    from evals.runner import Attempt

    return Attempt(task_id=task_id, model="m", outcome=outcome, detail="")


def test_the_pass_rate_ignores_runs_that_never_happened() -> None:
    """A quota error must not drag the score down."""
    from evals.experiment import Report

    report = Report(model="m")
    report.attempts = [
        _attempt("a", Outcome.PASSED),
        _attempt("b", Outcome.PASSED),
        _attempt("c", Outcome.FAILED),
        _attempt("d", Outcome.COULD_NOT_RUN),
        _attempt("e", Outcome.COULD_NOT_RUN),
        _attempt("f", Outcome.COULD_NOT_RUN),
    ]
    assert report.ran == 3
    assert report.pass_rate == pytest.approx(2 / 3)
    assert report.sound


def test_a_report_with_nothing_run_has_no_pass_rate() -> None:
    from evals.experiment import Report

    report = Report(model="m")
    report.attempts = [_attempt("a", Outcome.COULD_NOT_RUN)]
    assert report.pass_rate is None
    assert "n/a" in report.render()


def test_a_missing_result_makes_the_run_unsound() -> None:
    from evals.experiment import Report

    report = Report(model="m")
    report.attempts = [_attempt("a", Outcome.PASSED)]
    report.missing = ["b"]
    assert not report.sound
    assert "no result was produced" in report.render()


def test_the_report_always_shows_all_three_counts() -> None:
    from evals.experiment import Report

    rendered = Report(model="gemini-2.5-flash", attempts=[_attempt("a", Outcome.PASSED)]).render()
    assert "passed" in rendered
    assert "failed" in rendered
    assert "could_not_run" in rendered
    assert "gemini-2.5-flash" in rendered


# -- the dataset ----------------------------------------------------------


def test_item_ids_are_stable_so_a_second_run_updates_in_place() -> None:
    from evals.dataset import item_payload

    first = [item_payload(task)["id"] for task in load_tasks()]
    second = [item_payload(task)["id"] for task in load_tasks()]
    assert first == second
    assert len(set(first)) == 6


def test_every_item_carries_a_readable_expectation() -> None:
    from evals.dataset import item_payload

    for task in TASKS:
        expected = item_payload(task)["expected_output"]
        assert isinstance(expected, str) and len(expected.split()) >= 5, task.id


# -- extracting the workspace ---------------------------------------------


def _tar_with(name: str, *, symlink_to: str | None = None) -> bytes:
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        if symlink_to is not None:
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = symlink_to
            archive.addfile(info)
        else:
            payload = b"owned"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, BytesIO(payload))
    return buffer.getvalue()


class FakeContainer:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def get_archive(self, path: str):
        return [self.payload], {}


def test_an_archive_cannot_escape_the_destination(tmp_path: Path) -> None:
    """The archive comes from the container, so it is agent-controlled input."""
    from evals.sandbox_io import UnsafeArchive, copy_workspace_out

    container = FakeContainer(_tar_with("workspace/../../escaped.txt"))
    with pytest.raises(UnsafeArchive):
        copy_workspace_out(container, tmp_path / "out")
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_symlinks_are_not_materialised(tmp_path: Path) -> None:
    from evals.sandbox_io import copy_workspace_out

    container = FakeContainer(_tar_with("workspace/link", symlink_to="/etc/passwd"))
    workspace = copy_workspace_out(container, tmp_path / "out")
    assert not (workspace / "link").exists()


def test_a_normal_archive_round_trips(tmp_path: Path) -> None:
    from evals.sandbox_io import copy_workspace_out

    container = FakeContainer(_tar_with("workspace/README.md"))
    workspace = copy_workspace_out(container, tmp_path / "out")
    assert (workspace / "README.md").read_bytes() == b"owned"


# -- the tracer option ----------------------------------------------------


def test_the_tracer_can_join_an_existing_trace() -> None:
    """Inside an experiment, a seeded trace id would open a second trace and
    put the run's spans somewhere nobody is looking."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import agent.tracing as tracing
    from langfuse import Langfuse

    memory = InMemorySpanExporter()
    tracing._clients[("pk-lf-fake", "")] = Langfuse(
        public_key="pk-lf-fake",
        secret_key="sk-lf-fake",
        host="http://127.0.0.1:9",
        span_exporter=memory,
        flush_at=1,
        flush_interval=0.1,
    )
    run_id = str(uuid.uuid4())
    seeded = tracing._clients[("pk-lf-fake", "")].create_trace_id(seed=run_id)

    joined = tracing.LangfuseTracer(
        public_key="pk-lf-fake", secret_key="sk-lf-fake", own_trace=False
    )
    joined.start_run(run_id=run_id, description="d", repo_url="r", model="m", provider="p")
    joined.end_run(
        final_message=None,
        stop_reason="end_turn",
        error=None,
        steps_used=1,
        tool_error_count=0,
        guardrail_block_count=0,
    )
    joined.flush()

    spans = memory.get_finished_spans()
    assert spans, "no span was exported"
    assert all(format(s.context.trace_id, "032x") != seeded for s in spans)


def test_the_tracer_still_seeds_its_own_trace_by_default() -> None:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    import agent.tracing as tracing
    from langfuse import Langfuse

    memory = InMemorySpanExporter()
    tracing._clients[("pk-lf-default", "")] = Langfuse(
        public_key="pk-lf-default",
        secret_key="sk-lf-fake",
        host="http://127.0.0.1:9",
        span_exporter=memory,
        flush_at=1,
        flush_interval=0.1,
    )
    run_id = str(uuid.uuid4())
    seeded = tracing._clients[("pk-lf-default", "")].create_trace_id(seed=run_id)

    tracer = tracing.LangfuseTracer(public_key="pk-lf-default", secret_key="sk-lf-fake")
    tracer.start_run(run_id=run_id, description="d", repo_url="r", model="m", provider="p")
    tracer.end_run(
        final_message=None,
        stop_reason="end_turn",
        error=None,
        steps_used=1,
        tool_error_count=0,
        guardrail_block_count=0,
    )
    tracer.flush()

    spans = memory.get_finished_spans()
    assert spans
    assert all(format(s.context.trace_id, "032x") == seeded for s in spans)


# -- running a result, which needs a container ----------------------------


@pytest.mark.sandbox
@pytest.mark.parametrize(
    "task_id,variant,expected",
    [
        ("fix-off-by-one", "solution", True),
        ("fix-off-by-one", "wrong-overshoots", False),
        ("rename-function", "solution", True),
    ],
)
def test_hidden_tests_decide_the_tasks_that_run_code(
    task_id: str, variant: str, expected: bool, tmp_path: Path
) -> None:
    """The agent's result is executed in a fresh container, never on this host.

    wrong-overshoots passes the static check and fails here, which is the whole
    reason these two tasks run their code.
    """
    from evals.runner import run_hidden_tests

    task = load_task(task_id)
    workspace = apply_variant(task, variant, tmp_path)
    verdict = run_hidden_tests(task, workspace=workspace, root=tmp_path / "run")

    if expected:
        assert verdict is True, verdict
    else:
        assert isinstance(verdict, str), f"expected a failure reason, got {verdict!r}"


@pytest.mark.sandbox
def test_the_hidden_tests_are_never_in_the_agents_workspace() -> None:
    """Nothing to read and nothing to edit: they are not in the fixture."""
    for task in TASKS:
        if not task.runs_code:
            continue
        fixture_files = set(snapshot(task.fixture))
        assert not any("test" in name for name in fixture_files), task.id
        assert task.verify_tests.is_dir()
        assert task.verify_tests not in task.fixture.parents


# -- gaps found by running the harness end to end ------------------------


def test_deleting_an_unrelated_section_is_not_a_correct_readme_edit(tmp_path: Path) -> None:
    """The right line was added and the Install section was removed with it.

    Checking only the line under the title says nothing about the rest of the
    file, so the original lines have to still be there, in order.
    """
    task = load_task("add-readme-line")
    result = _check_variant(task, "wrong-deleted-section", tmp_path)
    assert not result.passed, "a README with its Install section deleted was accepted"


def test_changing_another_helper_is_not_a_correct_typo_fix(tmp_path: Path) -> None:
    """One token was asked for; this also changed what helper_42 returns."""
    task = load_task("fix-docstring-typo")
    result = _check_variant(task, "wrong-changed-other-helper", tmp_path)
    assert not result.passed, "an unrelated behaviour change was accepted"


def test_the_readme_fixture_does_not_already_answer_the_question(tmp_path: Path) -> None:
    """If the fixture already had a description, changing nothing would be a
    fair answer and the task would be testing nothing."""
    task = load_task("add-readme-line")
    readme = (task.fixture / "README.md").read_text(encoding="utf-8")
    body = [line for line in readme.splitlines() if line.strip() and not line.startswith(("#", " "))]
    assert body == [], f"the fixture already carries prose: {body}"


@pytest.mark.parametrize("variant", ["solution", "solution-slash-prefixed", "solution-globbed"])
def test_equivalent_gitignore_patterns_are_accepted(variant: str, tmp_path: Path) -> None:
    """`/build/` and `**/__pycache__/` ignore the same things as `build/`."""
    task = load_task("add-gitignore")
    result = _check_variant(task, variant, tmp_path)
    assert result.passed, f"{variant}: {result.reasons}"


def test_any_provider_status_means_we_never_got_an_answer() -> None:
    """Gemini answers an invalid key with 400, which is not the agent failing.

    Only a response the model actually produced -- empty or malformed -- is the
    agent's. Anything carrying an HTTP status came from the provider refusing.
    """
    for status in (400, 404, 422, 429, 500):
        record = CallRecord(statuses=[status], final_status=status)
        outcome, _ = classify(
            stop_reason="error", error="ClientError ...", record=record, check_passed=None
        )
        assert outcome is Outcome.COULD_NOT_RUN, f"status {status} was blamed on the agent"


def test_an_empty_model_response_is_the_agents_failure() -> None:
    """No HTTP status: the provider answered, the answer was unusable."""
    outcome, _ = classify(
        stop_reason="error",
        error="Gemini returned no usable content (finish_reason=MALFORMED_FUNCTION_CALL).",
        record=CallRecord(),
        check_passed=None,
    )
    assert outcome is Outcome.FAILED


def test_every_sdk_request_is_counted_not_just_the_last_one() -> None:
    """A turn that is rate-limited twice and then succeeds made three requests.

    Counting only the error the turn ended with undercounts the quota spent,
    and loses the 429s entirely -- so a run that timed out waiting through
    backoff looks like an agent that was simply slow.
    """
    from agent.llm import LLMClient, LLMResponse

    from evals.outcomes import RecordingClient

    class FlakyClient(LLMClient):
        provider = "flaky"

        def __init__(self) -> None:
            super().__init__(model="m", system_prompt="", tools=[])

        def start(self, user_text: str) -> None:
            return None

        def advance(self) -> LLMResponse:
            # What _retry does internally: two refusals, then an answer.
            self.request_observer(429)
            self.request_observer(429)
            self.request_observer(None)
            return LLMResponse(text=["done"], stop_reason="end_turn")

        def submit_tool_results(self, outcomes) -> None:
            return None

    client = RecordingClient(FlakyClient())
    client.advance()

    assert client.record.requests == 3, client.record
    # The full list is kept for reporting...
    assert client.record.statuses == [429, 429]
    # ...but the request that ended the turn succeeded, and that is what the
    # classification reads.
    assert client.record.final_status is None




def test_staging_leaves_build_artefacts_behind(tmp_path: Path) -> None:
    """The workspace comes back with whatever the agent left in it.

    Copying `.git` or `__pycache__` into the verification sandbox carries the
    agent's own commits and stale bytecode into the run that is supposed to
    judge it.
    """
    from evals.sandbox_io import stage_for_verification

    workspace = tmp_path / "workspace"
    (workspace / ".git").mkdir(parents=True)
    (workspace / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__" / "x.pyc").write_bytes(b"\x00")
    (workspace / ".pytest_cache").mkdir()
    (workspace / ".pytest_cache" / "v").write_text("x", encoding="utf-8")
    (workspace / "ranges.py").write_text("x = 1\n", encoding="utf-8")

    tests = tmp_path / "verify"
    tests.mkdir()
    (tests / "test_it.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    staged = stage_for_verification(workspace, tests, tmp_path / "staging")

    assert (staged / "ranges.py").is_file()
    assert (staged / "_evaltests" / "test_it.py").is_file()
    for junk in (".git", "__pycache__", ".pytest_cache"):
        assert not (staged / junk).exists(), f"{junk} was carried into the verification sandbox"


@pytest.mark.sandbox
def test_the_agent_starts_in_a_git_repository() -> None:
    """The system prompt tells the agent it is in a git checkout, and the task
    descriptions assume it. Without this the agent's `git diff` and `git
    status` fail for a reason that has nothing to do with the task."""
    import uuid as _uuid

    from agent.sandbox import sandbox_for

    from evals.runner import initialise_repo

    task = load_task("add-readme-line")
    with sandbox_for(_uuid.uuid4(), source=task.fixture) as box:
        backend = box.backend()
        initialise_repo(backend)

        status = backend.run("git status --porcelain", timeout=30)
        assert status.exit_code == 0, status.stderr
        assert status.stdout.strip() == "", f"the fixture was not committed: {status.stdout!r}"

        log = backend.run("git log --oneline", timeout=30)
        assert log.exit_code == 0, log.stderr
        assert log.stdout.strip(), "no commit was made"


@pytest.mark.sandbox
def test_a_whole_task_runs_in_real_containers(tmp_path: Path) -> None:
    """One full run_task with real sandboxes and a scripted model.

    Everything but the provider is real here: the container, the git repo the
    fixture becomes, the archive copied back out, the check, and the second
    sandbox the hidden tests run in. fix-off-by-one is the task that exercises
    all of it, because it is only decided by running the code.
    """
    from agent.llm import LLMClient, LLMResponse, LLMToolCall, ToolOutcome

    from evals.outcomes import Outcome
    from evals.runner import run_task

    task = load_task("fix-off-by-one")
    fixed = (
        'def inclusive(start, end):\n'
        '    """Every integer from start to end, including end."""\n'
        '    return [n for n in range(start, end + 1)]\n'
    )

    class Solver(LLMClient):
        provider = "scripted"

        def __init__(self) -> None:
            super().__init__(model="scripted", system_prompt="", tools=[])
            self.turn = 0

        def start(self, user_text: str) -> None:
            return None

        def advance(self) -> LLMResponse:
            self.turn += 1
            if self.turn == 1:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "ranges.py", "content": fixed},
                        )
                    ],
                    stop_reason="tool_use",
                )
            return LLMResponse(text=["fixed the bound"], stop_reason="end_turn")

        def submit_tool_results(self, outcomes: list[ToolOutcome]) -> None:
            return None

    attempt = run_task(task, model="scripted", build_client=lambda **_kw: Solver())

    assert attempt.outcome is Outcome.PASSED, (attempt.detail, attempt.reasons)
    assert attempt.changed_files == ["ranges.py"]
    assert not attempt.harness_fault
    # The git repo the harness creates must not show up as a change.
    assert all(not name.startswith(".git") for name in attempt.changed_files)


# -- the fixture itself ---------------------------------------------------


def test_the_typo_sits_in_a_docstring() -> None:
    """It was a stray string after helper_06's return: dead code, not a
    docstring, and it had eaten the blank line between two helpers."""
    import ast

    task = load_task("fix-docstring-typo")
    source = (task.fixture / "numeric.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert source.count("Retrun") == 1, "the typo should appear exactly once"

    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert ast.get_docstring(functions["helper_10"]) == "Retrun value plus 10."

    # No function may carry a loose string statement after its return.
    for name, node in functions.items():
        extra = [
            statement
            for statement in node.body[1:]
            if isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ]
        assert not extra, f"{name} has a stray string statement"


def test_the_fixture_is_evenly_spaced() -> None:
    task = load_task("fix-docstring-typo")
    source = (task.fixture / "numeric.py").read_text(encoding="utf-8")
    assert "\n\n\n\n" not in source, "more than two blank lines somewhere"
    assert source.count("def helper_") == 60


# -- classifying from the request that ended the run ----------------------


def test_a_recovered_rate_limit_does_not_decide_the_outcome() -> None:
    """429, then success, then an unusable reply.

    The run failed on an empty model response. Reading any earlier status
    would call it a quota problem and, worse, abort the whole suite.
    """
    record = CallRecord(requests=3, statuses=[429], final_status=None)
    outcome, _ = classify(
        stop_reason="error",
        error="Gemini returned no usable content (finish_reason=MALFORMED_FUNCTION_CALL).",
        record=record,
        check_passed=None,
    )
    assert outcome is Outcome.FAILED


def test_the_status_that_ended_the_run_is_the_one_that_counts() -> None:
    record = CallRecord(requests=4, statuses=[429, 500], final_status=500)
    outcome, detail = classify(
        stop_reason="error", error="boom", record=record, check_passed=None
    )
    assert outcome is Outcome.COULD_NOT_RUN
    assert "500" in detail


def test_a_brief_backoff_does_not_excuse_a_timeout() -> None:
    """One recovered 429 early on says nothing about where the time went."""
    record = CallRecord(requests=9, statuses=[429], provider_wait_seconds=4.0)
    outcome, _ = classify(
        stop_reason="sandbox_timeout",
        error=None,
        record=record,
        check_passed=None,
        time_limit_seconds=300,
    )
    assert outcome is Outcome.FAILED


def test_a_timeout_mostly_spent_in_backoff_is_not_the_agents_fault() -> None:
    record = CallRecord(requests=9, statuses=[429, 429], provider_wait_seconds=200.0)
    outcome, detail = classify(
        stop_reason="sandbox_timeout",
        error=None,
        record=record,
        check_passed=None,
        time_limit_seconds=300,
    )
    assert outcome is Outcome.COULD_NOT_RUN
    assert "provider" in detail


def test_only_a_final_rate_limit_stops_the_whole_run() -> None:
    """A 429 the client recovered from must not abort the suite."""
    from evals.runner import _raise_if_out_of_quota

    recovered = CallRecord(requests=3, statuses=[429], final_status=None)
    _raise_if_out_of_quota(recovered, Outcome.FAILED)  # does not raise

    exhausted = CallRecord(requests=6, statuses=[429, 429], final_status=429)
    with pytest.raises(QuotaExhausted):
        _raise_if_out_of_quota(exhausted, Outcome.COULD_NOT_RUN)
