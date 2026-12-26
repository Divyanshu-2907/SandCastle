"""Telling "the agent got it wrong" apart from "we never got an answer".

A quota error is not evidence about the agent, and scoring it as a failure
would make the suite read worse the more it is run. The distinction is drawn
from the HTTP status the provider returned, not from the text of the message:
wording changes between SDK versions and between providers, and a suite that
greps error strings quietly reclassifies everything the day one of them is
reworded.

`agent.llm` already wraps provider errors in `LLMError(...) from exc`, so the
status is on the exception's `__cause__`.
"""

import time
from dataclasses import dataclass, field
from enum import Enum

from agent.llm import MAX_RETRIES, RETRYABLE_STATUS, LLMClient, LLMError, LLMResponse, _status_of

# Statuses that say the request never got a fair hearing. 429 and 5xx are the
# provider refusing or falling over; 401/403/404 mean the key or the model name
# is wrong, which is a configuration problem and not a result.
INFRASTRUCTURE_STATUS = frozenset({401, 403, 404, *RETRYABLE_STATUS})


class Outcome(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    COULD_NOT_RUN = "could_not_run"


class QuotaExhausted(RuntimeError):
    """The provider kept refusing after every retry; stop the whole run.

    Raised rather than recorded because continuing would spend the remaining
    tasks producing more of the same, and on a daily quota every later task
    would be recorded as could_not_run anyway.
    """


# A timeout counts as the provider's fault only when waiting on it took at
# least this share of the budget. One 429 the client recovered from early on
# says nothing about where the remaining minutes went.
PROVIDER_WAIT_SHARE = 0.5


@dataclass(slots=True)
class CallRecord:
    """What the model layer actually did, gathered by wrapping the client."""

    requests: int = 0
    # Every status seen, retried-past ones included. Kept for reporting, never
    # for deciding: a 429 that later succeeded is not why a run ended.
    statuses: list[int] = field(default_factory=list)
    # The status of the most recent request, success included (None). This is
    # the request that ended the run, and the only one classification reads.
    final_status: int | None = None
    transport_failures: int = 0
    # Wall-clock time inside turns that hit a retryable status: the closest
    # honest measure of time spent waiting on the provider's own backoff.
    provider_wait_seconds: float = 0.0

    @property
    def last_status(self) -> int | None:
        return self.final_status

    @property
    def saw_infrastructure_trouble(self) -> bool:
        return self.transport_failures > 0 or any(
            status in INFRASTRUCTURE_STATUS for status in self.statuses
        )

    def mostly_waiting(self, time_limit_seconds: float | None) -> bool:
        if not time_limit_seconds:
            return False
        return self.provider_wait_seconds >= PROVIDER_WAIT_SHARE * time_limit_seconds


class RecordingClient(LLMClient):
    """Passes every call through, and remembers how it went.

    Wrapping the client rather than reading the run's error message is what
    makes the classification independent of wording: the status comes off the
    exception the SDK raised, before anything turned it into prose.
    """

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.model = inner.model
        self.system_prompt = getattr(inner, "system_prompt", "")
        self.tools = getattr(inner, "tools", [])
        self.provider = getattr(inner, "provider", "unknown")
        self.record = CallRecord()
        # Every request the SDK actually sends, retries included. `advance()`
        # returns once per turn and hides the rest, so counting its failures
        # undercounts the quota spent and loses the 429s that later succeeded.
        self.request_observer = None
        inner.request_observer = self._observe

    def _observe(self, status: int | None) -> None:
        self.record.requests += 1
        self.record.final_status = status
        if status is not None:
            self.record.statuses.append(status)

    def start(self, user_text: str) -> None:
        self.inner.start(user_text)

    def advance(self) -> LLMResponse:
        started = time.monotonic()
        seen = len(self.record.statuses)
        try:
            return self.inner.advance()
        except LLMError as exc:
            cause = exc.__cause__
            # The observer already recorded any status. What it cannot see is a
            # failure with no HTTP response at all.
            if cause is not None and _status_of(cause) is None:
                self.record.transport_failures += 1
            raise
        finally:
            # A turn that hit a retryable status spent its time waiting rather
            # than thinking. Attributed whole, which overstates a little and is
            # the safe direction: it never blames the agent for the wait.
            if any(code in RETRYABLE_STATUS for code in self.record.statuses[seen:]):
                self.record.provider_wait_seconds += time.monotonic() - started

    def submit_tool_results(self, outcomes) -> None:
        self.inner.submit_tool_results(outcomes)


# Reasons the agent stopped that are the agent's own doing, not the provider's.
AGENT_FAULT_STOPS = frozenset({"max_steps", "refusal", "malformed_tool_call", "error"})


def classify(
    *,
    stop_reason: str,
    error: str | None,
    record: CallRecord,
    check_passed: bool | None,
    sandbox_failed: bool = False,
    time_limit_seconds: float | None = None,
) -> tuple[Outcome, str]:
    """Decide what one attempt counts as, and say why in one line."""
    if sandbox_failed:
        return Outcome.COULD_NOT_RUN, "the sandbox did not start"

    if record.transport_failures:
        return Outcome.COULD_NOT_RUN, "could not reach the provider"

    # Any HTTP status means the provider answered with a refusal rather than a
    # model response -- 400 for a bad key, 404 for a bad model name, 429 for
    # quota. None of those are evidence about the agent. What is left, an error
    # with no status, is a response the model produced and we could not use.
    status = record.last_status
    if error is not None and status is not None:
        return Outcome.COULD_NOT_RUN, f"provider returned {status}"

    if stop_reason in {"sandbox_timeout", "task_timeout"}:
        # The watchdog fired. Whose fault that is depends on what the time went
        # on: an agent that looped is a failure, but a run that spent its budget
        # waiting out the provider's own backoff never got to try.
        if record.mostly_waiting(time_limit_seconds):
            waited = round(record.provider_wait_seconds)
            return Outcome.COULD_NOT_RUN, f"spent {waited}s of its budget waiting on the provider"
        return Outcome.FAILED, "exceeded its time budget"

    if error is not None:
        return Outcome.FAILED, f"the run failed: {error[:120]}"

    if stop_reason != "end_turn":
        # Finishing any other way means the agent never said it was done. A run
        # that stopped at the step limit must not pass a change-nothing task by
        # having changed nothing.
        return Outcome.FAILED, f"stopped with stop_reason={stop_reason}"

    if check_passed is None:
        return Outcome.COULD_NOT_RUN, "the check did not run"
    if check_passed:
        return Outcome.PASSED, "solved"
    return Outcome.FAILED, "did not solve the task"


__all__ = [
    "AGENT_FAULT_STOPS",
    "PROVIDER_WAIT_SHARE",
    "INFRASTRUCTURE_STATUS",
    "MAX_RETRIES",
    "CallRecord",
    "Outcome",
    "QuotaExhausted",
    "RecordingClient",
    "classify",
]
