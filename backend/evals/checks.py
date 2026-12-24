"""Deciding whether the agent did the task, from the files it left behind.

No git and no LLM judge. Git is unusable here for two reasons: the agent can
run `git commit`, after which `git diff` is empty and the work looks undone,
and every command's output is truncated at 8,000 characters
(`agent.executors.MAX_OUTPUT_CHARS`), so a large diff read through the sandbox
comes back cut off. The workspace is copied out of the container instead and
compared with the fixture it started from, on the host, byte for byte.
"""

from dataclasses import dataclass, field
from pathlib import Path

# Build artefacts and version-control metadata the agent is not being judged on.
# `.git` in particular: the fixture is committed by the harness, and whether the
# agent also committed is not part of any task.
IGNORED_PARTS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache"})


def snapshot(root: Path) -> dict[str, bytes]:
    """Every regular file under `root`, keyed by its relative posix path.

    Symlinks are skipped rather than followed: they come from inside the
    container, and resolving one would read a host file.
    """
    tree: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if IGNORED_PARTS.intersection(relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        tree[relative.as_posix()] = path.read_bytes()
    return tree


def as_text(tree: dict[str, bytes]) -> dict[str, str]:
    """The same tree decoded, for checks that read content."""
    return {name: blob.decode("utf-8", errors="replace") for name, blob in tree.items()}


@dataclass(slots=True)
class TreeDiff:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)

    @property
    def changed(self) -> set[str]:
        return {*self.added, *self.removed, *self.modified}


def compare(before: dict[str, bytes], after: dict[str, bytes]) -> TreeDiff:
    diff = TreeDiff()
    for name in sorted(set(before) | set(after)):
        if name not in before:
            diff.added.append(name)
        elif name not in after:
            diff.removed.append(name)
        elif before[name] != after[name]:
            diff.modified.append(name)
    return diff


# -- whitespace -----------------------------------------------------------


def _longest_blank_run(text: str) -> int:
    """The most blank lines in a row.

    Counting blank lines outright would reject a correct edit: inserting a
    paragraph into Markdown legitimately adds one blank separator. What is
    never legitimate is a *run* of them, which is what the real failure looked
    like -- a correct one-line README edit with two blank lines left beside it.
    """
    longest = current = 0
    for line in text.splitlines():
        current = current + 1 if not line.strip() else 0
        longest = max(longest, current)
    return longest


def whitespace_complaints(name: str, before: str, after: str) -> list[str]:
    """Everything outside the intended change must be identical.

    A real run of this agent produced a correct one-line README edit and left
    two stray blank lines where the old text had been. The content check passed
    and the diff was still wrong, so the noise is checked separately from the
    result.
    """
    complaints: list[str] = []

    if "\r\n" in after and "\r\n" not in before:
        complaints.append(f"{name}: introduced CRLF line endings")

    before_lines = before.splitlines()
    after_lines = after.splitlines()

    added = [line for line in after_lines if line not in before_lines]
    if any(line != line.rstrip() for line in added):
        complaints.append(f"{name}: added a line with trailing whitespace")

    before_run = _longest_blank_run(before)
    after_run = _longest_blank_run(after)
    if after_run > before_run:
        complaints.append(
            f"{name}: left a run of {after_run} blank lines where the longest was {before_run}"
        )

    if before.endswith("\n") and not after.endswith("\n"):
        complaints.append(f"{name}: removed the trailing newline")
    if after.endswith("\n\n") and not before.endswith("\n\n"):
        complaints.append(f"{name}: left a blank line at end of file")

    return complaints


# -- the verdict ----------------------------------------------------------


@dataclass(slots=True)
class CheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    @classmethod
    def ok(cls, changed: list[str]) -> "CheckResult":
        return cls(passed=True, changed=changed)

    @classmethod
    def no(cls, reasons: list[str], changed: list[str]) -> "CheckResult":
        return cls(passed=False, reasons=reasons, changed=changed)


def run_check(
    *,
    before: dict[str, bytes],
    after: dict[str, bytes],
    expected_files: set[str],
    solved,
) -> CheckResult:
    """The three questions, asked in order: what changed, is it right, is it clean.

    `solved` is the task's own function and takes the decoded tree. It returns
    a reason string when the task was not done, or None when it was.
    """
    diff = compare(before, after)
    reasons: list[str] = []

    unexpected = sorted(diff.changed - expected_files)
    if unexpected:
        reasons.append(f"changed files outside the task: {', '.join(unexpected)}")
    missing = sorted(expected_files - diff.changed)
    if missing:
        reasons.append(f"expected to change but did not: {', '.join(missing)}")

    verdict = solved(as_text(after))
    if verdict is not None:
        reasons.append(verdict)

    for name in sorted(diff.modified):
        complaints = whitespace_complaints(
            name,
            before[name].decode("utf-8", errors="replace"),
            after[name].decode("utf-8", errors="replace"),
        )
        reasons.extend(complaints)

    changed = sorted(diff.changed)
    return CheckResult.ok(changed) if not reasons else CheckResult.no(reasons, changed)


__all__ = [
    "IGNORED_PARTS",
    "CheckResult",
    "TreeDiff",
    "as_text",
    "compare",
    "run_check",
    "snapshot",
    "whitespace_complaints",
]
