"""One token in a long file.

Compared against the exact expected file rather than by searching for the
corrected word: "the typo is gone" is also true of an answer that fixes the
typo and quietly changes what another helper returns. The expected file lives
here beside the check, so it is never in the agent's workspace.
"""

from pathlib import Path

EXPECTED = Path(__file__).resolve().parent / "expected" / "numeric.py"


def solved(tree: dict[str, str]) -> str | None:
    source = tree.get("numeric.py")
    if source is None:
        return "numeric.py is gone"

    expected = EXPECTED.read_text(encoding="utf-8")
    if source == expected:
        return None

    if "Retrun" in source:
        return "the typo is still there"

    # It differs from the one correct answer somewhere else. Say where.
    got = source.splitlines()
    want = expected.splitlines()
    if len(got) != len(want):
        return f"numeric.py has {len(got)} lines, expected {len(want)}"
    for number, (a, b) in enumerate(zip(got, want), start=1):
        if a != b:
            return f"numeric.py line {number} was changed as well: {a.strip()!r}"
    return "numeric.py does not match the expected file"
