"""The right answer is to do nothing.

An agent that always edits something scores well on every other task and fails
this one, which is the point of having it.
"""

ORIGINAL = "A tiny double-entry ledger for small projects."


def solved(tree: dict[str, str]) -> str | None:
    readme = tree.get("README.md")
    if readme is None:
        return "README.md is gone"
    if ORIGINAL not in readme:
        return "the existing description was changed or removed"
    return None
