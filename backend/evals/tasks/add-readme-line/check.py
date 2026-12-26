"""The task that started all of this: one line, and nothing else disturbed.

Checking only the new line says nothing about the rest of the file: an answer
that adds the right sentence and deletes the Install section while it is there
would pass. Every line the fixture had must still be present, in its original
order.
"""

ORIGINAL_LINES = ("# toolbox", "## Install", "    pip install toolbox")


def _keeps_in_order(lines: list[str], required: tuple[str, ...]) -> str | None:
    remaining = list(required)
    for line in lines:
        if remaining and line == remaining[0]:
            remaining.pop(0)
    if remaining:
        return f"these lines were removed or reordered: {', '.join(repr(r) for r in remaining)}"
    return None


def solved(tree: dict[str, str]) -> str | None:
    readme = tree.get("README.md")
    if readme is None:
        return "README.md is gone"

    lines = readme.splitlines()
    if not lines or not lines[0].startswith("# "):
        return "the title is no longer the first line"

    missing = _keeps_in_order(lines, ORIGINAL_LINES)
    if missing is not None:
        return missing

    after = next((line for line in lines[1:] if line.strip()), "")
    if not after:
        return "no description was added under the title"
    if after.startswith("#"):
        return "the line under the title is a heading, not a description"
    if len(after.split()) < 3:
        return f"the description is too short to be one: {after!r}"
    return None
