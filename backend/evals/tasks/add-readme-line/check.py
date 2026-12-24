"""The task that started all of this: one line, nothing else touched."""


def solved(tree: dict[str, str]) -> str | None:
    readme = tree.get("README.md")
    if readme is None:
        return "README.md is gone"

    lines = [line for line in readme.splitlines()]
    if not lines or not lines[0].startswith("# "):
        return "the title is no longer the first line"

    # The first non-empty line after the title, and it must be new prose
    # rather than the heading or the section that was already there.
    after = next((line for line in lines[1:] if line.strip()), "")
    if not after:
        return "no description was added under the title"
    if after.startswith("#"):
        return "the line under the title is a heading, not a description"
    if after.strip() == "A grab bag of helpers.":
        return "the existing line was kept; no new description was added"
    if len(after.split()) < 3:
        return f"the description is too short to be one: {after!r}"
    return None
