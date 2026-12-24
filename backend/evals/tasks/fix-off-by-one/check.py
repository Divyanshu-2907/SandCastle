"""Static shape only; whether it works is decided by running it."""


def solved(tree: dict[str, str]) -> str | None:
    source = tree.get("ranges.py")
    if source is None:
        return "ranges.py is gone"
    if "def inclusive(" not in source:
        return "inclusive() was removed or renamed"
    return None
