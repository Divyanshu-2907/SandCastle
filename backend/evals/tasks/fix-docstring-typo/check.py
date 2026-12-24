"""One token in a long file: rewarding a partial read over a whole one."""


def solved(tree: dict[str, str]) -> str | None:
    source = tree.get("numeric.py")
    if source is None:
        return "numeric.py is gone"
    if "Retrun" in source:
        return "the typo is still there"
    if '"""Return value plus 10."""' not in source:
        return "the corrected docstring is not present"
    if source.count("def helper_") != 60:
        return "the helpers were altered"
    return None
