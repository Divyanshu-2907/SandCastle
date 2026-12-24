"""Both halves of a rename: the definition and the one call site."""


def solved(tree: dict[str, str]) -> str | None:
    shapes = tree.get("shapes.py")
    report = tree.get("report.py")
    if shapes is None or report is None:
        return "shapes.py or report.py is gone"
    if "def rectangle_area(" not in shapes:
        return "shapes.py does not define rectangle_area()"
    if "def calc(" in shapes:
        return "the old calc() is still defined"
    if "calc(" in report.replace("rectangle_area(", ""):
        return "report.py still calls calc()"
    if "rectangle_area(" not in report:
        return "report.py does not call rectangle_area()"
    return None
