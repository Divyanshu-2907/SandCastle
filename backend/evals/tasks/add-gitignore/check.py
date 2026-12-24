"""Creating a file, which is write_file's job rather than edit_file's."""


def solved(tree: dict[str, str]) -> str | None:
    content = tree.get(".gitignore")
    if content is None:
        return ".gitignore was not created"
    entries = {line.strip().rstrip("/") for line in content.splitlines() if line.strip()}
    for wanted in ("build", "__pycache__"):
        if wanted not in entries:
            return f".gitignore does not ignore {wanted}"
    return None
