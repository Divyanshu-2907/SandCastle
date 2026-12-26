"""Creating a file, which is write_file's job rather than edit_file's.

Several spellings ignore the same thing: `build/`, `/build/` and `**/build/`
are all correct answers, and rejecting two of them would be marking the agent
down for gitignore syntax rather than for the task.
"""

WANTED = ("build", "__pycache__")


def _normalise(line: str) -> str:
    entry = line.strip()
    if entry.startswith("**/"):
        entry = entry[3:]
    return entry.strip("/")


def solved(tree: dict[str, str]) -> str | None:
    content = tree.get(".gitignore")
    if content is None:
        return ".gitignore was not created"

    entries = {
        _normalise(line)
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    for wanted in WANTED:
        if wanted not in entries:
            return f".gitignore does not ignore {wanted}"
    return None
