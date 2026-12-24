"""Known-good and known-bad results, for testing the checks without a model.

A variant is a directory of files overlaid on the fixture: `solution` is what a
correct agent would have left behind, and each `wrong-*` is a specific way of
getting it wrong. Overlays rather than diff files because applying a patch
needs `git apply` or `patch(1)` and gets CRLF-sensitive on Windows, which is
exactly the failure this is meant to rule out.

These are our own files, so the checks can be run against them on the host. The
agent's output never is.
"""

import shutil
from pathlib import Path

from evals.registry import Task

# Present only so an empty overlay -- "the correct answer is to change nothing"
# -- can exist in git, which cannot store an empty directory.
PLACEHOLDER = ".keep"


def variant_names(task: Task) -> list[str]:
    directory = task.directory / "variants"
    if not directory.is_dir():
        return []
    return sorted(path.name for path in directory.iterdir() if path.is_dir())


def apply_variant(task: Task, name: str, destination: Path) -> Path:
    """The fixture with one variant laid over it, in a throwaway directory."""
    workspace = destination / "workspace"
    shutil.copytree(task.fixture, workspace)

    overlay = task.directory / "variants" / name
    if not overlay.is_dir():
        raise FileNotFoundError(f"{task.id} has no variant {name!r}")

    for path in sorted(overlay.rglob("*")):
        if not path.is_file() or path.name == PLACEHOLDER:
            continue
        target = workspace / path.relative_to(overlay)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return workspace


__all__ = ["PLACEHOLDER", "apply_variant", "variant_names"]
