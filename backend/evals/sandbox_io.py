"""Getting the workspace out of a container, and hidden tests into a new one.

The archive coming back is agent-controlled content. It is extracted by hand
rather than with `TarFile.extractall`, because a tar can name `../../etc`, can
carry a symlink pointing at a host file, and can contain device nodes. Each
member is checked and anything that is not a plain file or directory inside the
destination is dropped.
"""

import io
import shutil
import tarfile
from pathlib import Path

from agent.backends import WORKSPACE_DIR
from agent.sandbox import SandboxError

from evals.checks import IGNORED_PARTS

WORKSPACE_NAME = Path(WORKSPACE_DIR).name


class UnsafeArchive(SandboxError):
    """The container returned an archive that tried to escape the destination."""


def copy_workspace_out(container, destination: Path) -> Path:
    """Extract the container's workspace under `destination`.

    Returns the directory the workspace landed in. Called before teardown: once
    the container is gone the volume goes with it.
    """
    destination.mkdir(parents=True, exist_ok=True)
    stream, _stat = container.get_archive(WORKSPACE_DIR)
    buffer = io.BytesIO(b"".join(stream))

    with tarfile.open(fileobj=buffer) as archive:
        _extract_safely(archive, destination)

    return destination / WORKSPACE_NAME


def _extract_safely(archive: tarfile.TarFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.getmembers():
        target = (root / member.name).resolve()
        if target != root and root not in target.parents:
            raise UnsafeArchive(f"archive member escapes the destination: {member.name!r}")

        if member.issym() or member.islnk():
            # Never materialised: a link from inside the container could point
            # anywhere on this host, and nothing in a fixture needs one.
            continue
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            target.write_bytes(extracted.read())
        # Anything else (device, fifo, char special) is dropped on purpose.


def stage_for_verification(workspace: Path, tests: Path, staging: Path) -> Path:
    """The agent's result plus the hidden tests, ready to seed a fresh sandbox.

    The tests are copied in only now, into a directory the agent has never
    seen and will never run in again. They were never in its workspace, so
    there was nothing to read or edit.
    """
    staged = staging / "verify"
    # The agent may have committed, left bytecode, or run pytest. None of that
    # belongs in the run that judges it: a stale .pyc can shadow the source the
    # tests are meant to import.
    shutil.copytree(workspace, staged, ignore=shutil.ignore_patterns(*IGNORED_PARTS))
    shutil.copytree(tests, staged / "_evaltests", dirs_exist_ok=True)
    return staged


__all__ = [
    "WORKSPACE_NAME",
    "UnsafeArchive",
    "copy_workspace_out",
    "stage_for_verification",
]
