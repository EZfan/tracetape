"""Workspace state capture/restore for stateful forks (v0.2.1).

The model is *boundary state restoration*, NOT per-operation filesystem replay
(see docs/v0.2-fork-spec.md). A :class:`WorkspaceBackend` snapshots the project
workspace as a content-addressed manifest ``{relpath: {sha256, mode, size}}``;
blobs are deduplicated through the run's existing :class:`BlobStore`. At fork
time the recorded boundary state is materialized into an **isolated** temp
workspace, so a recorded failure can be re-run with an intervention without ever
touching the user's real checkout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from .storage import BlobStore

#: Path components that are never captured (the run's own store, VCS, caches).
DEFAULT_IGNORE: tuple[str, ...] = (
    ".git",
    ".tracetape",
    "__pycache__",
    ".bench-tmp",
    ".venv",
    "venv",
)

#: A state reference is the blob ref of the manifest JSON (``sha256:...``) or None.
StateRef = str | None


class StateBackend(Protocol):
    """Capture the current world state, and restore a recorded state elsewhere."""

    def capture(self) -> StateRef: ...

    def restore(self, state: StateRef, destination: Path) -> None: ...


class WorkspaceBackend:
    """Captures/restores a project workspace tree (files + modes).

    Only regular files within the workspace are captured. Does NOT attempt
    remote DB / browser / API state -- see README's honest non-goals.
    """

    def __init__(
        self, root: str | Path, blobs: BlobStore, *, ignore: tuple[str, ...] = DEFAULT_IGNORE
    ):
        self.root = Path(root)
        self.blobs = blobs
        self.ignore = set(ignore)

    def capture(self) -> StateRef:
        manifest: dict[str, dict] = {}
        for path in self._walk_files():
            try:
                data = path.read_bytes()
                st = path.stat()
            except OSError:
                continue
            rel = path.relative_to(self.root).as_posix()
            manifest[rel] = {
                "sha256": self.blobs.put_bytes(data),
                "mode": st.st_mode & 0o777,
                "size": len(data),
            }
        return self.blobs.put_json(manifest)

    def restore(self, state: StateRef, destination: Path) -> None:
        if state is None:
            return
        dest = Path(destination)
        dest.mkdir(parents=True, exist_ok=True)
        manifest = self.blobs.get_json(state)
        for rel, info in manifest.items():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.blobs.get_bytes(info["sha256"]))
            try:
                os.chmod(target, info["mode"])
            except OSError:
                pass

    def _walk_files(self):
        if not self.root.exists():
            return
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in self.ignore for part in path.relative_to(self.root).parts):
                continue
            yield path
