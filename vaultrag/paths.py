"""Resolve paths that arrive from the command line.

Every path here comes from the person running the CLI, not from a remote caller,
but resolving it keeps the value canonical before anything is written: it
expands `~`, follows symlinks and makes the absolute target explicit, so a
caller cannot be surprised about where a result landed.
"""
from __future__ import annotations

from pathlib import Path


def user_path(value: str | Path, *, must_exist: bool = False) -> Path:
    """Absolute, symlink-resolved path for a CLI-supplied location."""
    path = Path(value).expanduser().resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(f"no such file or directory: {path}")
    return path
