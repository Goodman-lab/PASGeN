"""Path helpers for locating the PASGeN repository."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root, honoring PASGEN_DIR when set."""
    env_root = os.getenv("PASGEN_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve()

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "README.md").is_file() and (parent / "requirements.txt").is_file():
            return parent

    return here.parents[3] if len(here.parents) > 3 else here.parent
