from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import ModuleType

from pasgen.paths import repo_root


_VENDOR_COMMIT = "5077a89e6fde7f124b507dad2ec36e9294b41dbc"


def vendor_root() -> Path:
    root = Path(repo_root()).resolve() / "third_party" / "original_pasgen"
    if not root.is_dir():
        raise FileNotFoundError(
            f"Vendored original PASGeN directory not found: {root}. "
            "Expected third_party/original_pasgen to exist."
        )
    return root


def vendor_commit() -> str:
    return _VENDOR_COMMIT


def _ensure_on_sys_path() -> None:
    root = str(vendor_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def import_vendor_module(module_name: str) -> ModuleType:
    _ensure_on_sys_path()
    return importlib.import_module(module_name)

