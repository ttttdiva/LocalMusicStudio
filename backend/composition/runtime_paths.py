"""Code-owned paths for isolated YuE2 and SheetSage2 worker runtimes."""
from __future__ import annotations

import os
from pathlib import Path


SHEETSAGE2_LEGACY_ENV = Path(".venv-sheetsage2")
YUE2_LEGACY_ENV = Path(".venv-yue2")
MANAGED_WINDOWS_PYTHON_BASE = Path(".runtime/python/cpython-3.11.17-windows-x86_64-none")
MANAGED_WINDOWS_PYTHON_SHA256 = "796c8c807826a84db23d12c280afa86012d7c12284d05b2382ccb7e41ed3cd31"
MANAGED_WINDOWS_PYTHON_BUILD = "20261021"
SHEETSAGE2_WINDOWS_BASE = MANAGED_WINDOWS_PYTHON_BASE
SHEETSAGE2_WINDOWS_ENV = Path(".runtime/venvs/sheetsage2-py31117")
SHEETSAGE2_WINDOWS_LOCK = Path("requirements/sheetsage2-win-py31117-wheels.lock")
YUE2_WINDOWS_BASE = MANAGED_WINDOWS_PYTHON_BASE
YUE2_WINDOWS_ENV = Path(".runtime/venvs/yue2-py31117")
YUE2_WINDOWS_LOCK = Path("requirements/yue2-win-py31117-wheels.lock")


def sheetsage2_windows_paths(root: str | Path) -> tuple[Path, Path, Path]:
    """Return the pinned base, environment and lock paths below ``root``."""

    base = Path(root).expanduser().resolve()
    return (
        (base / SHEETSAGE2_WINDOWS_BASE).resolve(),
        (base / SHEETSAGE2_WINDOWS_ENV).resolve(),
        (base / SHEETSAGE2_WINDOWS_LOCK).resolve(),
    )


def yue2_windows_paths(root: str | Path) -> tuple[Path, Path, Path]:
    """Return the pinned base, environment and lock paths below ``root``."""

    base = Path(root).expanduser().resolve()
    return (
        (base / YUE2_WINDOWS_BASE).resolve(),
        (base / YUE2_WINDOWS_ENV).resolve(),
        (base / YUE2_WINDOWS_LOCK).resolve(),
    )


def worker_environment(engine: str, root: str | Path) -> Path:
    """Resolve the deployment override or the code-owned engine default."""

    override = os.getenv(f"{engine.upper()}_WORKER_ENV")
    if override:
        return Path(override)
    if engine == "sheetsage2" and os.name == "nt":
        return sheetsage2_windows_paths(root)[1]
    if engine == "yue2" and os.name == "nt":
        return yue2_windows_paths(root)[1]
    return Path(root).expanduser() / f".venv-{engine}"
