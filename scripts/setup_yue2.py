#!/usr/bin/env python3
"""Install one isolated native YuE2 or SheetSage2 runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.composition.runtime_paths import MANAGED_WINDOWS_PYTHON_BUILD

REVISION = "29b3558dd46954a0cd9021dc76d5c91864a0f1c7"
YUE2_WHEEL_SHA256 = "8801e2c0d969db02df78d2994150b4ccd86077d87c24fdb8509b1f6f31462641"
SHEETSAGE2_BASE_PYTHON_SHA256 = "796c8c807826a84db23d12c280afa86012d7c12284d05b2382ccb7e41ed3cd31"
YUE2_BASE_PYTHON_SHA256 = SHEETSAGE2_BASE_PYTHON_SHA256
SHEETSAGE2_BASE_VERSION = "3.11.17"
MIN_MANAGED_UV_VERSION = (0, 13, 5)
SHEETSAGE2_PYTHON_BUILD = MANAGED_WINDOWS_PYTHON_BUILD
DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
SHEETSAGE2_SOURCE_BUILD_ALLOWLIST = {"pretty-midi": "0.2.10"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("yue2", "sheetsage2"), required=True)
    parser.add_argument("--uv", default="uv", metavar="PATH", help="uv executable to use")
    parser.add_argument("--torch-index", default=DEFAULT_TORCH_INDEX)
    return parser


def _uv_version(uv: str) -> tuple[int, int, int]:
    result = subprocess.run([uv, "--version"], check=True, capture_output=True, text=True)
    match = re.search(r"\buv\s+(\d+)\.(\d+)\.(\d+)\b", result.stdout or result.stderr)
    if not match:
        raise RuntimeError("Could not read the selected uv version")
    return tuple(int(part) for part in match.groups())


def _select_uv(uv: str, *, require_managed_minimum: bool) -> str:
    version = _uv_version(uv)
    if require_managed_minimum and version < MIN_MANAGED_UV_VERSION:
        raise RuntimeError("Windows managed YuE2/SheetSage2 requires uv 0.13.5 or newer; select it with --uv PATH")
    return uv


def _python_identity(executable: Path) -> dict[str, str]:
    child_env = os.environ.copy()
    child_env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    script = (
        "import json,platform,sys; "
        "print(json.dumps({'version': '.'.join(map(str, sys.version_info[:3])), "
        "'implementation': sys.implementation.name, 'base_prefix': sys.base_prefix, "
        "'build': platform.python_build()[1]}))"
    )
    result = subprocess.run(
        [str(executable), "-I", "-B", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=child_env,
    )
    identity = json.loads(result.stdout)
    return {
        "version": str(identity["version"]),
        "implementation": str(identity["implementation"]),
        "base_prefix": str(identity["base_prefix"]),
        "build": str(identity.get("build", "")),
    }


def _has_expected_python_build(build: str, marker: str = SHEETSAGE2_PYTHON_BUILD) -> bool:
    if not re.fullmatch(r"\d{8}", marker):
        return False
    month = int(marker[4:6])
    day = int(marker[6:8])
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return False
    month_name = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[month - 1]
    return build.split()[:3] == [month_name, f"{day:02d}", marker[:4]]


def _assert_python_identity(executable: Path, *, expected_base: Path) -> None:
    try:
        identity = _python_identity(executable)
        actual_base = Path(identity["base_prefix"]).resolve()
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("The selected managed Python could not be verified") from exc
    if (
        identity["implementation"] != "cpython"
        or identity["version"] != SHEETSAGE2_BASE_VERSION
        or not _has_expected_python_build(identity["build"])
        or actual_base != expected_base.resolve()
    ):
        raise RuntimeError("Windows managed workers require CPython 3.11.17 build 20261021 at the pinned base")


def _assert_managed_windows_python_build_marker(base_dir: Path) -> None:
    marker_path = base_dir / "BUILD"
    try:
        marker = marker_path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"The managed CPython BUILD marker is missing or unreadable: {marker_path}") from exc
    if marker != SHEETSAGE2_PYTHON_BUILD:
        raise RuntimeError(f"The managed CPython BUILD marker must contain exactly {SHEETSAGE2_PYTHON_BUILD}")


def _ensure_managed_windows_python(uv: str, *, base_dir: Path, expected_sha256: str) -> Path:
    """Install the pinned base only when its exact managed directory is absent."""

    base_python = base_dir / "python.exe"
    if not base_dir.exists():
        child_env = os.environ.copy()
        child_env["UV_PYTHON_CPYTHON_BUILD"] = SHEETSAGE2_PYTHON_BUILD
        subprocess.run(
            [uv, "python", "install", SHEETSAGE2_BASE_VERSION, "--install-dir", str(base_dir.parent),
             "--no-bin", "--no-registry", "--no-config"],
            check=True,
            env=child_env,
        )
    _assert_managed_windows_python_build_marker(base_dir)
    if not base_python.is_file():
        raise RuntimeError("The managed CPython base is incomplete; it will not be overwritten")
    if hashlib.sha256(base_python.read_bytes()).hexdigest() != expected_sha256:
        raise RuntimeError("The managed CPython executable checksum does not match")
    _assert_python_identity(base_python, expected_base=base_dir)
    return base_python


def _wheel_only_packages(lock: Path) -> tuple[str, ...]:
    """Require wheels for every locked package except the one approved sdist."""

    packages: dict[str, str] = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", line)
        if match:
            name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
            if name in packages:
                raise RuntimeError(f"Duplicate package pin in SheetSage2 lock: {name}")
            packages[name] = match.group(2)
    if any(packages.get(name) != version for name, version in SHEETSAGE2_SOURCE_BUILD_ALLOWLIST.items()):
        raise RuntimeError("SheetSage2 lock must contain one entry for each package and the pretty-midi source pin")
    return tuple(sorted(set(packages) - set(SHEETSAGE2_SOURCE_BUILD_ALLOWLIST)))


def windows_sheetsage2_sync_command(uv: str, python: Path, lock: Path) -> list[str]:
    command = [
        uv, "pip", "sync", str(lock), "--python", str(python), "--require-hashes",
        "--build-constraints", str(lock), "--require-build-hashes", "--link-mode", "copy",
        "--torch-backend", "cu128", "--index-strategy", "unsafe-best-match",
    ]
    for package in _wheel_only_packages(lock):
        command.extend(("--only-binary", package))
    return command


def install_yue2(uv: str, *, root: Path = ROOT, torch_index: str = DEFAULT_TORCH_INDEX) -> None:
    if os.name == "nt":
        return install_windows_yue2(uv, root=root)
    return install_legacy_yue2(uv, root=root, torch_index=torch_index)


def install_windows_yue2(uv: str, *, root: Path = ROOT) -> None:
    from backend.composition.runtime_paths import yue2_windows_paths

    base_dir, environment, lock = yue2_windows_paths(root)
    base_python = _ensure_managed_windows_python(uv, base_dir=base_dir, expected_sha256=YUE2_BASE_PYTHON_SHA256)
    if not lock.is_file():
        raise RuntimeError(f"The pinned YuE2 lock file is missing: {lock}")

    python = environment / "Scripts" / "python.exe"
    if not environment.exists():
        subprocess.run([uv, "venv", str(environment), "--python", str(base_python), "--no-config"], check=True)
    if not python.is_file():
        raise RuntimeError("The managed YuE2 environment has no Windows Python executable")
    _assert_python_identity(python, expected_base=base_dir)
    subprocess.run(windows_yue2_sync_command(uv, python, lock), check=True)


def windows_yue2_sync_command(uv: str, python: Path, lock: Path) -> list[str]:
    return [
        uv, "pip", "sync", str(lock), "--python", str(python), "--require-hashes",
        "--only-binary", ":all:", "--link-mode", "copy", "--torch-backend", "cu128",
        "--index-strategy", "unsafe-best-match",
    ]


def install_legacy_yue2(uv: str, *, root: Path = ROOT, torch_index: str = DEFAULT_TORCH_INDEX) -> None:
    env = root / ".venv-yue2"
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([uv, "venv", str(env), "--python", "3.11", "--allow-existing"], check=True)
    cache = root / ".cache/yue2"
    cache.mkdir(parents=True, exist_ok=True)
    wheel = cache / "yue2_infer-0.1.5-py3-none-any.whl"
    urllib.request.urlretrieve(f"https://huggingface.co/m-a-p/YuE2-3B/resolve/{REVISION}/{wheel.name}", wheel)
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != YUE2_WHEEL_SHA256:
        raise ValueError("YuE2 inference wheel checksum mismatch")
    packages = [str(wheel), "scipy==1.17.1", "pydantic==2.13.5"]
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), *packages,
         "--extra-index-url", torch_index, "--index-strategy", "unsafe-best-match"],
        check=True,
    )


def install_windows_sheetsage2(uv: str, *, root: Path = ROOT) -> None:
    from backend.composition.runtime_paths import sheetsage2_windows_paths

    base_dir, environment, lock = sheetsage2_windows_paths(root)
    base_python = _ensure_managed_windows_python(uv, base_dir=base_dir, expected_sha256=SHEETSAGE2_BASE_PYTHON_SHA256)
    if not lock.is_file():
        raise RuntimeError(f"The pinned SheetSage2 lock file is missing: {lock}")

    python = environment / "Scripts" / "python.exe"
    if not environment.exists():
        subprocess.run([uv, "venv", str(environment), "--python", str(base_python), "--no-config"], check=True)
    if not python.is_file():
        raise RuntimeError("The managed SheetSage2 environment has no Windows Python executable")
    _assert_python_identity(python, expected_base=base_dir)
    subprocess.run(windows_sheetsage2_sync_command(uv, python, lock), check=True)


def install_legacy_sheetsage2(uv: str, *, root: Path = ROOT, torch_index: str = DEFAULT_TORCH_INDEX) -> None:
    env = root / ".venv-sheetsage2"
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([uv, "venv", str(env), "--python", "3.11", "--allow-existing"], check=True)
    packages = [
        "torch==2.8.0", "torchaudio==2.8.0", "transformers==4.45.2", "huggingface-hub==0.36.0",
        "safetensors==0.5.3", "numpy==1.24.3", "scipy==1.13.1", "mir_eval==0.8.2", "pretty_midi==0.2.10",
        "mido==1.3.3", "setuptools==78.1.1", "soundfile==0.13.1", "pydantic==2.13.5",
    ]
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), *packages,
         "--extra-index-url", torch_index, "--index-strategy", "unsafe-best-match"],
        check=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    managed_windows_engine = args.engine in {"yue2", "sheetsage2"} and os.name == "nt"
    uv = _select_uv(args.uv, require_managed_minimum=managed_windows_engine)
    cache_key = "UV_CACHE_DIR"
    cache_was_present = cache_key in os.environ
    previous_cache = os.environ.get(cache_key)
    try:
        os.environ.setdefault(cache_key, str(ROOT / ".cache/uv"))
        if args.engine == "yue2":
            install_yue2(uv, torch_index=args.torch_index)
        elif args.engine == "sheetsage2" and managed_windows_engine:
            install_windows_sheetsage2(uv)
        else:
            install_legacy_sheetsage2(uv, torch_index=args.torch_index)
    finally:
        if cache_was_present:
            os.environ[cache_key] = previous_cache if previous_cache is not None else ""
        else:
            os.environ.pop(cache_key, None)


if __name__ == "__main__":
    main()
