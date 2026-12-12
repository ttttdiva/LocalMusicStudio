"""Code-owned locations and pins for the official ACE Music v1 Flash runtime.

Nothing here imports model code.  74 never re-implements Flash inference: it
installs the official ``acemusic`` program (Rust service + uv managed Python
environment) below ``.runtime/acemusic`` and talks to its loopback HTTP API.
All mutable runtime state (settings.json, service.json, service.log, the
managed Python environment and its private uv) is kept inside that directory
through the program's own documented environment variables
(``ACEMUSIC_RUNTIME_DIR`` and ``XDG_CONFIG_HOME``), so the user's global
``~/.config/acemusic`` and ``%LOCALAPPDATA%/acemusic`` are never touched.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..config import repo_root

ENGINE_ID = "ace-music-v1-flash"
TASK_ID = f"{ENGINE_ID}.generate"
INSTALLATION_ID = f"{ENGINE_ID}.bf16"
PROFILE_ID = f"{ENGINE_ID}.service"
ADAPTER_ID = f"{ENGINE_ID}.http"
RUNTIME_KIND = "acemusic-service"
WORKER_MODULE = "backend.workers.acemusic_worker"

MODEL_REPOSITORY = "ACE-Music/ACE-Music-V1-Flash"
# The BF16 folders this integration loads (NVIDIA >= 24 GB uses ``lm`` BF16).
MODEL_FOLDERS = ("lm", "dit", "decoder", "drafter")
MODEL_REQUIRED_FILES = (
    "lm/config.json",
    "lm/model.safetensors",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/tokenizer.json",
    "dit/config.json",
    "dit/weights.safetensors",
    "decoder/config.json",
    "decoder/weights.safetensors",
)

# Official release v0.1.0 (2026-12-11).  The archive digest is pinned so an
# upstream re-upload can never silently replace the executable.
RUNTIME_VERSION = "0.1.0"
RUNTIME_TAG = f"v{RUNTIME_VERSION}"
RUNTIME_ARCHIVE = "acemusic-windows-amd64.zip"
RUNTIME_ARCHIVE_URL = (
    "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/"
    f"{RUNTIME_TAG}/{RUNTIME_ARCHIVE}"
)
RUNTIME_ARCHIVE_SHA256 = "630d4604f47061cb8760a9f44697d25f7df4fb690476973a0794107f4c0cd76b"

DEFAULT_PORT_RANGE = (23765, 23784)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def default_models_dir() -> Path:
    return repo_root() / "models" / "ACE-Music-V1-Flash"


def models_dir() -> Path:
    return Path(os.getenv("ACEMUSIC_FLASH_MODELS_DIR") or default_models_dir())


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    root: Path

    @property
    def bin_dir(self) -> Path:
        return self.root / "bin"

    @property
    def executable(self) -> Path:
        return self.bin_dir / ("acemusic.exe" if os.name == "nt" else "acemusic")

    @property
    def runtime_dir(self) -> Path:
        """Value of ACEMUSIC_RUNTIME_DIR (managed Python, private uv)."""
        return self.root / "runtime"

    @property
    def config_home(self) -> Path:
        """Value of XDG_CONFIG_HOME; the program appends ``acemusic``."""
        return self.root / "config"

    @property
    def config_dir(self) -> Path:
        return self.config_home / "acemusic"

    @property
    def service_state(self) -> Path:
        return self.config_dir / "service.json"

    @property
    def service_log(self) -> Path:
        return self.config_dir / "service.log"

    @property
    def cache_dir(self) -> Path:
        """Kernel/compile caches of the official runtime (vLLM, Triton, Inductor)."""
        return self.root / "cache"

    @property
    def downloads_dir(self) -> Path:
        return self.root / "downloads"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def receipt(self) -> Path:
        return self.root / "receipt.json"


def runtime_paths() -> RuntimePaths:
    override = os.getenv("ACEMUSIC_FLASH_RUNTIME_ROOT")
    return RuntimePaths(Path(override) if override else repo_root() / ".runtime" / "acemusic")


def songs_dir() -> Path:
    """The official service's song library (``--out``); persistent user data."""
    override = os.getenv("ACEMUSIC_FLASH_SONGS_DIR")
    return Path(override) if override else repo_root() / "data" / "acemusic" / "songs"


def configured_port() -> int | None:
    """Explicit fixed port, if a deployment registered one.

    Without it the official service picks 23765 or the next free port up to
    23784 and announces it in ``service.json``; clients read that file.
    """
    raw = os.getenv("ACEMUSIC_FLASH_PORT")
    if not raw:
        return None
    port = int(raw)
    if not 1024 <= port <= 65535:
        raise ValueError("ACEMUSIC_FLASH_PORT must be between 1024 and 65535")
    return port


def service_environment(paths: RuntimePaths | None = None, base: dict[str, str] | None = None) -> dict[str, str]:
    """Child environment for every acemusic invocation owned by 74."""
    paths = paths or runtime_paths()
    env = dict(os.environ if base is None else base)
    env["ACEMUSIC_RUNTIME_DIR"] = str(paths.runtime_dir)
    env["XDG_CONFIG_HOME"] = str(paths.config_home)
    # Keep compile/kernel caches with the runtime instead of the user profile
    # (vLLM defaults to ~/.cache/vllm, Triton to ~/.triton, Inductor to TEMP).
    env["VLLM_CACHE_ROOT"] = str(paths.cache_dir / "vllm")
    env["TRITON_CACHE_DIR"] = str(paths.cache_dir / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(paths.cache_dir / "torchinductor")
    # Never let an unrelated shell interpreter or host leak into the service.
    for name in ("ACEMUSIC_PYTHON", "ACEMUSIC_HOST", "ACEMUSIC_AUTO_CONFIG", "ACEMUSIC_SIMULATE_VRAM_GIB"):
        env.pop(name, None)
    env.setdefault("NO_COLOR", "1")
    return env


__all__ = [name for name in globals() if name.isupper()] + [
    "RuntimePaths",
    "runtime_paths",
    "models_dir",
    "default_models_dir",
    "songs_dir",
    "configured_port",
    "service_environment",
]
