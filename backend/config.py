"""Configuration and constants for the MiniMax Music 3 backend.

The module intentionally contains no imports of torch, diffusers, or soundfile.
Those packages are optional at import time and are loaded only when a model is
actually used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


MODEL_ID = "MiniMaxAI/MiniMax-Music3"
# Model-card snapshot used by the known-good MiniMax Music 3 weights.  Keep
# this separate from the Diffusers integration commit below: they identify
# different repositories and are both needed for reproducibility.
MODEL_REVISION = "bd348f9c49ea3c1b39f33ace3436f8fad435f24e"
ENGINE_ID = "minimax-music3"
ENGINE_TASK_TYPE = "minimax-music3.generate"
MODEL_INSTALLATION_ID = "minimax-music3.default"
RUNTIME_PROFILE_ID = "minimax-music3.cuda-default"
RUNTIME_ADAPTER_ID = "minimax-music3.diffusers"
# The production MiniMax worker runs in a repository-local environment.  Keep
# this value relative so a catalog snapshot can be moved between machines
# without persisting an absolute developer path.  ``MINIMAX_WORKER_ENV`` (or
# its explicit ``*_PATH`` alias) may select another repository-relative
# directory at setup/runtime time.
WORKER_ENV_DIR = ".venv-minimax"
WORKER_ENV_VAR = "MINIMAX_WORKER_ENV"
WORKER_ENV_PATH_VAR = "MINIMAX_WORKER_ENV_PATH"
WORKER_RUNTIME_KIND = "minimax-music3"
# This is the merge commit containing the ModularPipeline integration.  It is
# kept as metadata so a generated file remains reproducible even when a newer
# diffusers release is installed later.
DIFFUSERS_COMMIT = "2da7040be1a2e5f2fcbc8b985083342a308f5a86"
BACKEND_NAME = "diffusers"
BACKEND_VERSION = "0.1.0"
DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_LOG_DIR = "logs"
# Imported model adapters are accepted only from this server-owned inbox/root;
# managed bytes are copied to the separate model asset root. Callers never
# provide a worker command or an arbitrary destination path.
DEFAULT_MODEL_IMPORT_ROOT = "data/model-import-inbox"
# Plural aliases retained for callers that model this as a list setting.
DEFAULT_MODEL_IMPORT_ROOTS = DEFAULT_MODEL_IMPORT_ROOT
DEFAULT_MODEL_ASSET_ROOT = "data/model-assets"
DEFAULT_MODEL_IMPORT_MAX_BYTES = 8 * 1024 * 1024 * 1024
MODEL_IMPORT_ROOTS_ENV_VAR = "LOCALMUSICSTUDIO_MODEL_IMPORT_ROOTS"
MODEL_ASSET_ROOT_ENV_VAR = "LOCALMUSICSTUDIO_MODEL_ASSET_ROOT"
MODEL_IMPORT_MAX_BYTES_ENV_VAR = "LOCALMUSICSTUDIO_MODEL_IMPORT_MAX_BYTES"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MIN_DURATION = 10.0
MAX_DURATION = 300.0
DEFAULT_DURATION = 60.0
PREVIEW_DURATION = 10.0


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def worker_env_relative_path(value: str | os.PathLike[str] | None = None) -> str:
    """Return the configured worker environment as a safe relative path.

    Runtime profiles are durable and may be copied to another host, therefore
    they must not capture an absolute machine-specific virtualenv path.  The
    setup scripts resolve this value against the repository root.  Rejecting
    drive/UNC roots and parent traversal here also prevents an environment
    override from silently escaping the repository.
    """

    raw_value = value
    if raw_value is None:
        raw_value = os.getenv(WORKER_ENV_VAR) or os.getenv(WORKER_ENV_PATH_VAR)
    raw = str(raw_value or WORKER_ENV_DIR).strip()
    if not raw:
        raw = WORKER_ENV_DIR

    # ``Path.is_absolute`` follows the host OS.  Check PureWindowsPath as
    # well so a Windows drive/UNC path is rejected even when this function is
    # exercised by a POSIX test runner.
    from pathlib import PureWindowsPath

    candidate = Path(raw)
    windows_candidate = PureWindowsPath(raw)
    if candidate.is_absolute() or windows_candidate.is_absolute() or windows_candidate.drive:
        raise ValueError(
            f"{WORKER_ENV_VAR} must be repository-relative, not absolute"
        )
    # A leading separator can be interpreted as a root on one platform and a
    # relative component on another; reject it explicitly for portability.
    if raw.startswith(("/", "\\")):
        raise ValueError(
            f"{WORKER_ENV_VAR} must be repository-relative, not absolute"
        )
    parts = candidate.parts
    if ".." in parts or not parts:
        raise ValueError(
            f"{WORKER_ENV_VAR} must stay within the repository"
        )
    # Store a portable separator in the profile/catalog.  On Windows ``Path``
    # naturally emits ``\\``; normalizing to ``/`` keeps snapshots stable and
    # remains accepted by ``Path`` when launching the worker.
    return "/".join(part for part in parts if part not in {"", "."}) or WORKER_ENV_DIR


def default_worker_env_path(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the configured worker environment below ``root``.

    ``root`` defaults to :func:`repo_root`; tests and embedding applications
    can supply their own checkout root while retaining the same relative
    catalog value.
    """

    base = Path(root).expanduser().resolve() if root is not None else repo_root()
    relative = Path(worker_env_relative_path())
    resolved = (base / relative).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:  # defensive against platform/path edge cases
        raise ValueError(
            f"{WORKER_ENV_VAR} must resolve below the repository root"
        ) from exc
    return resolved


def default_model_path() -> Path:
    return repo_root() / "models" / "MiniMax-Music3"


def default_hf_cache_dir() -> Path:
    env = os.getenv("HF_HOME") or os.getenv("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env).expanduser()
    return Path("~/.cache/huggingface").expanduser()


DEFAULT_MODEL_PATH = str(default_model_path())


class HistoryRetention(str, Enum):
    """Number of completed generations retained under the output directory."""

    KEEP_ALL = "keep_all"
    LAST_50 = "last_50"
    LAST_10 = "last_10"


class ModelSource(str, Enum):
    LOCAL = "local"
    HUB = "hub"


def normalize_history_retention(value: str | HistoryRetention | None) -> str:
    """Normalize canonical values and the labels emitted by the current UI."""

    if isinstance(value, HistoryRetention):
        return value.value
    if value is None:
        return HistoryRetention.KEEP_ALL.value
    aliases = {
        "keep_all": HistoryRetention.KEEP_ALL.value,
        "keep all": HistoryRetention.KEEP_ALL.value,
        "keep all generations": HistoryRetention.KEEP_ALL.value,
        "last_50": HistoryRetention.LAST_50.value,
        "last 50": HistoryRetention.LAST_50.value,
        "keep the last 50": HistoryRetention.LAST_50.value,
        "last_10": HistoryRetention.LAST_10.value,
        "last 10": HistoryRetention.LAST_10.value,
        "keep the last 10": HistoryRetention.LAST_10.value,
    }
    key = str(value).strip().lower().replace("-", "_")
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError("history_retention must be keep_all, last_50, or last_10") from exc


def _path_from_env(name: str, fallback: str | Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser() if value else Path(fallback)


def _env_override(name: str) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else None


def _normalize_model_import_roots(value: object) -> tuple[Path, ...]:
    """Normalize configured adapter-import roots without resolving them.

    Environment values use ``os.pathsep`` (``;`` on Windows, ``:`` on POSIX)
    so multiple server-owned roots can be selected.  Resolution and symlink /
    reparse-point checks happen in :mod:`backend.model_imports`, immediately
    before a handoff is read; this helper only provides a durable settings
    representation.
    """

    if isinstance(value, (str, os.PathLike)):
        raw = os.fspath(value)
        values = [part.strip() for part in str(raw).split(os.pathsep) if part.strip()]
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("model_import_roots must be a path or sequence of paths")
    if not values:
        raise ValueError("model_import_roots must contain at least one path")
    return tuple(Path(item).expanduser() for item in values)


def _normalize_model_asset_root(value: object) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError("model_asset_root must be a path")
    text = os.fspath(value)
    if not str(text).strip():
        raise ValueError("model_asset_root must not be empty")
    return Path(text).expanduser()


@dataclass(slots=True)
class AppSettings:
    """Runtime settings used by :func:`backend.app.create_app`.

    Environment variables are deliberately conservative: a model path may be
    changed locally, but secrets such as ``HF_TOKEN`` are never copied into
    this object or returned by an API endpoint.
    """

    model_id: str = MODEL_ID
    model_path: str = DEFAULT_MODEL_PATH
    hf_cache_dir: str | None = None
    output_dir: Path = Path(DEFAULT_OUTPUT_DIR)
    log_dir: Path = Path(DEFAULT_LOG_DIR)
    # A tuple keeps this setting immutable-ish for callers that pass it to a
    # worker/service boundary while still accepting a list or a single Path at
    # runtime (the importer normalizes those forms).
    model_import_roots: tuple[Path, ...] = (Path(DEFAULT_MODEL_IMPORT_ROOT),)
    model_asset_root: Path | None = None
    model_import_max_bytes: int = DEFAULT_MODEL_IMPORT_MAX_BYTES
    state_dir: Path | None = None
    frontend_dist: Path | None = None
    history_retention: str = HistoryRetention.KEEP_ALL.value
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    device: str = "cuda"
    dtype: str = "bfloat16"
    memory_mode: str = "auto"
    model_source: str = ModelSource.LOCAL.value

    def __post_init__(self) -> None:
        # Keep direct construction (including tests and embedding apps) as
        # forgiving as environment/persisted loading while retaining one
        # canonical tuple representation for service consumers.
        self.model_import_roots = _normalize_model_import_roots(self.model_import_roots)
        if self.model_asset_root is not None:
            self.model_asset_root = _normalize_model_asset_root(self.model_asset_root)
        if isinstance(self.model_import_max_bytes, bool) or int(self.model_import_max_bytes) <= 0:
            raise ValueError("model_import_max_bytes must be a positive integer")
        self.model_import_max_bytes = int(self.model_import_max_bytes)

    @classmethod
    def built_in_defaults(cls) -> "AppSettings":
        return cls(
            model_path=str(default_model_path()),
            hf_cache_dir=str(default_hf_cache_dir()),
            state_dir=repo_root() / "data",
            frontend_dist=repo_root() / "frontend" / "dist",
            model_import_roots=(repo_root() / DEFAULT_MODEL_IMPORT_ROOT,),
            model_asset_root=repo_root() / DEFAULT_MODEL_ASSET_ROOT,
        )

    @classmethod
    def from_persisted_and_env(cls, *, root: Path | None = None) -> "AppSettings":
        from .settings_store import load_persisted_settings

        settings = cls.built_in_defaults()
        persisted = load_persisted_settings(root)
        if "model_id" in persisted:
            settings.model_id = str(persisted["model_id"])
        if "model_path" in persisted:
            settings.model_path = str(persisted["model_path"])
        if "hf_cache_dir" in persisted:
            settings.hf_cache_dir = str(persisted["hf_cache_dir"]) if persisted["hf_cache_dir"] is not None else None
        if "output_dir" in persisted:
            settings.output_dir = Path(str(persisted["output_dir"])).expanduser()
        if "log_dir" in persisted:
            settings.log_dir = Path(str(persisted["log_dir"])).expanduser()
        if "model_import_roots" in persisted:
            settings.model_import_roots = _normalize_model_import_roots(
                persisted["model_import_roots"]
            )
        if "model_asset_root" in persisted:
            settings.model_asset_root = _normalize_model_asset_root(persisted["model_asset_root"])
        if "model_import_max_bytes" in persisted:
            settings.model_import_max_bytes = int(persisted["model_import_max_bytes"])
        if "history_retention" in persisted:
            settings.history_retention = normalize_history_retention(persisted["history_retention"])
        if "host" in persisted:
            settings.host = str(persisted["host"])
        if "port" in persisted:
            settings.port = int(persisted["port"])
        if "device" in persisted:
            settings.device = str(persisted["device"])
        if "dtype" in persisted:
            settings.dtype = str(persisted["dtype"])
        if "memory_mode" in persisted:
            settings.memory_mode = str(persisted["memory_mode"])
        if "model_source" in persisted:
            settings.model_source = str(persisted["model_source"])
        return settings.apply_env_overrides()

    @classmethod
    def from_sources(cls, *, root: Path | None = None) -> "AppSettings":
        """Load persisted settings, then apply environment-variable overrides."""

        return cls.from_persisted_and_env(root=root)

    @classmethod
    def from_env(cls) -> "AppSettings":
        return cls.from_sources()

    def apply_env_overrides(self) -> "AppSettings":
        if value := _env_override("MINIMAX_MODEL_ID"):
            self.model_id = value
        if value := _env_override("MINIMAX_MODEL_PATH"):
            self.model_path = value
        if value := _env_override("HF_HOME") or _env_override("HUGGINGFACE_HUB_CACHE"):
            self.hf_cache_dir = value
        if value := _env_override("MINIMAX_OUTPUT_DIR"):
            self.output_dir = Path(value).expanduser()
        if value := _env_override("MINIMAX_LOG_DIR"):
            self.log_dir = Path(value).expanduser()
        if value := _env_override(MODEL_IMPORT_ROOTS_ENV_VAR):
            self.model_import_roots = _normalize_model_import_roots(value)
        asset_root_override = _env_override(MODEL_ASSET_ROOT_ENV_VAR)
        if asset_root_override:
            value = asset_root_override
            self.model_asset_root = _normalize_model_asset_root(value)
        if value := _env_override(MODEL_IMPORT_MAX_BYTES_ENV_VAR):
            try:
                self.model_import_max_bytes = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("model import max bytes must be an integer") from exc
        if value := _env_override("LOCALMUSICSTUDIO_STATE_DIR"):
            self.state_dir = Path(value).expanduser()
            if not asset_root_override:
                self.model_asset_root = self.state_dir / "model-assets"
        if value := _env_override("MINIMAX_FRONTEND_DIST"):
            self.frontend_dist = Path(value).expanduser()
        if value := _env_override("MINIMAX_HISTORY_RETENTION"):
            self.history_retention = normalize_history_retention(value)
        if value := _env_override("MINIMAX_HOST"):
            self.host = value
        if value := _env_override("MINIMAX_PORT"):
            self.port = int(value)
        if value := _env_override("MINIMAX_DEVICE"):
            self.device = value
        if value := _env_override("MINIMAX_DTYPE"):
            self.dtype = value
        if value := _env_override("MINIMAX_MEMORY_MODE"):
            self.memory_mode = value
        if value := _env_override("MINIMAX_MODEL_SOURCE"):
            self.model_source = value
        return self

    def as_settings_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_path": self.model_path,
            "hf_cache_path": self.hf_cache_dir,
            "output_dir": str(self.output_dir),
            "log_dir": str(self.log_dir),
            "model_import_roots": [str(path) for path in self.model_import_roots],
            "model_asset_root": str(self.model_asset_root) if self.model_asset_root else None,
            "model_import_max_bytes": self.model_import_max_bytes,
            "frontend_dist": str(self.frontend_dist) if self.frontend_dist else None,
            "history_retention": self.history_retention,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": self.memory_mode,
            "host": self.host,
            "port": self.port,
            "model_source": self.model_source,
        }


__all__ = [
    "AppSettings",
    "ModelSource",
    "MODEL_ID",
    "MODEL_REVISION",
    "ENGINE_ID",
    "ENGINE_TASK_TYPE",
    "MODEL_INSTALLATION_ID",
    "RUNTIME_PROFILE_ID",
    "RUNTIME_ADAPTER_ID",
    "WORKER_ENV_DIR",
    "WORKER_ENV_VAR",
    "WORKER_ENV_PATH_VAR",
    "WORKER_RUNTIME_KIND",
    "DIFFUSERS_COMMIT",
    "BACKEND_NAME",
    "BACKEND_VERSION",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_LOG_DIR",
    "DEFAULT_MODEL_IMPORT_ROOT",
    "DEFAULT_MODEL_IMPORT_ROOTS",
    "DEFAULT_MODEL_ASSET_ROOT",
    "DEFAULT_MODEL_IMPORT_MAX_BYTES",
    "MODEL_IMPORT_ROOTS_ENV_VAR",
    "MODEL_ASSET_ROOT_ENV_VAR",
    "MODEL_IMPORT_MAX_BYTES_ENV_VAR",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MIN_DURATION",
    "MAX_DURATION",
    "DEFAULT_DURATION",
    "PREVIEW_DURATION",
    "HistoryRetention",
    "normalize_history_retention",
    "repo_root",
    "worker_env_relative_path",
    "default_worker_env_path",
    "default_model_path",
    "default_hf_cache_dir",
]
