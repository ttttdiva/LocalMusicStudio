"""Code-owned process worker factories for the MiniMax Music 3 runtime.

The generic control plane intentionally does not know how to start a model
runtime.  This module is the narrow seam used by the application to bind a
MiniMax subprocess to :class:`backend.worker_supervisor.WorkerSupervisor`.
Only the fixed, code-owned worker module is ever launched; callers cannot pass
an arbitrary command or shell fragment.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from . import config as _config
from .config import (
    ENGINE_ID,
    RUNTIME_ADAPTER_ID,
    WORKER_RUNTIME_KIND,
    repo_root,
    worker_env_relative_path,
)
from .engine_contracts import RuntimeProfile
from .schemas import validate_cuda_device, validate_dtype
from .worker_supervisor import WorkerSupervisor, WorkerUnavailableError


# ``runtime_kind`` is a persisted catalog label, not a Python module name.
# Keep the allowlist intentionally small until another production worker is
# registered.  The legacy short adapter spelling is accepted for profiles that
# were created during the W4 rollout, while the foundation's stable ID remains
# the canonical value.
MINIMAX_RUNTIME_KINDS = frozenset({WORKER_RUNTIME_KIND, "minimax-music3.diffusers"})
MINIMAX_ADAPTER_IDS = frozenset({RUNTIME_ADAPTER_ID, "minimax-music3"})
DEFAULT_WORKER_MODULE = "backend.workers.minimax_worker"

# ACE-Step 1.5 is a separate production binding.  Keep literals as
# compatibility fallbacks until the catalog layer registers its constants;
# importing this module must remain ML-light and must not require ACE deps.
ACE_ENGINE_ID = str(getattr(_config, "ACE_ENGINE_ID", "ace-step-1.5"))
ACE_RUNTIME_PROFILE_ID = str(
    getattr(_config, "ACE_RUNTIME_PROFILE_ID", "ace-step-1.5.cuda-bfloat16")
)
ACE_RUNTIME_ADAPTER_ID = str(
    getattr(_config, "ACE_RUNTIME_ADAPTER_ID", "ace-step-1.5.native")
)
ACE_RUNTIME_KIND = str(getattr(_config, "ACE_RUNTIME_KIND", "ace-step-1.5"))
ACE_WORKER_ENV_DIR = str(getattr(_config, "ACE_WORKER_ENV_DIR", ".venv-acestep"))
ACE_WORKER_ENV_VAR = str(getattr(_config, "ACE_WORKER_ENV_VAR", "ACESTEP_WORKER_ENV"))
ACE_WORKER_ENV_PATH_VAR = str(
    getattr(_config, "ACE_WORKER_ENV_PATH_VAR", "ACESTEP_WORKER_ENV_PATH")
)
ACE_WORKER_MODULE = "backend.workers.acestep_worker"
ACE_RUNTIME_KINDS = frozenset({ACE_RUNTIME_KIND, "ace-step-1.5.native"})
ACE_ADAPTER_IDS = frozenset({ACE_RUNTIME_ADAPTER_ID, "ace-step-1.5"})


class MiniMaxWorkerConfigurationError(WorkerUnavailableError):
    """A profile cannot be safely bound to the MiniMax worker."""

    code = "runtime_worker_unavailable"


def _configuration_error(message: str, **details: Any) -> MiniMaxWorkerConfigurationError:
    return MiniMaxWorkerConfigurationError(message, details=details or None)


def _resolve_directory(value: str | Path, *, name: str, must_exist: bool = True) -> Path:
    try:
        path = Path(value).expanduser()
    except (TypeError, ValueError) as exc:
        raise _configuration_error(f"invalid {name}") from exc
    if not path.is_absolute():
        path = repo_root() / path
    try:
        path = path.resolve(strict=False)
    except OSError as exc:
        raise _configuration_error(f"invalid {name}", value=str(value)) from exc
    if must_exist and (not path.is_dir() or path.is_symlink()):
        raise _configuration_error(f"{name} must be an existing directory", path=str(path))
    return path


def _resolve_python(
    value: str | Path | None,
    *,
    environment: Path | None,
    allowed_python_roots: tuple[Path, ...] | None,
) -> str | None:
    if value in (None, ""):
        return None
    try:
        path = Path(value).expanduser()
    except (TypeError, ValueError) as exc:
        raise _configuration_error("invalid python executable") from exc
    if not path.is_absolute():
        path = repo_root() / path
    try:
        path = path.resolve(strict=False)
    except OSError as exc:
        raise _configuration_error("invalid python executable", value=str(value)) from exc
    if path.is_symlink() or not path.is_file():
        raise _configuration_error("python executable does not exist", path=str(path))
    # A Python executable explicitly paired with an environment must belong to
    # that environment.  This avoids accidentally launching a different
    # interpreter than the profile claims while still allowing an explicit
    # executable when no environment field is configured (e.g. tests).
    if environment is not None:
        try:
            path.relative_to(environment)
        except ValueError as exc:
            raise _configuration_error(
                "python executable is outside the configured runtime environment",
                executable=str(path),
                environment=str(environment),
            ) from exc
    elif allowed_python_roots:
        roots = tuple(root.resolve(strict=False) for root in allowed_python_roots)
        if not any(path == root or root in path.parents for root in roots):
            raise _configuration_error(
                "python executable is outside the allowlisted runtime roots",
                executable=str(path),
                allowed_roots=[str(root) for root in roots],
            )
    # Do not accept a path whose basename is an obvious non-Python launcher.
    # We still do not inspect or execute it here; WorkerSupervisor uses argv
    # without a shell and will report a typed startup error if it is invalid.
    if path.name.lower() not in {"python", "python.exe", "python3", "python3.exe"}:
        raise _configuration_error(
            "python executable must be named python/python3",
            executable=str(path),
        )
    return str(path)


def _validate_profile(profile: RuntimeProfile | Mapping[str, Any]) -> RuntimeProfile:
    try:
        selected = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
    except Exception as exc:
        raise _configuration_error("runtime profile metadata is malformed") from exc
    if selected.engine_id != ENGINE_ID:
        raise _configuration_error(
            "runtime profile is not bound to MiniMax Music 3",
            expected_engine_id=ENGINE_ID,
            engine_id=selected.engine_id,
        )
    if selected.execution_mode != "subprocess":
        raise _configuration_error(
            "MiniMax worker factory requires execution_mode=subprocess",
            execution_mode=selected.execution_mode,
        )
    if selected.runtime_kind not in MINIMAX_RUNTIME_KINDS:
        raise _configuration_error(
            "runtime profile runtime_kind is not allowlisted for MiniMax",
            runtime_kind=selected.runtime_kind,
            allowed_runtime_kinds=sorted(MINIMAX_RUNTIME_KINDS),
        )
    if selected.adapter_id not in MINIMAX_ADAPTER_IDS:
        raise _configuration_error(
            "runtime profile adapter_id is not allowlisted for MiniMax",
            adapter_id=selected.adapter_id,
            allowed_adapter_ids=sorted(MINIMAX_ADAPTER_IDS),
        )
    if selected.device_family.lower() != "cuda":
        raise _configuration_error(
            "MiniMax Music 3 requires a CUDA runtime profile",
            device_family=selected.device_family,
        )
    try:
        validate_cuda_device(selected.device)
        validate_dtype(selected.dtype)
    except ValueError as exc:
        raise _configuration_error(
            "MiniMax runtime profile has an invalid CUDA device or dtype",
            device=selected.device,
            dtype=selected.dtype,
        ) from exc
    if selected.resource_class.lower() != "gpu":
        raise _configuration_error(
            "MiniMax Music 3 requires a GPU resource class",
            resource_class=selected.resource_class,
        )
    return selected


def minimax_worker_factory(
    profile: RuntimeProfile | Mapping[str, Any],
    *,
    staging_root: str | Path | None = None,
    cwd: str | Path | None = None,
    model_path: str | Path | None = None,
    environment_root: str | Path | None = None,
    allowed_python_roots: tuple[str | Path, ...] | None = None,
    startup_timeout: float = 30.0,
    request_timeout: float = 1800.0,
    shutdown_timeout: float = 10.0,
    max_restarts: int = 1,
    auto_restart: bool = True,
) -> WorkerSupervisor:
    """Create the code-owned MiniMax WorkerSupervisor for one profile.

    The returned supervisor always launches ``python -m
    backend.workers.minimax_worker`` using an argv list.  ``environment`` and
    ``python_executable`` are profile data; they are validated before launch,
    and arbitrary command/shell fields are deliberately not accepted.
    """

    selected = _validate_profile(profile)
    root = repo_root().resolve()
    launch_cwd = _resolve_directory(cwd or root, name="worker cwd")
    launch_staging = _resolve_directory(
        staging_root or (root / "data" / "staging"),
        name="staging root",
        must_exist=False,
    )
    launch_staging.mkdir(parents=True, exist_ok=True)
    if launch_staging.is_symlink() or not launch_staging.is_dir():
        raise _configuration_error("staging root must be a real directory", path=str(launch_staging))

    configured_environment: Path | None = None
    if selected.environment:
        # A catalog may be bootstrapped before setup creates the worker
        # virtualenv.  Resolve the path now (without requiring existence) so
        # status remains side-effect free and ``start`` reports the actionable
        # WorkerUnavailableError from WorkerSupervisor.
        configured_environment = _resolve_directory(
            selected.environment,
            name="runtime environment",
            must_exist=False,
        )
        allowed_environment = environment_root or os.getenv("LOCALMUSICSTUDIO_MINIMAX_ENV_ROOT")
        if allowed_environment:
            allowed = _resolve_directory(
                allowed_environment,
                name="allowed runtime environment root",
                must_exist=False,
            )
        else:
            # The default environment is intentionally repository-local.  A
            # deployment may opt into another root explicitly through the
            # factory argument/environment variable above.
            allowed = (root / Path(worker_env_relative_path())).resolve(strict=False)
        try:
            configured_environment.relative_to(allowed)
        except ValueError as exc:
            raise _configuration_error(
                "runtime environment is outside the MiniMax allowlist",
                environment=str(configured_environment),
                allowed_root=str(allowed),
            ) from exc

    if allowed_python_roots is None:
        python_roots = (root, Path(sys.executable).resolve().parent)
    else:
        python_roots = tuple(_resolve_directory(item, name="allowed Python root") for item in allowed_python_roots)
    executable = _resolve_python(
        selected.python_executable,
        environment=configured_environment,
        allowed_python_roots=python_roots if configured_environment is None else None,
    )

    env: dict[str, str] = {
        # These values are consumed by the child handshake and cannot be
        # overridden by profile metadata or arbitrary user input.
        "LMS_WORKER_ENGINE_ID": ENGINE_ID,
        "LMS_WORKER_PROFILE_ID": selected.id,
        "LMS_WORKER_ADAPTER_ID": selected.adapter_id,
        "LMS_WORKER_STAGING_ROOT": str(launch_staging),
        # Some Windows embedded interpreters intentionally omit the current
        # directory from ``sys.path``.  Pin the code-owned checkout explicitly
        # so ``python -m backend.workers.minimax_worker`` resolves the worker
        # package without relying on a shell or mutable user path.
        "PYTHONPATH": os.pathsep.join(
            item for item in (str(root), os.environ.get("PYTHONPATH", "")) if item
        ),
    }
    if model_path is not None:
        model = Path(model_path).expanduser()
        if not model.is_absolute():
            model = root / model
        env["MINIMAX_MODEL_PATH"] = str(model.resolve(strict=False))

    # Never pass worker_command or a shell flag: the supervisor's fixed module
    # command is the only process entrypoint for production MiniMax workers.
    return WorkerSupervisor(
        selected,
        cwd=launch_cwd,
        env=env,
        startup_timeout=max(0.1, float(startup_timeout)),
        request_timeout=max(0.1, float(request_timeout)),
        shutdown_timeout=max(0.1, float(shutdown_timeout)),
        max_restarts=max(0, int(max_restarts)),
        auto_restart=bool(auto_restart),
        worker_module=DEFAULT_WORKER_MODULE,
        staging_root=launch_staging,
    )


def ace_step_worker_factory(
    profile: RuntimeProfile | Mapping[str, Any],
    *,
    staging_root: str | Path | None = None,
    cwd: str | Path | None = None,
    model_path: str | Path | None = None,
    environment_root: str | Path | None = None,
    allowed_python_roots: tuple[str | Path, ...] | None = None,
    startup_timeout: float = 30.0,
    request_timeout: float = 1800.0,
    shutdown_timeout: float = 10.0,
    max_restarts: int = 1,
    auto_restart: bool = True,
) -> WorkerSupervisor:
    """Create the code-owned ACE-Step 1.5 subprocess binding.

    ACE-Step intentionally uses a dedicated environment and native PyTorch
    execution.  The worker module is fixed and no vLLM/command override is
    accepted.  Model locations are resolved by the child from the selected
    catalog installation; ``model_path`` is only a backwards-compatible
    explicit environment override for local deployments.
    """

    selected = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
    if selected.engine_id != ACE_ENGINE_ID:
        raise _configuration_error(
            "runtime profile is not bound to ACE-Step 1.5",
            expected_engine_id=ACE_ENGINE_ID,
            engine_id=selected.engine_id,
        )
    if selected.execution_mode != "subprocess":
        raise _configuration_error(
            "ACE-Step worker factory requires execution_mode=subprocess",
            execution_mode=selected.execution_mode,
        )
    if selected.runtime_kind not in ACE_RUNTIME_KINDS:
        raise _configuration_error(
            "runtime profile runtime_kind is not allowlisted for ACE-Step",
            runtime_kind=selected.runtime_kind,
            allowed_runtime_kinds=sorted(ACE_RUNTIME_KINDS),
        )
    if selected.adapter_id not in ACE_ADAPTER_IDS:
        raise _configuration_error(
            "runtime profile adapter_id is not allowlisted for ACE-Step",
            adapter_id=selected.adapter_id,
            allowed_adapter_ids=sorted(ACE_ADAPTER_IDS),
        )
    if selected.device_family.lower() != "cuda":
        raise _configuration_error(
            "ACE-Step 1.5 requires a CUDA runtime profile",
            device_family=selected.device_family,
        )
    if selected.resource_class.lower() != "gpu":
        raise _configuration_error(
            "ACE-Step 1.5 requires a GPU resource class",
            resource_class=selected.resource_class,
        )
    try:
        validate_cuda_device(selected.device)
        validate_dtype(selected.dtype)
    except ValueError as exc:
        raise _configuration_error(
            "ACE-Step runtime profile has an invalid CUDA device or dtype",
            device=selected.device,
            dtype=selected.dtype,
        ) from exc

    root = repo_root().resolve()
    launch_cwd = _resolve_directory(cwd or root, name="worker cwd")
    launch_staging = _resolve_directory(
        staging_root or (root / "data" / "staging"),
        name="staging root",
        must_exist=False,
    )
    launch_staging.mkdir(parents=True, exist_ok=True)
    if launch_staging.is_symlink() or not launch_staging.is_dir():
        raise _configuration_error("staging root must be a real directory", path=str(launch_staging))

    configured_environment: Path | None = None
    if selected.environment:
        configured_environment = _resolve_directory(
            selected.environment,
            name="runtime environment",
            must_exist=False,
        )
    else:
        configured_environment = (root / ACE_WORKER_ENV_DIR).resolve(strict=False)
    allowed_environment_raw = environment_root or os.getenv("LOCALMUSICSTUDIO_ACE_ENV_ROOT")
    allowed_environment = (
        _resolve_directory(allowed_environment_raw, name="allowed runtime environment root", must_exist=False)
        if allowed_environment_raw
        else (root / ACE_WORKER_ENV_DIR).resolve(strict=False)
    )
    try:
        configured_environment.relative_to(allowed_environment)
    except ValueError as exc:
        raise _configuration_error(
            "runtime environment is outside the ACE-Step allowlist",
            environment=str(configured_environment),
            allowed_root=str(allowed_environment),
        ) from exc

    if allowed_python_roots is None:
        python_roots = (root, Path(sys.executable).resolve().parent)
    else:
        python_roots = tuple(_resolve_directory(item, name="allowed Python root") for item in allowed_python_roots)
    executable = _resolve_python(
        selected.python_executable,
        environment=(configured_environment if selected.environment else None),
        allowed_python_roots=python_roots if selected.environment is None else None,
    )

    env: dict[str, str] = {
        "LMS_WORKER_ENGINE_ID": ACE_ENGINE_ID,
        "LMS_WORKER_PROFILE_ID": selected.id,
        "LMS_WORKER_ADAPTER_ID": selected.adapter_id,
        "LMS_WORKER_STAGING_ROOT": str(launch_staging),
        "PYTHONPATH": os.pathsep.join(item for item in (str(root), os.environ.get("PYTHONPATH", "")) if item),
    }
    if model_path is not None:
        model = Path(model_path).expanduser()
        if not model.is_absolute():
            model = root / model
        env["ACESTEP_MODEL_PATH"] = str(model.resolve(strict=False))
    return WorkerSupervisor(
        selected,
        cwd=launch_cwd,
        env=env,
        startup_timeout=max(0.1, float(startup_timeout)),
        request_timeout=max(0.1, float(request_timeout)),
        shutdown_timeout=max(0.1, float(shutdown_timeout)),
        max_restarts=max(0, int(max_restarts)),
        auto_restart=bool(auto_restart),
        worker_module=ACE_WORKER_MODULE,
        staging_root=launch_staging,
    )


def default_runtime_worker_factory(
    profile: RuntimeProfile | Mapping[str, Any],
    **kwargs: Any,
) -> WorkerSupervisor:
    """Dispatch only between the code-owned production engine bindings."""

    selected = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
    if selected.engine_id in {"yue2", "sheetsage2"}:
        from .composition.runtime import yue_worker_factory
        return yue_worker_factory(selected, **kwargs)
    if selected.engine_id in {"auk", "audio-tools"}:
        from .audio_edit.runtime import audio_worker_factory
        return audio_worker_factory(selected, **kwargs)
    if selected.engine_id == "ace-music-v1-flash":
        from .acemusic_flash.runtime import acemusic_worker_factory
        return acemusic_worker_factory(selected, **kwargs)
    if selected.engine_id == ACE_ENGINE_ID:
        return ace_step_worker_factory(selected, **kwargs)
    if selected.engine_id == ENGINE_ID:
        return minimax_worker_factory(selected, **kwargs)
    raise _configuration_error(
        "no code-owned worker factory is registered for this engine",
        engine_id=selected.engine_id,
    )


# Stable descriptive aliases used by app wiring and embedding callers.
create_minimax_worker = minimax_worker_factory
create_ace_step_worker = ace_step_worker_factory


__all__ = [
    "MINIMAX_RUNTIME_KINDS",
    "MINIMAX_ADAPTER_IDS",
    "DEFAULT_WORKER_MODULE",
    "ACE_ENGINE_ID",
    "ACE_RUNTIME_PROFILE_ID",
    "ACE_RUNTIME_ADAPTER_ID",
    "ACE_RUNTIME_KIND",
    "ACE_WORKER_ENV_DIR",
    "ACE_WORKER_ENV_VAR",
    "ACE_WORKER_ENV_PATH_VAR",
    "ACE_WORKER_MODULE",
    "ACE_RUNTIME_KINDS",
    "ACE_ADAPTER_IDS",
    "MiniMaxWorkerConfigurationError",
    "minimax_worker_factory",
    "ace_step_worker_factory",
    "default_runtime_worker_factory",
    "create_minimax_worker",
    "create_ace_step_worker",
]
