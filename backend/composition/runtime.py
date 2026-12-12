"""Isolated allowlisted interpreters; model dependencies never enter the API."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from ..config import repo_root
from .runtime_paths import (
    MANAGED_WINDOWS_PYTHON_SHA256,
    MANAGED_WINDOWS_PYTHON_BUILD,
    SHEETSAGE2_LEGACY_ENV,
    YUE2_LEGACY_ENV,
    sheetsage2_windows_paths,
    worker_environment,
    yue2_windows_paths,
)
from ..worker_supervisor import WorkerSupervisor, WorkerUnavailableError
from ..schemas import validate_cuda_device


def _legacy_default_profile(profile, root: Path, *, worker_env_override: str | None):
    """Translate only the persisted canonical Windows default in memory."""

    engine = profile.engine_id
    if os.name != "nt" or engine not in {"sheetsage2", "yue2"} or profile.id != f"{engine}.cuda" or worker_env_override:
        return profile
    legacy_relative = SHEETSAGE2_LEGACY_ENV if engine == "sheetsage2" else YUE2_LEGACY_ENV
    legacy_environment = (root / legacy_relative).resolve()
    legacy_python = (legacy_environment / "Scripts" / "python.exe").resolve()
    try:
        profile_environment = Path(profile.environment).expanduser().resolve() if profile.environment else None
        profile_python = Path(profile.python_executable).expanduser().resolve() if profile.python_executable else None
    except (OSError, RuntimeError, TypeError, ValueError):
        return profile
    if profile_environment != legacy_environment or profile_python not in {None, legacy_python}:
        return profile
    if engine == "sheetsage2":
        _, managed_environment, _ = sheetsage2_windows_paths(root)
    else:
        _, managed_environment, _ = yue2_windows_paths(root)
    return profile.model_copy(update={"environment": str(managed_environment), "python_executable": None})


def _validate_managed_sheetsage2_python(executable: Path, expected_base: Path) -> None:
    child_env = os.environ.copy()
    child_env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    identity_script = (
        "import json,sys; "
        "print(json.dumps({'version': '.'.join(map(str, sys.version_info[:3])), "
        "'implementation': sys.implementation.name, 'base_prefix': sys.base_prefix}))"
    )
    try:
        result = subprocess.run(
            [str(executable), "-I", "-B", "-c", identity_script],
            check=True,
            capture_output=True,
            text=True,
            env=child_env,
        )
        identity = json.loads(result.stdout)
        actual_base = Path(identity["base_prefix"]).resolve()
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise WorkerUnavailableError("Managed SheetSage2 Python could not be verified") from exc
    if identity.get("implementation") != "cpython" or identity.get("version") != "3.11.17" or actual_base != expected_base.resolve():
        raise WorkerUnavailableError("Managed SheetSage2 requires Python 3.11.17 at its pinned base")


def _validate_managed_yue2_python(executable: Path, expected_base: Path) -> None:
    marker_path = expected_base / "BUILD"
    try:
        build_marker = marker_path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise WorkerUnavailableError("Managed YuE2 Python BUILD marker is missing or unreadable") from exc
    if build_marker != MANAGED_WINDOWS_PYTHON_BUILD:
        raise WorkerUnavailableError("Managed YuE2 Python BUILD marker does not match 20261021")
    base_python = expected_base / "python.exe"
    try:
        base_digest = hashlib.sha256(base_python.read_bytes()).hexdigest()
    except OSError as exc:
        raise WorkerUnavailableError("Managed YuE2 Python base is missing or unreadable") from exc
    if base_digest != MANAGED_WINDOWS_PYTHON_SHA256:
        raise WorkerUnavailableError("Managed YuE2 Python base checksum does not match")
    child_env = os.environ.copy()
    child_env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
    })
    identity_script = (
        "import json,platform,sys; "
        "print(json.dumps({'version': '.'.join(map(str, sys.version_info[:3])), "
        "'implementation': sys.implementation.name, 'base_prefix': sys.base_prefix, "
        "'build': platform.python_build()[1]}))"
    )
    try:
        result = subprocess.run(
            [str(executable), "-I", "-B", "-c", identity_script],
            check=True,
            capture_output=True,
            text=True,
            env=child_env,
        )
        identity = json.loads(result.stdout)
        actual_base = Path(identity["base_prefix"]).resolve()
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise WorkerUnavailableError("Managed YuE2 Python could not be verified") from exc
    build = identity.get("build")
    month = int(MANAGED_WINDOWS_PYTHON_BUILD[4:6])
    month_name = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[month - 1]
    expected_build_prefix = [month_name, f"{int(MANAGED_WINDOWS_PYTHON_BUILD[6:8]):02d}", MANAGED_WINDOWS_PYTHON_BUILD[:4]]
    if (
        identity.get("implementation") != "cpython"
        or identity.get("version") != "3.11.17"
        or not isinstance(build, str)
        or build.split()[:3] != expected_build_prefix
        or actual_base != expected_base.resolve()
    ):
        raise WorkerUnavailableError("Managed YuE2 requires CPython 3.11.17 build 20261021 at its pinned base")


def yue_worker_factory(profile, *, staging_root=None, **kwargs):
    root = repo_root().resolve()
    engine = profile.engine_id
    if engine not in {"yue2", "sheetsage2"} or profile.adapter_id != f"{engine}.native" or profile.runtime_kind != engine or profile.execution_mode != "subprocess":
        raise WorkerUnavailableError("Invalid YuE2 runtime profile")
    validate_cuda_device(profile.device)
    if profile.device_family != "cuda" or profile.resource_class != "gpu" or not profile.exclusive_device:
        raise WorkerUnavailableError("YuE2/SheetSage2 require an exclusive CUDA runtime")
    expected_dtype = "bfloat16" if engine == "yue2" else "float32"
    if profile.dtype != expected_dtype or profile.memory_mode != "full" or profile.max_concurrency != 1:
        raise WorkerUnavailableError(f"{engine} supports dtype={expected_dtype}, memory_mode=full and one concurrent run")
    worker_env_override = os.getenv(f"{engine.upper()}_WORKER_ENV")
    profile = _legacy_default_profile(profile, root, worker_env_override=worker_env_override)
    environment = worker_environment(engine, root).resolve()
    if profile.environment and Path(profile.environment).resolve() != environment:
        raise WorkerUnavailableError("Worker environment differs from deployment configuration")
    executable = next((environment / p for p in ("Scripts/python.exe", "bin/python") if (environment / p).is_file()), None)
    if executable is None: raise WorkerUnavailableError("Run scripts/setup_yue2.py to install the isolated runtime")
    if profile.python_executable and Path(profile.python_executable).resolve() != executable:
        raise WorkerUnavailableError("Interpreter must belong to the configured environment")
    if engine == "sheetsage2" and os.name == "nt" and not worker_env_override:
        base, managed_environment, _ = sheetsage2_windows_paths(root)
        if environment != managed_environment:
            raise WorkerUnavailableError("Managed SheetSage2 environment differs from its pinned path")
        _validate_managed_sheetsage2_python(executable, base)
    if engine == "yue2" and os.name == "nt" and not worker_env_override:
        base, managed_environment, _ = yue2_windows_paths(root)
        if environment != managed_environment:
            raise WorkerUnavailableError("Managed YuE2 environment differs from its pinned path")
        _validate_managed_yue2_python(executable, base)
    stage = Path(staging_root or root / "data/staging").resolve()
    selected = profile.model_copy(update={"environment": str(environment), "python_executable": str(executable)})
    return WorkerSupervisor(selected, cwd=root, worker_module="backend.workers.yue2_worker", staging_root=stage,
        startup_timeout=45, request_timeout=7200, shutdown_timeout=10, auto_restart=False,
        env={"LMS_WORKER_STAGING_ROOT": str(stage), "PYTHONPATH": str(root),
             "HF_HOME": str(root / ".cache/huggingface"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
