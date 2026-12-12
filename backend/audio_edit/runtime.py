"""Allowlisted subprocess launchers for audio editors."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from ..config import repo_root
from ..engine_contracts import RuntimeProfile
from ..schemas import validate_cuda_device
from ..worker_supervisor import WorkerSupervisor, WorkerUnavailableError


def audio_worker_factory(profile: RuntimeProfile, *, staging_root: str | Path | None = None, **_kwargs) -> WorkerSupervisor:
    root = repo_root().resolve()
    if profile.engine_id not in {"auk", "audio-tools"} or profile.runtime_kind != profile.engine_id or profile.adapter_id != f"{profile.engine_id}.native" or profile.execution_mode != "subprocess":
        raise WorkerUnavailableError("Invalid audio runtime profile")
    selected = profile.model_copy(deep=True)
    if profile.engine_id == "auk":
        validate_cuda_device(profile.device)
        if profile.device_family != "cuda" or profile.resource_class != "gpu" or not profile.exclusive_device or profile.dtype not in {"bfloat16", "float16", "float32"}:
            raise WorkerUnavailableError("AuK requires an exclusive CUDA GPU profile")
        allowed = Path(os.getenv("AUK_WORKER_ENV", str(root / ".venv-auk"))).expanduser().absolute()
        environment = Path(profile.environment or allowed).expanduser().absolute()
        if environment != allowed:
            raise WorkerUnavailableError("AuK environment must equal the deployment-configured AUK_WORKER_ENV")
        candidates = (environment / "Scripts" / "python.exe", environment / "bin" / "python")
        executable = next((p for p in candidates if p.is_file()), None)
        if executable is None: raise WorkerUnavailableError("AuK worker environment is missing; run scripts/setup_auk.py")
        if profile.python_executable and Path(profile.python_executable).absolute() != executable.absolute():
            raise WorkerUnavailableError("AuK interpreter must belong to its configured environment")
        selected.environment = str(environment)
        selected.python_executable = str(executable)
    else:
        if profile.device != "cpu" or profile.device_family != "cpu" or profile.resource_class != "cpu":
            raise WorkerUnavailableError("Audio Tools must use a CPU profile")
        if profile.python_executable and Path(profile.python_executable).resolve() != Path(sys.executable).resolve():
            raise WorkerUnavailableError("Audio Tools uses the API interpreter")
        selected.environment = None
        selected.python_executable = sys.executable
    stage = Path(staging_root or root / "data" / "staging").resolve()
    return WorkerSupervisor(selected, cwd=root, worker_module="backend.workers.audio_worker", staging_root=stage,
        startup_timeout=30, request_timeout=3600, shutdown_timeout=10, auto_restart=False,
        env={"LMS_WORKER_ENGINE_ID": profile.engine_id, "LMS_WORKER_PROFILE_ID": profile.id,
             "LMS_WORKER_ADAPTER_ID": profile.adapter_id, "LMS_WORKER_STAGING_ROOT": str(stage),
             "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
