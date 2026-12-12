"""Code-owned WorkerSupervisor binding for the ACE Music v1 Flash bridge."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import repo_root
from ..engine_contracts import RuntimeProfile
from ..schemas import validate_cuda_device
from ..worker_supervisor import WorkerSupervisor, WorkerUnavailableError
from . import paths as flash


def acemusic_worker_factory(profile: RuntimeProfile, *, staging_root: str | Path | None = None,
                            **_: Any) -> WorkerSupervisor:
    """The bridge worker runs in the control-plane interpreter.

    It needs only the standard library, soundfile and numpy; the CUDA model
    stack lives in the official runtime under ``.runtime/acemusic``.  No
    command or interpreter is taken from profile data.
    """
    if (profile.engine_id != flash.ENGINE_ID or profile.adapter_id != flash.ADAPTER_ID
            or profile.runtime_kind != flash.RUNTIME_KIND or profile.execution_mode != "subprocess"):
        raise WorkerUnavailableError("Invalid ACE Music v1 Flash runtime profile")
    validate_cuda_device(profile.device)
    if profile.device_family != "cuda" or profile.resource_class != "gpu" or not profile.exclusive_device:
        raise WorkerUnavailableError("ACE Music v1 Flash requires an exclusive CUDA runtime profile")
    if profile.environment or profile.python_executable:
        raise WorkerUnavailableError("The ACE Music bridge worker does not accept a custom interpreter")
    root = repo_root().resolve()
    stage = Path(staging_root or root / "data" / "staging").resolve()
    stage.mkdir(parents=True, exist_ok=True)
    selected = profile.model_copy(update={"python_executable": None, "environment": None})
    return WorkerSupervisor(
        selected,
        cwd=root,
        worker_module=flash.WORKER_MODULE,
        staging_root=stage,
        # LOAD may include the first model warmup; EXECUTE covers a song up
        # to 10 minutes.  Graceful service shutdown waits up to 60 s.
        startup_timeout=45,
        request_timeout=7200,
        shutdown_timeout=90,
        auto_restart=False,
        env={
            "LMS_WORKER_STAGING_ROOT": str(stage),
            "PYTHONPATH": str(root),
            "PYTHONIOENCODING": "utf-8",
        },
    )


__all__ = ["acemusic_worker_factory"]
