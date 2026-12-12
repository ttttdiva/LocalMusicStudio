from __future__ import annotations

from pathlib import Path

import pytest

from backend.engine_contracts import RuntimeProfile
from backend.errors import BackendError
from backend.runtime_api import RuntimeManager
from backend.worker_supervisor import WorkerBusyError, WorkerStatus


def _profile(profile_id: str, engine_id: str) -> RuntimeProfile:
    return RuntimeProfile(
        id=profile_id,
        engine_id=engine_id,
        adapter_id=f"{engine_id}.native",
        device_family="cuda",
        device="cuda",
        dtype="bfloat16",
        memory_mode="full",
        execution_mode="subprocess",
        runtime_kind=engine_id,
        capabilities={"supports_terminate": True},
    )


class _Store:
    def __init__(self, profiles: dict[str, RuntimeProfile]) -> None:
        self.profiles = profiles

    def get_runtime_profile(self, profile_id: str) -> dict[str, object]:
        return self.profiles[profile_id].model_dump(mode="json")


class _Supervisor:
    def __init__(self, profile: RuntimeProfile, *, active: str | None = None) -> None:
        self.profile_id = profile.id
        self._status = WorkerStatus(
            profile_id=profile.id,
            engine_id=profile.engine_id,
            state="ready",
            pid=123,
            instance_id=f"instance-{profile.id}",
            active_run_id=active,
        )
        self.unload_calls: list[dict[str, object]] = []

    @property
    def status(self) -> WorkerStatus:
        return WorkerStatus(**self._status.as_dict())

    def status_dict(self) -> dict[str, object]:
        return self._status.as_dict()

    def unload(self, payload: dict[str, object] | None = None) -> dict[str, object]:
        self.unload_calls.append(dict(payload or {}))
        self._status.state = "ready"
        return {"loaded": False, "pid": self._status.pid}


def test_resident_switch_unloads_idle_worker_on_same_gpu(tmp_path: Path) -> None:
    p1 = _profile("profile-one", "engine-one")
    p2 = _profile("profile-two", "engine-two")
    store = _Store({p1.id: p1, p2.id: p2})
    manager = RuntimeManager(domain_store=store, staging_root=tmp_path / "staging", worker_factory=lambda profile: None)
    first = _Supervisor(p1)
    manager._supervisors[p1.id] = first
    manager._loaded.add(p1.id)
    manager._loaded_pids[p1.id] = 123
    manager._ensure_resident_exclusive(p2)
    assert len(first.unload_calls) == 1
    assert p1.id not in manager._loaded


def test_resident_switch_refuses_active_worker(tmp_path: Path) -> None:
    p1 = _profile("profile-one", "engine-one")
    p2 = _profile("profile-two", "engine-two")
    store = _Store({p1.id: p1, p2.id: p2})
    manager = RuntimeManager(domain_store=store, staging_root=tmp_path / "staging", worker_factory=lambda profile: None)
    active = _Supervisor(p1, active="run-active")
    manager._supervisors[p1.id] = active
    manager._loaded.add(p1.id)
    with pytest.raises(WorkerBusyError, match="resident"):
        manager._ensure_resident_exclusive(p2)
    assert active.unload_calls == []
