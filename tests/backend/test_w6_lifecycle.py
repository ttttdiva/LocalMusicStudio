"""W6 lifecycle regression coverage for isolated workers and residency."""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from typing import Any, Mapping

import pytest

from backend.domain_store import DomainStore
from backend.engine_contracts import RuntimeProfile
from backend.runtime_api import RuntimeManager
from backend.runtime_protocol import ProtocolEOFError, ProtocolTimeoutError
from backend.worker_supervisor import (
    WorkerStatus,
    WorkerSupervisor,
    WorkerSupervisorError,
)


def _profile(profile_id: str, engine_id: str, **updates: Any) -> RuntimeProfile:
    payload: dict[str, Any] = {
        "id": profile_id,
        "engine_id": engine_id,
        "adapter_id": f"{engine_id}.adapter",
        "device_family": "cpu",
        "device": "cpu",
        "dtype": "float32",
        "memory_mode": "none",
        "execution_mode": "subprocess",
        "runtime_kind": "test",
        "resource_class": "cpu",
    }
    payload.update(updates)
    return RuntimeProfile.model_validate(payload)


_LIFECYCLE_WORKER = r'''
import os
import sys
import time

from backend.runtime_protocol import MessageType, decode_message, encode_message, make_message

ENGINE_ID = os.environ["LMS_WORKER_ENGINE_ID"]
PROFILE_ID = os.environ["LMS_WORKER_PROFILE_ID"]
ADAPTER_ID = os.environ["LMS_WORKER_ADAPTER_ID"]
MODE = sys.argv[1]


def emit(message):
    sys.stdout.buffer.write(encode_message(message))
    sys.stdout.buffer.flush()


def identity():
    return {
        "engine_id": ENGINE_ID,
        "profile_id": PROFILE_ID,
        "adapter_id": ADAPTER_ID,
        "protocol_version": 1,
        "worker_kind": "w6-test",
        "runtime_identity": {"worker": "w6-test"},
        "capabilities": {"supports_terminate": True},
    }


emit(make_message(MessageType.HELLO, payload=identity()))
for raw in sys.stdin.buffer:
    message = decode_message(raw)
    if message.type is MessageType.HELLO_ACK:
        ready_identity = identity()
        # ReadyPayload intentionally has a narrower closed-world schema;
        # worker_kind is carried in the nested runtime identity/HELLO only.
        ready_identity.pop("worker_kind", None)
        emit(make_message(MessageType.READY, request_id=message.request_id, payload=ready_identity))
    elif message.type is MessageType.LOAD:
        if MODE == "error":
            emit(make_message(
                MessageType.ERROR,
                request_id=message.request_id,
                payload={
                    "code": "child_load_failed",
                    "message": "the child rejected this model",
                    "details": {
                        "status": "error",
                        "stage": "load",
                        "device": "cpu",
                        "memory_mode": "none",
                        "nested": {"reason": "bad-checkpoint"},
                    },
                },
            ))
        elif MODE == "timeout":
            # The supervisor's bounded request timeout must terminate this
            # still-running child rather than classify it as a request ERROR.
            time.sleep(60)
        elif MODE == "eof":
            raise SystemExit(0)
        else:
            emit(make_message(MessageType.LOADED, request_id=message.request_id, payload={"loaded": True}))
    elif message.type is MessageType.UNLOAD:
        emit(make_message(MessageType.UNLOADED, request_id=message.request_id, payload={"loaded": False}))
    elif message.type is MessageType.SHUTDOWN:
        emit(make_message(MessageType.SHUTDOWN_ACK, request_id=message.request_id, payload={"shutdown": True}))
        break
'''


def _worker_command(tmp_path: Path, mode: str) -> tuple[list[str], Path]:
    script = tmp_path / f"w6_lifecycle_worker_{mode}.py"
    script.write_text(textwrap.dedent(_LIFECYCLE_WORKER), encoding="utf-8")
    return [sys.executable, str(script), mode], script


def _supervisor_for_child(tmp_path: Path, mode: str, *, request_timeout: float = 1.0) -> WorkerSupervisor:
    profile = _profile("w6-child", "w6-child-engine")
    command, _ = _worker_command(tmp_path, mode)
    repo_root = Path(__file__).resolve().parents[2]
    inherited_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath = str(repo_root)
    if inherited_pythonpath:
        pythonpath = os.pathsep.join((pythonpath, inherited_pythonpath))
    return WorkerSupervisor(
        profile,
        worker_command=command,
        cwd=repo_root,
        env={"PYTHONPATH": pythonpath},
        startup_timeout=3.0,
        request_timeout=request_timeout,
        shutdown_timeout=1.0,
        staging_root=tmp_path / "staging",
    )


def test_child_load_error_keeps_supervisor_ready_and_preserves_details(tmp_path: Path) -> None:
    supervisor = _supervisor_for_child(tmp_path, "error")
    try:
        started = supervisor.start()
        pid = started["pid"]
        with pytest.raises(WorkerSupervisorError) as exc_info:
            supervisor.load({})

        error = exc_info.value
        assert error.code == "child_load_failed"
        assert error.details["stage"] == "load"
        assert error.details["device"] == "cpu"
        assert error.details["details"]["nested"] == {"reason": "bad-checkpoint"}
        status = supervisor.status_dict()
        assert status["state"] == "ready"
        assert status["pid"] == pid
        assert status["last_error"]["code"] == "child_load_failed"
        assert status["last_error"]["details"]["memory_mode"] == "none"
        assert supervisor.process is not None
        assert supervisor.process.poll() is None
    finally:
        supervisor.stop()


@pytest.mark.parametrize(
    ("mode", "error_type", "state"),
    [
        ("timeout", ProtocolTimeoutError, "unavailable"),
        ("eof", ProtocolEOFError, "crashed"),
    ],
)
def test_true_load_timeout_or_eof_terminates_child(
    tmp_path: Path,
    mode: str,
    error_type: type[BaseException],
    state: str,
) -> None:
    supervisor = _supervisor_for_child(tmp_path, mode, request_timeout=0.2)
    try:
        supervisor.start()
        with pytest.raises(error_type):
            supervisor.load({})
        status = supervisor.status_dict()
        assert status["state"] == state
        assert status["pid"] is None
        assert supervisor.process is None
    finally:
        supervisor.stop()


class _ManagerSupervisor:
    """Small in-memory supervisor double that mirrors protocol state edges."""

    def __init__(self, profile: RuntimeProfile, *, load_error: BaseException | None = None, pid: int) -> None:
        self.profile_id = profile.id
        self.engine_id = profile.engine_id
        self._status = WorkerStatus(
            profile_id=profile.id,
            engine_id=profile.engine_id,
            state="stopped",
            pid=None,
            last_pid=pid,
            instance_id=f"instance-{profile.id}",
            capabilities={"supports_terminate": True},
        )
        self._pid = pid
        self.load_error = load_error
        self.calls: list[str] = []
        self.stop_calls = 0

    @property
    def status(self) -> WorkerStatus:
        return WorkerStatus(**self._status.as_dict())

    def status_dict(self) -> dict[str, Any]:
        return self._status.as_dict()

    def start(self) -> dict[str, Any]:
        self.calls.append("start")
        self._status.state = "ready"
        self._status.pid = self._pid
        self._status.last_pid = self._pid
        return self.status_dict()

    def load(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append("load")
        self._status.state = "ready"
        if self.load_error is not None:
            error = self.load_error
            self._status.last_error = {
                "code": getattr(error, "code", "runtime_worker_error"),
                "message": str(error),
                "details": dict(getattr(error, "details", {}) or {}),
            }
            raise error
        installation = dict((payload or {}).get("installation") or {})
        identity = installation.get("identity")
        identity = identity if isinstance(identity, Mapping) else {}
        model_id = installation.get("model_id") or identity.get("model_id")
        return {
            "loaded": True,
            "pid": self._pid,
            "runtime_identity": {"model_id": model_id} if model_id is not None else {},
        }

    def unload(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append("unload")
        self._status.state = "ready"
        return {"loaded": False, "pid": self._pid}

    def stop(self) -> dict[str, Any]:
        self.calls.append("stop")
        self.stop_calls += 1
        self._status.state = "stopped"
        self._status.pid = None
        self._status.last_pid = self._pid
        return self.status_dict()


def _catalog_with_profile_and_installation(
    tmp_path: Path,
    profile: RuntimeProfile,
    *,
    installation_id: str,
) -> DomainStore:
    store = DomainStore(tmp_path / "state.sqlite3")
    store.create_runtime_profile(profile)
    store.create_model_installation(
        id=installation_id,
        engine_id=profile.engine_id,
        model_id=f"{profile.engine_id}/model",
        source="local",
        is_default=True,
    )
    return store


def test_request_scoped_load_error_persists_ready_unloaded_and_status_is_read_only(tmp_path: Path) -> None:
    profile = _profile("w6-request", "w6-request-engine")
    store = _catalog_with_profile_and_installation(tmp_path, profile, installation_id="w6-request-installation")
    child_error = WorkerSupervisorError(
        "checkpoint validation failed",
        details={"status": "error", "stage": "load", "device": "cpu", "memory_mode": "none"},
    )
    child_error.code = "child_checkpoint_invalid"
    supervisor = _ManagerSupervisor(profile, load_error=child_error, pid=7001)
    manager = RuntimeManager(
        domain_store=store,
        staging_root=tmp_path / "staging",
        worker_factory=lambda _profile: supervisor,
    )
    try:
        with pytest.raises(WorkerSupervisorError) as exc_info:
            manager.load(profile.id)
        assert exc_info.value.code == "child_checkpoint_invalid"
        before = store.latest_runtime_instance(profile.id)
        assert before is not None
        assert before["state"] == "ready_unloaded"
        assert before["error"]["code"] == "child_checkpoint_invalid"
        assert before["error"]["details"]["stage"] == "load"
        assert manager._loaded == set()

        projected = manager.status(profile.id)
        assert projected["available"] is True
        assert projected["status"]["state"] == "ready_unloaded"
        assert projected["status"]["worker_state"] == "ready"
        after = store.latest_runtime_instance(profile.id)
        assert after is not None
        assert after["state"] == "ready_unloaded"
        assert after["error"]["code"] == "child_checkpoint_invalid"
        assert supervisor.stop_calls == 0
    finally:
        manager.close()


def _gpu_profile(profile_id: str, engine_id: str) -> RuntimeProfile:
    return _profile(
        profile_id,
        engine_id,
        adapter_id=f"{engine_id}.adapter",
        device_family="cuda",
        device="cuda:0",
        dtype="float32",
        memory_mode="full",
        runtime_kind="test",
        resource_class="gpu",
    )


def test_cross_engine_same_gpu_resident_handoff_unloads_then_stops_durably(tmp_path: Path) -> None:
    first_profile = _gpu_profile("w6-engine-one", "w6-engine-one")
    second_profile = _gpu_profile("w6-engine-two", "w6-engine-two")
    store = DomainStore(tmp_path / "state.sqlite3")
    for profile, installation_id in (
        (first_profile, "w6-engine-one-installation"),
        (second_profile, "w6-engine-two-installation"),
    ):
        store.create_runtime_profile(profile)
        store.create_model_installation(
            id=installation_id,
            engine_id=profile.engine_id,
            model_id=f"{profile.engine_id}/model",
            source="local",
            is_default=True,
        )
    supervisors = {
        first_profile.id: _ManagerSupervisor(first_profile, pid=7101),
        second_profile.id: _ManagerSupervisor(second_profile, pid=7102),
    }
    manager = RuntimeManager(
        domain_store=store,
        staging_root=tmp_path / "staging",
        worker_factory=lambda profile: supervisors[profile.id],
    )
    try:
        manager.load(first_profile.id)
        manager.load(second_profile.id)

        first = supervisors[first_profile.id]
        assert first.calls == ["start", "load", "unload", "stop"]
        first_instance = store.latest_runtime_instance(first_profile.id)
        assert first_instance is not None
        assert first_instance["state"] == "stopped"
        assert [event["state"] for event in store.list_runtime_instance_events(first_instance["instance_id"])] == [
            "ready_unloaded",
            "ready_loaded",
            "unloading",
            "ready_unloaded",
            "stopped",
        ]
        second_instance = store.latest_runtime_instance(second_profile.id)
        assert second_instance is not None
        assert second_instance["state"] == "ready_loaded"
    finally:
        manager.close()


def test_same_profile_reload_does_not_handoff_its_own_resident(tmp_path: Path) -> None:
    profile = _gpu_profile("w6-same-profile", "w6-same-engine")
    store = _catalog_with_profile_and_installation(tmp_path, profile, installation_id="w6-same-installation")
    supervisor = _ManagerSupervisor(profile, pid=7201)
    manager = RuntimeManager(
        domain_store=store,
        staging_root=tmp_path / "staging",
        worker_factory=lambda _profile: supervisor,
    )
    try:
        manager.load(profile.id)
        manager.load(profile.id)
        assert supervisor.calls == ["start", "load", "start", "load"]
        assert supervisor.stop_calls == 0
        instance = store.latest_runtime_instance(profile.id)
        assert instance is not None
        assert instance["state"] == "ready_loaded"
    finally:
        manager.close()
