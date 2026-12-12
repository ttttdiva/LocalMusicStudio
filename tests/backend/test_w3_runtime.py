"""W3 process/runtime protocol integration tests (real child process)."""

from __future__ import annotations

import sqlite3
import threading
import time
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import AppSettings, ENGINE_ID, MODEL_ID, MODEL_INSTALLATION_ID
from backend.engine_contracts import RuntimeProfile
from backend.history import HistoryStore
from backend.queue import GenerationQueue
from backend.domain_store import DomainStore
from backend.resource_scheduler import ResourceScheduler, ResourceUnavailableError, resource_key_for_profile
from backend.runtime_api import RuntimeManager
from backend.runtime_protocol import MessageType, ProtocolMalformedError, decode_message, encode_message, make_message
from backend.staging import StagedArtifact, StagingManager, StagingManifest, StagingValidationError, sha256_file
from backend.worker_supervisor import ProtocolIdentityError, ProtocolMalformedError as SupervisorMalformedError, WorkerSupervisor


class _AppManager:
    pipe = object()
    backend = object()
    model_id = MODEL_ID
    model_source = "local"
    model_path = "test"
    device = "cuda"
    dtype = "bfloat16"
    state = "ready"

    def preflight(self, device=None):
        return {"cuda_available": True, "gpu_name": "test", "torch_version": "test"}

    def status(self):
        return {
            "state": "ready",
            "engine_id": ENGINE_ID,
            "installation_id": MODEL_INSTALLATION_ID,
            "runtime_profile_id": "minimax-music3.cuda-default",
            "model_id": self.model_id,
            "model_source": self.model_source,
            "model_path": self.model_path,
            "model_revision": "pin",
            "model_observed_revision": None,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": "full",
            "requested_memory_mode": "auto",
            "gpu": self.preflight(),
            "backend": {"loaded": True},
        }

    def generate_sync(self, **kwargs):
        return np.zeros((1, 2, 80), dtype=np.float32), 8_000, 0.01


def _profile(tmp_path: Path, **updates) -> RuntimeProfile:
    payload = {
        "id": "reference",
        "engine_id": "reference-engine",
        "adapter_id": "reference",
        "device_family": "cpu",
        "device": "cpu",
        "dtype": "float32",
        "memory_mode": "none",
        "execution_mode": "subprocess",
        "runtime_kind": "reference",
        "resource_class": "cpu",
    }
    payload.update(updates)
    return RuntimeProfile(**payload)


def test_protocol_round_trip_and_malformed() -> None:
    encoded = encode_message(make_message(MessageType.READY, request_id="r", payload={"ok": True}))
    decoded = decode_message(encoded)
    assert decoded.type is MessageType.READY
    assert decoded.request_id == "r"
    with pytest.raises(ProtocolMalformedError):
        make_message(MessageType.HELLO, payload={"engine_id": "e", "profile_id": "p"})
    with pytest.raises(ProtocolMalformedError):
        decode_message(b"not-json\n")
    with pytest.raises(ProtocolMalformedError):
        make_message(
            MessageType.EXECUTE,
            request_id="r",
            payload={"run_id": "r", "stage_dir": "stage", "unexpected": True},
        )


def test_scheduler_serializes_physical_gpu_and_releases(mock_gpu_probe) -> None:
    profile = _profile(Path("."), device_family="cuda", device="cuda:0", resource_class="gpu")
    assert resource_key_for_profile(profile) == "gpu:0"
    scheduler = ResourceScheduler()
    first = scheduler.acquire(profile, "run-1")
    blocked: list[BaseException] = []

    def acquire_second() -> None:
        try:
            scheduler.acquire(profile, "run-2", timeout=0.05)
        except BaseException as exc:
            blocked.append(exc)

    thread = threading.Thread(target=acquire_second)
    thread.start()
    thread.join()
    assert blocked and isinstance(blocked[0], ResourceUnavailableError)
    assert scheduler.release(first)
    second = scheduler.acquire(profile, "run-2", timeout=0.1)
    scheduler.release(second)
    assert scheduler.snapshot()["leases"] == []


def test_staging_rejects_hash_and_traversal(tmp_path: Path) -> None:
    manager = StagingManager(tmp_path / "staging")
    manager.create("run")
    with pytest.raises(ValueError):
        StagedArtifact(id="x", kind="x", media_type="application/octet-stream", relative_path="../escape", sha256="0" * 64, size_bytes=0)
    with pytest.raises(ValueError):
        StagedArtifact(id="x", kind="x", media_type="application/octet-stream", relative_path="nested/C:/escape", sha256="0" * 64, size_bytes=0)
    path = manager.write_bytes("run", "note.bin", b"hello")
    manifest = StagingManifest(run_id="run", artifacts=[StagedArtifact(id="x", kind="x", media_type="application/octet-stream", relative_path="note.bin", sha256=sha256_file(path), size_bytes=5)])
    records = manager.validate(manifest)
    assert records[0]["size_bytes"] == 5
    assert manager.read_validated("run", records[0]) == b"hello"
    path.write_bytes(b"tampered")
    with pytest.raises(StagingValidationError):
        manager.validate(manifest)
    with pytest.raises(StagingValidationError):
        manager.read_validated("run", records[0])
    with pytest.raises(ValueError, match="unsupported staging manifest"):
        StagingManifest.model_validate({"schema_version": 99, "run_id": "run", "artifacts": []})


def test_real_reference_worker_lifecycle_progress_and_multi_artifact(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    supervisor = WorkerSupervisor(profile, startup_timeout=15, request_timeout=10, staging_root=tmp_path / "staging")
    progress: list[dict] = []
    try:
        status = supervisor.start()
        assert status["state"] == "ready"
        assert status["pid"] != __import__("os").getpid()
        assert supervisor.load()["loaded"] is True
        run_dir = tmp_path / "staging" / "run"
        run_dir.mkdir(parents=True)
        result = supervisor.execute("run", {"multi_artifact": True, "audio_seconds": 0.05}, stage_dir=run_dir, progress_callback=progress.append)
        assert result["manifest"]["run_id"] == "run"
        assert len(result["manifest"]["artifacts"]) == 2
        assert len(progress) >= 1
    finally:
        supervisor.stop()


def test_real_reference_worker_cooperative_cancel_and_crash(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    supervisor = WorkerSupervisor(profile, startup_timeout=15, request_timeout=10, staging_root=tmp_path / "staging")
    supervisor.start(); supervisor.load()
    run_dir = tmp_path / "staging" / "cancel"
    run_dir.mkdir(parents=True)
    result: list[object] = []
    thread = threading.Thread(target=lambda: result.append(supervisor.execute("cancel", {"work_seconds": 2.0, "progress_steps": 20}, stage_dir=run_dir)), daemon=True)
    thread.start()
    for _ in range(50):
        if supervisor.status.active_run_id:
            break
        time.sleep(0.02)
    assert supervisor.cancel("cancel")["accepted"] is True
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert isinstance(result[0], dict) and result[0].get("cancelled")
    supervisor.stop()

    supervisor = WorkerSupervisor(profile, startup_timeout=15, request_timeout=5, staging_root=tmp_path / "staging2")
    supervisor.start(); supervisor.load()
    crash_dir = tmp_path / "staging2" / "crash"
    crash_dir.mkdir(parents=True)
    with pytest.raises(Exception) as exc_info:
        supervisor.execute("crash", {"behavior": "crash"}, stage_dir=crash_dir)
    assert getattr(exc_info.value, "code", "") == "runtime_worker_crashed"
    assert supervisor.status.state == "crashed"
    supervisor.stop()


def test_identity_mismatch_is_structured(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    supervisor = WorkerSupervisor(profile, env={"LMS_WORKER_ENGINE_ID": "wrong"}, startup_timeout=15, staging_root=tmp_path / "staging")
    with pytest.raises(ProtocolIdentityError):
        supervisor.start()
    assert supervisor.status.state == "unavailable"


def test_adapter_identity_mismatch_is_structured(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    supervisor = WorkerSupervisor(
        profile,
        env={"LMS_WORKER_ADAPTER_ID": "wrong-adapter"},
        startup_timeout=15,
        staging_root=tmp_path / "staging",
    )
    with pytest.raises(ProtocolIdentityError):
        supervisor.start()
    assert supervisor.status.state == "unavailable"


def test_runtime_migration_api_and_generic_reference_dispatch(tmp_path: Path) -> None:
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        frontend_dist=tmp_path / "missing-dist",
    )
    store = DomainStore(settings.state_dir / "localmusicstudio.sqlite3")
    assert store.migration_version == 2
    assert store.runtime_migration_version == 6
    assert store.latest_schema_version == 6
    manager = _AppManager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    app = create_app(settings, manager=manager, history=history, queue=queue, domain_store=store)
    with TestClient(app) as client:
        # Production RuntimeManager never activates the bundled reference
        # worker implicitly; tests inject the factory explicitly.
        app.state.runtime_manager.worker_factory = lambda profile: WorkerSupervisor(
            profile,
            startup_timeout=15,
            request_timeout=10,
            staging_root=settings.state_dir / "staging",
        )
        created = client.post(
            "/api/runtime-profiles",
            json={
                "id": "reference-profile",
                "engine_id": ENGINE_ID,
                "adapter_id": "reference.adapter",
                "device_family": "cpu",
                "device": "cpu",
                "dtype": "float32",
                "memory_mode": "none",
                "execution_mode": "subprocess",
                "runtime_kind": "reference",
                "python_executable": sys.executable,
                "resource_class": "cpu",
            },
        )
        assert created.status_code == 201
        assert client.get("/api/runtime/status").status_code == 200
        before = client.get("/api/runtime/profiles/reference-profile/status").json()
        assert before["available"] is False
        started = client.post("/api/runtime/profiles/reference-profile/start")
        assert started.status_code == 200
        assert started.json()["status"]["state"] == "ready"
        loaded = client.post("/api/runtime/profiles/reference-profile/load", json={"payload": {}})
        assert loaded.status_code == 200
        submitted = client.post(
            "/api/runs",
            json={
                "engine_id": ENGINE_ID,
                "installation_id": MODEL_INSTALLATION_ID,
                "runtime_profile_id": "reference-profile",
                "task": {
                    "caption": "reference",
                    "lyrics": "[Verse]\nchild",
                    "duration": 10,
                    "seed": 11,
                },
            },
        )
        assert submitted.status_code == 202
        run_id = submitted.json()["id"]
        for _ in range(200):
            body = client.get(f"/api/runs/{run_id}").json()
            if body["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.03)
        assert body["status"] == "completed"
        assert body["provenance"]["runtime_package_name"] == "reference"
        events = client.get(f"/api/runs/{run_id}/events")
        assert events.status_code == 200
        assert any(item["phase"] == "progress" for item in events.json())
        assert client.post("/api/runtime/profiles/reference-profile/unload").status_code == 200
        assert client.post("/api/runtime/profiles/reference-profile/stop").status_code == 200


def test_future_runtime_migration_marker_is_rejected(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    connection = sqlite3.connect(store.db_path)
    try:
        connection.execute(
            "INSERT INTO catalog_bootstrap(engine_id,item_kind,item_id,applied_at) VALUES(?,?,?,?)",
            ("__schema__", "migration", "7", "future"),
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(RuntimeError):
        DomainStore(store.db_path)


def test_runtime_crash_persists_crashed_instance_and_fresh_restart(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    profile = _profile(tmp_path, id="crash-profile", engine_id="crash-engine")
    store.create_runtime_profile(profile)
    store.create_model_installation(
        id="crash-installation",
        engine_id="crash-engine",
        model_id="reference-model",
        source="local",
        is_default=True,
    )
    manager = RuntimeManager(
        domain_store=store,
        history_store=HistoryStore(tmp_path / "outputs"),
        staging_root=tmp_path / "staging",
        worker_factory=lambda selected: WorkerSupervisor(
            selected,
            startup_timeout=15,
            request_timeout=5,
            max_restarts=1,
            auto_restart=True,
            staging_root=tmp_path / "staging",
        ),
    )
    try:
        with pytest.raises(Exception) as exc_info:
            manager.execute(
                profile.id,
                "crash-run",
                {"behavior": "crash"},
                installation=store.get_model_installation("crash-installation"),
            )
        assert getattr(exc_info.value, "code", "") == "runtime_worker_crashed"
        instances = store.list_runtime_instances(profile_id=profile.id)
        crashed = [item for item in instances if item["state"] == "crashed"]
        restarted = [item for item in instances if item["state"] == "ready_unloaded"]
        assert crashed and crashed[0]["crash_code"] == "runtime_worker_crashed"
        assert crashed[0]["exit_code"] == 23
        assert crashed[0]["active_run_id"] is None
        assert restarted and restarted[0]["instance_id"] != crashed[0]["instance_id"]
        assert [event["state"] for event in store.list_runtime_instance_events(crashed[0]["instance_id"])] == [
            "ready_unloaded",
            "ready_loaded",
            "executing",
            "crashed",
        ]
        assert not (tmp_path / "staging" / "crash-run").exists()
    finally:
        manager.close()


def test_resource_lease_carries_vram_claim_and_gpu_count_stays_per_device() -> None:
    profile = _profile(
        Path("."),
        device_family="cuda",
        device="cuda:0",
        resource_class="gpu",
        reserved_vram_gb=8,
        vram_headroom_gb=3,
    )
    scheduler = ResourceScheduler(
        gpu_count=2,
        gpu_probe=lambda index: {
            "index": index,
            "total_vram_gb": 24,
            "free_vram_gb": 20,
        },
    )
    assert scheduler.capacity("gpu:0") == 1
    lease = scheduler.acquire(profile, "run")
    assert lease.reserved_vram_gb == 8
    assert lease.vram_headroom_gb == 3
    assert scheduler.release(lease)

    shared = _profile(
        Path("."),
        device_family="cuda",
        device="cuda:1",
        resource_class="gpu",
        max_concurrency=2,
        exclusive_device=False,
    )
    first = scheduler.acquire(shared, "shared-1")
    assert scheduler.capacity("gpu:1") == 1
    with pytest.raises(ResourceUnavailableError):
        scheduler.acquire(shared, "shared-2", timeout=0.01)
    scheduler.release(first)
