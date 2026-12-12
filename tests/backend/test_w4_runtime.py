"""W4 MiniMax worker-boundary and compatibility contract tests.

These tests intentionally exercise the dependency-light control plane and the
real reference child process.  They do not require CUDA, Diffusers, model
weights, or a production GPU.  A production worker factory is only exercised
through construction (which must not import ML packages or spawn a child);
the lifecycle tests use the bundled reference worker explicitly.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import (
    ENGINE_ID,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    RUNTIME_ADAPTER_ID,
    RUNTIME_PROFILE_ID,
    worker_env_relative_path,
    AppSettings,
)
from backend.app import create_app
from backend.domain_store import DomainStore
from backend.engine_contracts import (
    ModelIdentity,
    ModelInstallation,
    RunEnvelope,
    RunRuntimeSelection,
    RuntimeProfile,
)
from backend.engine_registry import get_engine_registry
from backend.errors import JobCancellationError
from backend.history import HistoryStore
from backend.runtime_api import RuntimeManager
from backend.runtime_protocol import (
    MessageType,
    ProtocolMalformedError,
    decode_message,
    make_message,
)
from backend.worker_supervisor import WorkerSupervisor


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        frontend_dist=tmp_path / "missing-dist",
        # The child/reference tests never invoke ModelManager inference.  CPU
        # is deliberate so this suite remains valid on development machines
        # without CUDA; production smoke still fails closed when CUDA is off.
        device="cpu",
        dtype="float32",
    )


def _reference_profile(
    *,
    profile_id: str = "w4-reference",
    engine_id: str = ENGINE_ID,
    interruptible: bool = True,
    memory_mode: str = "none",
) -> RuntimeProfile:
    return RuntimeProfile(
        id=profile_id,
        engine_id=engine_id,
        adapter_id="reference",
        device_family="cpu",
        device="cpu",
        dtype="float32",
        memory_mode=memory_mode,
        execution_mode="subprocess",
        runtime_kind="reference",
        resource_class="cpu",
        max_concurrency=1,
        exclusive_device=True,
        capabilities={
            "streaming": True,
            "interruptible": interruptible,
            "requires_explicit_load": True,
            "supports_terminate": True,
            "multi_artifact": True,
        },
    )


def _reference_factory(root: Path) -> Callable[[RuntimeProfile], WorkerSupervisor]:
    def factory(profile: RuntimeProfile) -> WorkerSupervisor:
        return WorkerSupervisor(
            profile,
            worker_module="backend.workers.reference_worker",
            startup_timeout=10,
            request_timeout=10,
            max_restarts=1,
            auto_restart=True,
            staging_root=root / "staging",
        )

    return factory


class _ObservedReferenceSupervisor(WorkerSupervisor):
    """Reference child shim that exposes trusted model/runtime observations.

    The bundled reference worker deliberately has no model catalogue of its
    own.  These tests need to exercise the control-plane trust boundary, so
    this narrow supervisor shim enriches its otherwise real protocol replies
    with a deterministic worker-observed revision and the selected model
    identity.  It still launches the real dependency-free child process and
    writes/validates the real staged WAV artifact.
    """

    def __init__(
        self,
        profile: RuntimeProfile,
        *,
        observed_revision: str,
        staging_root: Path,
    ) -> None:
        super().__init__(
            profile.model_copy(update={"environment": None, "python_executable": sys.executable}),
            worker_module="backend.workers.reference_worker",
            startup_timeout=10,
            request_timeout=10,
            max_restarts=1,
            auto_restart=True,
            staging_root=staging_root,
        )
        self.observed_revision = observed_revision
        self.load_calls = 0
        self.unload_calls = 0

    @staticmethod
    def _selected_model_id(payload: Mapping[str, Any] | None) -> str:
        installation = payload.get("installation") if isinstance(payload, Mapping) else None
        if isinstance(installation, Mapping):
            identity = installation.get("identity")
            if isinstance(identity, Mapping) and identity.get("model_id"):
                return str(identity["model_id"])
            if installation.get("model_id"):
                return str(installation["model_id"])
        return "reference-model"

    def load(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.load_calls += 1
        response = super().load(payload)
        config = payload.get("config") if isinstance(payload, Mapping) else None
        config = config if isinstance(config, Mapping) else {}
        identity = {
            **dict(response.get("runtime_identity") or {}),
            "model_id": self._selected_model_id(payload),
            "model_observed_revision": self.observed_revision,
            "device": str(config.get("device") or self.profile.device),
            "dtype": str(config.get("dtype") or self.profile.dtype),
            "requested_memory_mode": str(
                config.get("memory_mode")
                or config.get("requested_memory_mode")
                or self.profile.memory_mode
            ),
        }
        with self._state_lock:
            self._status.runtime_identity = {
                **self._status.runtime_identity,
                **identity,
            }
        response["runtime_identity"] = identity
        return response

    def unload(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.unload_calls += 1
        return super().unload(payload)

    def execute(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        response = super().execute(*args, **kwargs)
        # The reference child computes on CPU, while the stable production
        # profile is CUDA/bfloat16.  Report the selected profile values so the
        # runtime manager's authoritative device/dtype gate can be exercised
        # without requiring a GPU in this focused regression suite.
        effective_compute = dict(response.get("effective_compute") or {})
        # A trusted legacy load may synchronize mutable device/dtype values in
        # the catalog after this supervisor was constructed.  Mirror the
        # loaded worker identity first so the result matches that selection;
        # the manager still owns the final profile gate.
        identity = self.status.runtime_identity
        effective_compute["device"] = str(identity.get("device") or self.profile.device)
        effective_compute["dtype"] = str(identity.get("dtype") or self.profile.dtype)
        response["effective_compute"] = effective_compute
        return response


def _observed_reference_factory(
    root: Path,
    *,
    observed_revision: str,
) -> tuple[Callable[[RuntimeProfile], WorkerSupervisor], list[_ObservedReferenceSupervisor]]:
    created: list[_ObservedReferenceSupervisor] = []

    def factory(profile: RuntimeProfile) -> WorkerSupervisor:
        supervisor = _ObservedReferenceSupervisor(
            profile,
            observed_revision=observed_revision,
            staging_root=root / "staging",
        )
        created.append(supervisor)
        return supervisor

    return factory, created


def _installation(
    *,
    installation_id: str,
    engine_id: str = ENGINE_ID,
    model_id: str = "reference-model",
) -> ModelInstallation:
    return ModelInstallation(
        id=installation_id,
        engine_id=engine_id,
        source="local",
        location=None,
        identity=ModelIdentity(model_id=model_id),
        is_default=False,
    )


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true before timeout")
        time.sleep(0.01)


async def _wait_until_async(predicate: Callable[[], bool], *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true before timeout")
        await asyncio.sleep(0.01)


def test_control_plane_import_is_ml_light(tmp_path: Path) -> None:
    """Generic runtime modules import without torch/Diffusers/soundfile."""

    # Run in a clean interpreter so optional packages imported by pytest or
    # this test module cannot hide an accidental eager import in the control
    # plane.  The guard blocks both top-level names and submodules.
    script = r'''
import builtins

blocked = {"torch", "diffusers", "soundfile", "transformers", "accelerate"}
original = builtins.__import__

def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".", 1)[0] in blocked:
        raise AssertionError("ML package imported by control plane: " + name)
    return original(name, globals, locals, fromlist, level)

builtins.__import__ = guarded
import backend.app
import backend.engine_contracts
import backend.engine_registry
import backend.resource_scheduler
import backend.runtime_api
import backend.runtime_protocol
import backend.worker_supervisor
import backend.runtime_workers
print("CONTROL_PLANE_IMPORT_OK")
'''
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "CONTROL_PLANE_IMPORT_OK" in result.stdout


def test_production_factory_registration_is_lazy_and_points_at_minimax_worker(
    tmp_path: Path,
) -> None:
    """A code-owned MiniMax factory is explicit and does not load ML packages."""

    module = importlib.import_module("backend.runtime_workers")
    factory = getattr(module, "minimax_worker_factory", None)
    if factory is None:
        factory = getattr(module, "default_runtime_worker_factory", None)
    assert callable(factory), "runtime_workers must expose a production factory"

    profile = RuntimeProfile(
        id=RUNTIME_PROFILE_ID,
        engine_id=ENGINE_ID,
        adapter_id=RUNTIME_ADAPTER_ID,
        device_family="cuda",
        device="cuda",
        dtype="bfloat16",
        memory_mode="auto",
        execution_mode="subprocess",
        runtime_kind="minimax-music3",
        resource_class="gpu",
        python_executable=sys.executable,
    )
    # Construction must be side-effect free: no child process, no torch, and
    # no model load happens until WorkerSupervisor.start/load is called.
    supervisor = factory(profile)
    try:
        assert isinstance(supervisor, WorkerSupervisor)
        assert supervisor.profile.id == profile.id
        assert supervisor.profile.engine_id == ENGINE_ID
        assert str(supervisor.worker_module).endswith("minimax_worker")
        assert supervisor.process is None
    finally:
        supervisor.close()


def test_reference_worker_lifecycle_identity_pid_and_exact_pcm16_wav(
    tmp_path: Path,
) -> None:
    """The dependency-free child proves lifecycle, identity, and WAV truth."""

    profile = _reference_profile()
    supervisor = WorkerSupervisor(
        profile,
        worker_module="backend.workers.reference_worker",
        startup_timeout=10,
        request_timeout=10,
        staging_root=tmp_path / "staging",
    )
    try:
        started = supervisor.start()
        assert started["state"] == "ready"
        assert started["pid"] and started["pid"] != os.getpid()
        assert started["protocol_version"] == 1
        assert started["runtime_identity"]["worker_kind"] == "reference"
        assert started["runtime_identity"]["adapter_id"] == "reference"
        assert started["runtime_identity"]["python_executable"]

        loaded = supervisor.load({"engine_id": ENGINE_ID})
        assert loaded["loaded"] is True
        run_id = "w4-wav"
        result = supervisor.execute(
            run_id,
            {"seed": 19, "audio_seconds": 0.125, "progress_steps": 2},
            stage_dir=tmp_path / "staging" / run_id,
        )
        artifact = result["manifest"]["artifacts"][0]
        assert artifact["media_type"] == "audio/wav"
        assert artifact["audio"] == {
            "sample_rate": 8000,
            "channels": 2,
            "subtype": "PCM_16",
            "bit_depth": 16,
            "frames": 1000,
            "duration": 0.125,
        }
        wav_path = tmp_path / "staging" / run_id / artifact["relative_path"]
        with wave.open(str(wav_path), "rb") as handle:
            assert handle.getframerate() == 8000
            assert handle.getnchannels() == 2
            assert handle.getsampwidth() == 2
            assert handle.getnframes() == 1000
        assert artifact["sha256"] == hashlib.sha256(wav_path.read_bytes()).hexdigest()

        unloaded = supervisor.unload()
        assert unloaded["loaded"] is False
        stopped = supervisor.stop()
        assert stopped["state"] == "stopped"
    finally:
        supervisor.close()


def test_stable_profile_is_promoted_to_explicit_worker_runtime(tmp_path: Path) -> None:
    """Catalog bootstrap keeps stable IDs while opting MiniMax into a worker."""

    store = DomainStore(tmp_path / "state.sqlite3")
    registry = get_engine_registry().clone()
    registry.attach_catalog_store(store)
    assert store.migration_version == 2
    assert store.runtime_migration_version == 6
    assert store.latest_schema_version == 6
    profile = store.get_runtime_profile(RUNTIME_PROFILE_ID)
    assert profile["id"] == RUNTIME_PROFILE_ID
    assert profile["engine_id"] == ENGINE_ID
    assert profile["adapter_id"] == RUNTIME_ADAPTER_ID
    assert profile["execution_mode"] == "subprocess"
    assert profile["runtime_kind"] not in {"python", "reference"}
    assert profile["environment"] == worker_env_relative_path()
    assert profile["resource_class"] == "gpu"
    assert profile["is_default"] is True


def test_reference_generic_run_routes_through_worker_and_persists_identity(
    tmp_path: Path,
) -> None:
    """An explicit subprocess profile produces durable worker provenance."""

    store = DomainStore(tmp_path / "state.sqlite3")
    profile = _reference_profile(profile_id="w4-generic")
    installation = _installation(installation_id="w4-installation")
    store.create_runtime_profile(profile)
    store.create_model_installation(installation)
    manager = RuntimeManager(
        domain_store=store,
        history_store=HistoryStore(tmp_path / "outputs"),
        staging_root=tmp_path / "staging",
        worker_factory=_reference_factory(tmp_path),
    )
    task = {
        "caption": "Reference",
        "lyrics": "[Verse]\nchild",
        "duration": 10.0,
        "seed": 19,
        "instrumental": False,
        "type": "preview",
        "audio_seconds": 0.05,
    }
    envelope = RunEnvelope(
        id="w4-generic-run",
        engine_id=ENGINE_ID,
        installation_id=installation.id,
        task_type="minimax-music3.generate",
        task=task,
        runtime=RunRuntimeSelection(profile_id=profile.id, requested_memory_mode="auto"),
        installation_snapshot=installation.model_dump(mode="json"),
        runtime_profile_snapshot=profile.model_dump(mode="json"),
    )

    async def submit_and_wait() -> Any:
        run = await manager.submit_envelope(envelope)
        queue = manager._queues[profile.id]
        await queue.wait(run.id, timeout=10)
        return queue.get(run.id)

    try:
        run = asyncio.run(submit_and_wait())
        assert run.status.value == "completed"
        assert run.result is not None
        assert run.result.provenance.runtime.package_name == "reference"
        assert run.result.provenance.runtime_profile_id == profile.id
        assert run.result.provenance.requested_memory_mode == "auto"
        assert run.result.provenance.effective_memory_mode == "none"
        assert run.result.provenance.resolved_seed == 19
        status = manager.status(profile.id)
        assert status["status"]["runtime_identity"]["worker_kind"] == "reference"
        assert status["status"]["pid"] or status["status"]["last_pid"]
        durable = store.get_run(envelope.id)
        assert durable["status"] == "completed"
        assert durable["provenance"]["runtime_package_name"] == "reference"
        assert durable["provenance"]["runtime_profile_id"] == profile.id
        assert not manager.scheduler.leases()
    finally:
        manager.close()


def test_generic_subprocess_autoload_uses_worker_observed_revision_in_durable_provenance(
    tmp_path: Path,
) -> None:
    """Auto-load keeps a null catalog observation but records worker truth."""

    store = DomainStore(tmp_path / "state.sqlite3")
    profile = _reference_profile(profile_id="w4-autoload-observed")
    installation = _installation(installation_id="w4-autoload-installation")
    assert installation.observed_revision is None
    store.create_runtime_profile(profile)
    store.create_model_installation(installation)
    observed_revision = "worker-observed:autoload"
    factory, supervisors = _observed_reference_factory(
        tmp_path,
        observed_revision=observed_revision,
    )
    app = create_app(
        _settings(tmp_path),
        domain_store=store,
        runtime_worker_factory=factory,
    )
    task = {
        "caption": "Reference auto-load",
        "lyrics": "[Verse]\nworker truth",
        "duration": 10,
        "seed": 211,
        "instrumental": False,
        "type": "preview",
    }

    with TestClient(app) as client:
        submitted = client.post(
            "/api/runs",
            json={
                "engine_id": ENGINE_ID,
                "installation_id": installation.id,
                "runtime_profile_id": profile.id,
                "task": task,
            },
        )
        assert submitted.status_code == 202, submitted.text
        run_id = submitted.json()["id"]
        body: dict[str, Any] = {}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = client.get(f"/api/runs/{run_id}")
            assert response.status_code == 200, response.text
            body = response.json()
            if body.get("status") in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)

        assert body.get("status") == "completed", body
        assert supervisors and supervisors[0].load_calls == 1
        provenance = body.get("provenance") or {}
        assert provenance["model_observed_revision"] == observed_revision
        # A generic auto-load must not mutate the immutable catalog row.  The
        # worker observation belongs in this run's durable provenance only.
        assert body["catalog_snapshot"]["installation"]["observed_revision"] is None
        assert store.get_model_installation(installation.id)["observed_revision"] is None
        durable = store.get_run(run_id)
        assert durable["status"] == "completed"
        assert durable["provenance"]["model_observed_revision"] == observed_revision


def test_trusted_legacy_load_sync_reuses_worker_pid_and_instance_without_reload(
    tmp_path: Path,
) -> None:
    """Legacy catalog sync updates loaded fingerprints without a reload."""

    store = DomainStore(tmp_path / "state.sqlite3")
    observed_revision = "worker-observed:legacy-load"
    factory, supervisors = _observed_reference_factory(
        tmp_path,
        observed_revision=observed_revision,
    )
    app = create_app(
        _settings(tmp_path),
        domain_store=store,
        runtime_worker_factory=factory,
    )
    task = {
        "caption": "Reference legacy load",
        "lyrics": "[Verse]\nreuse resident worker",
        "duration": 10,
        "seed": 212,
        "instrumental": False,
        "type": "preview",
    }

    with TestClient(app) as client:
        loaded = client.post("/api/model/load", json={})
        assert loaded.status_code == 200, loaded.text
        loaded_body = loaded.json()
        worker_before = loaded_body["backend"]["worker"]
        pid = worker_before["pid"]
        instance_id = worker_before["instance_id"]
        assert pid and instance_id
        assert worker_before["runtime_identity"]["model_observed_revision"] == observed_revision
        assert supervisors and supervisors[0].load_calls == 1

        job_response = client.post("/api/jobs/preview", json=task)
        assert job_response.status_code == 200, job_response.text
        job_id = job_response.json()["id"]
        job_body: dict[str, Any] = {}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{job_id}")
            assert response.status_code == 200, response.text
            job_body = response.json()
            if job_body.get("status") in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)

        assert job_body.get("status") == "completed", job_body
        assert supervisors[0].load_calls == 1
        assert supervisors[0].unload_calls == 0
        worker_after = client.get("/api/model/status").json()["backend"]["worker"]
        assert worker_after["pid"] == pid
        assert worker_after["instance_id"] == instance_id
        assert store.get_model_installation(MODEL_INSTALLATION_ID)["observed_revision"] == observed_revision


def test_legacy_compatibility_facade_remains_available_with_injected_manager(
    tmp_path: Path, mock_gpu_probe,
) -> None:
    """Embedding/tests may retain the in-process MiniMax compatibility path."""

    class _Manager:
        pipe = object()
        backend = object()
        model_id = MODEL_ID
        model_source = "local"
        model_path = str(tmp_path / "model")
        device = "cpu"
        dtype = "float32"
        state = "ready"

        def preflight(self, device: str | None = None) -> dict[str, Any]:
            return {"cuda_available": True, "gpu_name": "test", "torch_version": "test"}

        def status(self) -> dict[str, Any]:
            return {
                "state": "ready",
                "engine_id": ENGINE_ID,
                "installation_id": MODEL_INSTALLATION_ID,
                "runtime_profile_id": RUNTIME_PROFILE_ID,
                "model_id": self.model_id,
                "model_source": self.model_source,
                "model_path": self.model_path,
                "model_revision": "test-revision",
                "model_observed_revision": None,
                "device": self.device,
                "dtype": self.dtype,
                "memory_mode": "full",
                "requested_memory_mode": "full",
                "gpu": self.preflight(),
                "backend": {"loaded": True},
            }

        async def load(self, **_kwargs: Any) -> dict[str, Any]:
            return self.status()

        async def unload(self) -> dict[str, Any]:
            return {"state": "downloaded"}

        def generate_sync(self, **_kwargs: Any) -> tuple[np.ndarray, int, float]:
            return np.zeros((1, 2, 80), dtype=np.float32), 8000, 0.01

    settings = _settings(tmp_path)
    store = DomainStore(tmp_path / "state.sqlite3")
    manager = _Manager()
    app = create_app(settings, manager=manager, domain_store=store)
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs/preview",
            json={
                "caption": "compatibility",
                "lyrics": "[Verse]\nwords",
                "duration": 10,
                "seed": 7,
                "memory_mode": "full",
                "instrumental": True,
                "type": "preview",
            },
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["id"]
        body: dict[str, Any] = {}
        for _ in range(200):
            body = client.get(f"/api/jobs/{job_id}").json()
            if body.get("status") in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.01)
        assert body.get("status") == "completed", body
        assert body.get("history_id")


def test_non_interruptible_profile_rejects_active_cancel_without_false_terminal(
    tmp_path: Path,
) -> None:
    """Cancellation policy follows capabilities, not a universal worker rule."""

    store = DomainStore(tmp_path / "state.sqlite3")
    profile = _reference_profile(profile_id="w4-noninterruptible", interruptible=False)
    installation = _installation(installation_id="w4-noninterruptible-installation")
    store.create_runtime_profile(profile)
    store.create_model_installation(installation)
    manager = RuntimeManager(
        domain_store=store,
        history_store=HistoryStore(tmp_path / "outputs"),
        staging_root=tmp_path / "staging",
        worker_factory=_reference_factory(tmp_path),
    )
    envelope = RunEnvelope(
        id="w4-noninterruptible-run",
        engine_id=ENGINE_ID,
        installation_id=installation.id,
        task_type="minimax-music3.generate",
        task={
            "caption": "Reference",
            "lyrics": "[Verse]\nchild",
            "duration": 10.0,
            "seed": 3,
            "work_seconds": 0.5,
            "progress_steps": 10,
            "audio_seconds": 0.05,
        },
        runtime=RunRuntimeSelection(profile_id=profile.id, requested_memory_mode="none"),
        installation_snapshot=installation.model_dump(mode="json"),
        runtime_profile_snapshot=profile.model_dump(mode="json"),
    )

    async def exercise() -> Any:
        run = await manager.submit_envelope(envelope)
        queue = manager._queues[profile.id]
        await _wait_until_async(lambda: run.status.value == "generating", timeout=5)
        with pytest.raises(JobCancellationError):
            queue.cancel(run.id)
        await queue.wait(run.id, timeout=10)
        return queue.get(run.id)

    try:
        run = asyncio.run(exercise())
        assert run.status.value == "completed"
        assert not manager.scheduler.leases()
    finally:
        manager.close()


def test_typed_protocol_rejects_unknown_command_fields_but_allows_opaque_task() -> None:
    """Engine-specific data is nested; command envelopes remain closed-world."""

    message = make_message(
        MessageType.EXECUTE,
        request_id="w4-protocol",
        payload={
            "run_id": "run",
            "stage_dir": "stage",
            "task": {"engine_specific": {"cover": True}},
        },
    )
    assert message.payload["task"]["engine_specific"]["cover"] is True
    with pytest.raises(ProtocolMalformedError):
        make_message(
            MessageType.EXECUTE,
            request_id="w4-protocol",
            payload={
                "run_id": "run",
                "stage_dir": "stage",
                "unexpected_command_field": True,
            },
        )
    with pytest.raises(ProtocolMalformedError):
        decode_message(
            b'{"version":1,"type":"load","payload":{"config":{},"unknown":1}}\n'
        )


def test_production_manager_without_factory_fails_closed_for_reference_profile(
    tmp_path: Path,
) -> None:
    """The bundled reference worker is never silently activated in production."""

    store = DomainStore(tmp_path / "state.sqlite3")
    profile = _reference_profile(profile_id="w4-no-factory")
    installation = _installation(installation_id="w4-no-factory-installation")
    store.create_runtime_profile(profile)
    store.create_model_installation(installation)
    manager = RuntimeManager(
        domain_store=store,
        history_store=HistoryStore(tmp_path / "outputs"),
        staging_root=tmp_path / "staging",
        worker_factory=None,
    )
    try:
        status = manager.status(profile.id)
        assert status["available"] is False
        assert "factory" in status["status"]["reason"]
        with pytest.raises(Exception) as exc_info:
            manager.execute(
                profile.id,
                "w4-no-factory-run",
                {"caption": "x", "lyrics": "y", "duration": 10, "seed": 1},
                installation=installation.model_dump(mode="json"),
            )
        assert getattr(exc_info.value, "code", "") == "runtime_worker_unavailable"
    finally:
        manager.close()
