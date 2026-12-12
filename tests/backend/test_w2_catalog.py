from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from backend.app import create_app
from backend.config import (
    AppSettings,
    ENGINE_ID,
    MODEL_ID,
    MODEL_INSTALLATION_ID,
    MODEL_REVISION,
    RUNTIME_ADAPTER_ID,
    RUNTIME_PROFILE_ID,
)
from backend.domain_store import DomainStore
from backend.engine_contracts import (
    EngineDefinition,
    ModelIdentity,
    ModelInstallation,
    RunEnvelope,
    RuntimeCapabilities,
    RuntimeProfile,
    TaskDefinition,
)
from backend.engine_registry import (
    EngineRegistration,
    EngineRegistry,
    TaskRegistration,
    get_engine_registry,
    reset_engine_registry,
)
from backend.engines.ace_step_15 import (
    ACE_ENGINE_ID,
    ACE_LM_INSTALLATION_ID,
    ACE_RUNTIME_PROFILE_ID,
    ACE_XL_INSTALLATION_ID,
)
from backend.errors import InvalidRequestError
from backend.history import HistoryStore
from backend.queue import GenerationQueue


class _Manager:
    pipe = object()
    backend = object()
    model_id = "MiniMaxAI/MiniMax-Music3"
    device = "cuda"
    dtype = "bfloat16"
    state = "ready"

    def preflight(self, device=None):
        return {"cuda_available": True, "gpu_name": "test", "torch_version": "test"}

    def status(self):
        return {
            "state": "ready",
            "engine_id": ENGINE_ID,
            "model_id": self.model_id,
            "model_source": "local",
            "model_path": "test",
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


class _LifecycleManager(_Manager):
    """Fast lifecycle fake that reports the configuration it actually loads."""

    def __init__(self) -> None:
        self.model_id = MODEL_ID
        self.model_source = "local"
        self.model_path = "configured"
        self.device = "cuda"
        self.dtype = "bfloat16"
        self.requested_memory_mode = "auto"
        self.model_observed_revision = None
        self.pipe = object()
        self.backend = object()
        self.state = "ready"

    def status(self):
        effective = "full" if self.requested_memory_mode == "auto" else self.requested_memory_mode
        return {
            "state": self.state,
            "engine_id": ENGINE_ID,
            "installation_id": MODEL_INSTALLATION_ID,
            "runtime_profile_id": RUNTIME_PROFILE_ID,
            "model_id": self.model_id,
            "model_source": self.model_source,
            "model_path": self.model_path,
            "model_revision": MODEL_REVISION if self.model_id == MODEL_ID else None,
            "model_observed_revision": self.model_observed_revision,
            "device": self.device,
            "dtype": self.dtype,
            "memory_mode": effective,
            "requested_memory_mode": self.requested_memory_mode,
            "gpu": self.preflight(),
            "backend": {"loaded": self.pipe is not None},
        }

    async def load(self, **kwargs):
        self.model_id = str(kwargs["model_id"])
        self.model_source = str(kwargs["model_source"])
        self.model_path = str(kwargs.get("local_path") or "configured")
        self.device = str(kwargs["device"])
        self.dtype = str(kwargs["dtype"])
        requested = kwargs["memory_mode"]
        self.requested_memory_mode = getattr(requested, "value", str(requested))
        self.model_observed_revision = f"trusted:{self.model_id}"
        self.state = "ready"
        return self.status()

    async def unload(self):
        self.pipe = None
        self.backend = None
        self.state = "downloaded"
        return self.status()


class _TaskA(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


class _TaskB(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class _CatalogRuntime:
    capabilities = RuntimeCapabilities(
        max_concurrency=1,
        streaming=False,
        interruptible=False,
        requires_explicit_load=False,
        device_families=["test"],
        output_media_types=["application/octet-stream"],
    )

    def execute_sync(self, run: RunEnvelope):
        raise AssertionError("catalog test runtime is not executed")

    def cancel_sync(self, run_id: str) -> bool:
        return False


def test_catalog_migration_bootstrap_is_idempotent_and_tombstoned(tmp_path: Path):
    store = DomainStore(tmp_path / "state.sqlite3")
    registry = get_engine_registry()
    registry.attach_catalog_store(store)
    assert store.migration_version == 2
    assert store.schema_version == 1  # legacy wire compatibility
    assert [row["id"] for row in store.list_model_installations()] == [
        "ace-music-v1-flash.bf16",
        ACE_LM_INSTALLATION_ID,
        ACE_XL_INSTALLATION_ID,
        "audio-tools.builtin",
        "auk.base",
        "auk.encoder",
        "auk.flash",
        MODEL_INSTALLATION_ID,
        "sheetsage2.component",
        "sheetsage2.main",
        "yue2.component",
        "yue2.main",
    ]
    assert [row["id"] for row in store.list_runtime_profiles()] == [
        "ace-music-v1-flash.service",
        ACE_RUNTIME_PROFILE_ID,
        "audio-tools.cpu",
        "auk.cuda-default",
        RUNTIME_PROFILE_ID,
        "sheetsage2.cuda",
        "yue2.cuda",
    ]

    registry.attach_catalog_store(store)
    assert len(store.list_model_installations()) == 12
    assert len(store.list_runtime_profiles()) == 7

    store.delete_model_installation(MODEL_INSTALLATION_ID)
    store.delete_runtime_profile(RUNTIME_PROFILE_ID)
    registry.attach_catalog_store(store)
    assert store.get_default_model_installation(ENGINE_ID) is None
    assert store.get_default_runtime_profile(ENGINE_ID) is None
    discovered = next(
        item for item in registry.discovery().engines if item.definition.id == ENGINE_ID
    )
    assert discovered.installation.enabled is False
    assert discovered.installation.is_default is False
    assert discovered.runtime_profile.enabled is False
    assert discovered.runtime_profile.is_default is False


def test_engine_catalog_binds_every_declared_task_and_rejects_partial_bindings():
    definition = EngineDefinition(
        id="contract-engine",
        display_name="Contract engine",
        tasks=[
            TaskDefinition(id="contract.text", display_name="Text"),
            TaskDefinition(id="contract.cover", display_name="Cover"),
        ],
    )
    installation = ModelInstallation(
        id="contract.default",
        engine_id=definition.id,
        source="local",
        identity=ModelIdentity(model_id="contract/model"),
    )
    profile = RuntimeProfile(
        id="contract.runtime",
        engine_id=definition.id,
        adapter_id="contract.adapter",
        device_family="test",
        device="test",
        dtype="float32",
        memory_mode="full",
    )
    kwargs = {
        "definition": definition,
        "installation": installation,
        "runtime_profile": profile,
        "capabilities": _CatalogRuntime.capabilities,
        "task_model": _TaskA,
        "compatibility_mapper": lambda request, run_id: request,
        "runtime_binder": lambda manager: _CatalogRuntime(),
    }
    with pytest.raises(ValueError, match="every engine task"):
        EngineRegistration(
            **kwargs,
            tasks=(
                TaskRegistration(
                    definition=definition.tasks[0],
                    task_model=_TaskA,
                ),
            ),
        )

    registration = EngineRegistration(
        **kwargs,
        tasks=(
            TaskRegistration(definition=definition.tasks[0], task_model=_TaskA),
            TaskRegistration(definition=definition.tasks[1], task_model=_TaskB),
        ),
    )
    registry = EngineRegistry(default_engine_id=definition.id)
    registry.register(registration)
    assert [task.id for task in registry.tasks(definition.id)] == [
        "contract.text",
        "contract.cover",
    ]
    assert registry.task(definition.id, "contract.cover").task_model is _TaskB


def test_catalog_multiple_records_defaults_and_observation_trust(tmp_path: Path):
    store = DomainStore(tmp_path / "state.sqlite3")
    registry = get_engine_registry()
    registry.attach_catalog_store(store)
    install = ModelInstallation(
        id="minimax-alt",
        engine_id=ENGINE_ID,
        source="local",
        location="D:/alt",
        identity=ModelIdentity(model_id="alt/model", pinned_revision="alt-pin"),
    )
    store.create_model_installation(install)
    profile = RuntimeProfile(
        id="minimax-alt-profile",
        engine_id=ENGINE_ID,
        adapter_id="other.adapter",
        device_family="cuda",
        device="cuda:1",
        dtype="float16",
        memory_mode="full",
    )
    store.create_runtime_profile(profile)
    assert store.get_default_model_installation(ENGINE_ID)["id"] == MODEL_INSTALLATION_ID
    assert store.get_default_runtime_profile(ENGINE_ID)["id"] == RUNTIME_PROFILE_ID

    with pytest.raises(InvalidRequestError):
        store.observe_model_installation("minimax-alt", "forged")
    store.observe_model_installation("minimax-alt", "trusted", trusted=True)
    assert store.get_model_installation("minimax-alt")["observed_revision"] == "trusted"

    store.update_model_installation(MODEL_INSTALLATION_ID, is_default=False)
    assert store.get_default_model_installation(ENGINE_ID) is None
    store.update_model_installation("minimax-alt", is_default=True)
    assert store.get_default_model_installation(ENGINE_ID)["id"] == "minimax-alt"


def test_catalog_api_crud_rejects_observation_forgery(tmp_path: Path):
    settings = AppSettings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    manager = _Manager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    store = DomainStore(tmp_path / "state.sqlite3")
    app = create_app(settings, manager=manager, history=history, queue=queue, domain_store=store)
    with TestClient(app) as client:
        response = client.get("/api/model-installations", params={"engine_id": ENGINE_ID})
        assert response.status_code == 200
        created = client.post(
            "/api/model-installations",
            json={"id": "api-alt", "engine_id": ENGINE_ID, "model_id": "api/model", "source": "local"},
        )
        assert created.status_code == 201
        forged = client.patch(
            "/api/model-installations/api-alt",
            json={"observed_revision": "forged"},
        )
        assert forged.status_code == 422
        invalid_identity = client.post(
            "/api/model-installations",
            json={
                "id": "api-invalid",
                "engine_id": ENGINE_ID,
                "source": "local",
                "identity": {"model_id": ""},
            },
        )
        assert invalid_identity.status_code == 422
        profile = client.post(
            f"/api/engines/{ENGINE_ID}/runtime-profiles",
            json={
                "id": "api-profile",
                "adapter_id": "future.adapter",
                "device_family": "cuda",
                "device": "cuda:1",
                "dtype": "float16",
                "memory_mode": "full",
            },
        )
        assert profile.status_code == 201
        assert client.get(f"/api/engines/{ENGINE_ID}/tasks").json()["tasks"]


def test_generic_run_persists_catalog_snapshots_and_rejects_unloaded_selection(tmp_path: Path, mock_gpu_probe):
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        frontend_dist=tmp_path / "missing-dist",
    )
    manager = _Manager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    store = DomainStore(tmp_path / "state.sqlite3")
    app = create_app(settings, manager=manager, history=history, queue=queue, domain_store=store)
    task = {
        "caption": "caption",
        "lyrics": "[Verse]\nwords",
        "duration": 10,
        "seed": 1,
        "instrumental": False,
        "type": "full",
    }
    with TestClient(app) as client:
        submitted = client.post(
            "/api/runs",
            json={"engine_id": ENGINE_ID, "task": task},
        )
        assert submitted.status_code == 202
        run_id = submitted.json()["id"]
        for _ in range(100):
            body = client.get(f"/api/runs/{run_id}").json()
            if body["status"] in {"completed", "failed", "cancelled"}:
                break
        assert body["status"] == "completed"
        snapshot = body["catalog_snapshot"]
        assert snapshot["installation"]["id"] == MODEL_INSTALLATION_ID
        assert snapshot["runtime_profile"]["id"] == RUNTIME_PROFILE_ID

        store.update_model_installation(MODEL_INSTALLATION_ID, model_id="changed/model")
        persisted = client.get(f"/api/runs/{run_id}").json()
        assert persisted["catalog_snapshot"]["installation"]["model_id"] != "changed/model"

        rejected = client.post(
            "/api/runs",
            json={"engine_id": ENGINE_ID, "installation_id": "missing", "task": task},
        )
        assert rejected.status_code == 404


def test_same_id_catalog_drift_is_rejected_and_app_stores_are_isolated(tmp_path: Path):
    def make_app(name: str):
        settings = AppSettings(
            output_dir=tmp_path / name / "outputs",
            log_dir=tmp_path / name / "logs",
            state_dir=tmp_path / name / "state",
            frontend_dist=tmp_path / name / "missing-dist",
        )
        manager = _Manager()
        history = HistoryStore(settings.output_dir)
        queue = GenerationQueue(manager, history)
        return create_app(settings, manager=manager, history=history, queue=queue)

    app_a = make_app("a")
    app_b = make_app("b")
    task = {
        "caption": "caption",
        "lyrics": "[Verse]\nwords",
        "duration": 10,
        "seed": 1,
    }
    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        changed = client_a.patch(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}",
            json={"model_id": "different/model"},
        )
        assert changed.status_code == 200
        assert client_b.get("/api/model-installations").json()[0]["model_id"] != "different/model"
        assert client_a.post("/api/jobs", json=task).status_code == 422
        assert client_a.post(
            "/api/runs",
            json={"engine_id": ENGINE_ID, "task": task},
        ).status_code == 422

        profile_changed = client_a.patch(
            f"/api/runtime-profiles/{RUNTIME_PROFILE_ID}",
            json={"device": "cuda:1"},
        )
        assert profile_changed.status_code == 200
        assert client_a.post("/api/jobs", json=task).status_code == 422

        # A successful load of a different model must not be reported under
        # the unchanged MiniMax catalog snapshot.
        app_b.state.manager.model_id = "alternate/model"
        assert client_b.post(
            "/api/runs",
            json={"engine_id": ENGINE_ID, "task": task},
        ).status_code == 422


@pytest.mark.parametrize("memory_mode", ["auto", "full", "cpu_offload", "aggressive"])
def test_successful_model_load_synchronizes_stable_catalog_and_keeps_requested_mode(
    tmp_path: Path,
    memory_mode: str,
):
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        frontend_dist=tmp_path / "missing-dist",
    )
    manager = _LifecycleManager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    app = create_app(settings, manager=manager, history=history, queue=queue)
    local_path = tmp_path / "loaded-model"
    task = {"caption": "caption", "lyrics": "[Verse]\nwords", "duration": 10, "seed": 1}
    with TestClient(app) as client:
        loaded = client.post(
            "/api/model/load",
            json={
                "model_id": MODEL_ID,
                "model_source": "local",
                "local_path": str(local_path),
                "device": "cuda:1",
                "dtype": "float16",
                "memory_mode": memory_mode,
            },
        )
        assert loaded.status_code == 200
        installation = client.get(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}"
        ).json()
        assert installation["model_id"] == MODEL_ID
        assert installation["source"] == "local"
        assert installation["location"] == str(local_path.resolve())
        assert installation["pinned_revision"] == MODEL_REVISION
        assert installation["observed_revision"] == f"trusted:{MODEL_ID}"
        profile = client.get(f"/api/runtime-profiles/{RUNTIME_PROFILE_ID}").json()
        assert profile["device"] == "cuda:1"
        assert profile["device_family"] == "cuda"
        assert profile["dtype"] == "float16"
        assert profile["memory_mode"] == memory_mode
        assert client.post("/api/jobs", json=task).status_code == 200
        generic = client.post(
            "/api/runs",
            json={
                "engine_id": ENGINE_ID,
                "installation_id": MODEL_INSTALLATION_ID,
                "runtime_profile_id": RUNTIME_PROFILE_ID,
                "task": task,
            },
        )
        assert generic.status_code == 202


def test_hub_load_clears_local_location_and_disabled_stable_rows_are_not_resurrected(
    tmp_path: Path,
):
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        frontend_dist=tmp_path / "missing-dist",
    )
    manager = _LifecycleManager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    app = create_app(settings, manager=manager, history=history, queue=queue)
    with TestClient(app) as client:
        assert client.patch(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}",
            json={"enabled": False},
        ).status_code == 200
        rejected = client.post(
            "/api/model/load",
            json={"model_source": "hub", "memory_mode": "full"},
        )
        assert rejected.status_code == 422
        assert client.get(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}"
        ).json()["enabled"] is False

    # A separate app proves that deleting the stable row is also fail-closed.
    settings2 = AppSettings(
        output_dir=tmp_path / "outputs2",
        log_dir=tmp_path / "logs2",
        state_dir=tmp_path / "state2",
        frontend_dist=tmp_path / "missing-dist2",
    )
    manager2 = _LifecycleManager()
    history2 = HistoryStore(settings2.output_dir)
    queue2 = GenerationQueue(manager2, history2)
    app2 = create_app(settings2, manager=manager2, history=history2, queue=queue2)
    with TestClient(app2) as client2:
        assert client2.post(
            "/api/model/load",
            json={"model_source": "hub", "memory_mode": "full"},
        ).status_code == 200
        installation2 = client2.get(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}"
        ).json()
        assert installation2["source"] == "hub"
        assert installation2["location"] is None
        assert client2.delete(
            f"/api/model-installations/{MODEL_INSTALLATION_ID}"
        ).status_code == 200
        assert client2.post(
            "/api/model/load",
            json={"model_source": "hub", "memory_mode": "full"},
        ).status_code == 404


def test_legacy_jobs_remain_pinned_when_generic_defaults_change(tmp_path: Path):
    settings = AppSettings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        state_dir=tmp_path / "state",
        frontend_dist=tmp_path / "missing-dist",
    )
    manager = _Manager()
    history = HistoryStore(settings.output_dir)
    queue = GenerationQueue(manager, history)
    app = create_app(settings, manager=manager, history=history, queue=queue)
    task = {"caption": "caption", "lyrics": "[Verse]\nwords", "duration": 10, "seed": 1}
    with TestClient(app) as client:
        assert client.post(
            "/api/model-installations",
            json={
                "id": "generic-default-install",
                "engine_id": ENGINE_ID,
                "model_id": MODEL_ID,
                "source": "local",
                "is_default": True,
            },
        ).status_code == 201
        assert client.post(
            "/api/runtime-profiles",
            json={
                "id": "generic-default-profile",
                "engine_id": ENGINE_ID,
                "adapter_id": RUNTIME_ADAPTER_ID,
                "device_family": "cuda",
                "device": "cuda",
                "dtype": "bfloat16",
                "memory_mode": "auto",
                "is_default": True,
            },
        ).status_code == 201
        # The in-process executor correctly rejects the alternate generic
        # selection, but the legacy facade still uses the stable IDs.
        assert client.post("/api/runs", json={"engine_id": ENGINE_ID, "task": task}).status_code == 422
        assert client.post("/api/jobs", json=task).status_code == 200
