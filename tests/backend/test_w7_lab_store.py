from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.domain_models import (
    LabReviewRequest,
    RunSubmitRequest,
)
from backend.domain_store import DomainStore, LATEST_SCHEMA_VERSION
from backend.engine_contracts import RunEnvelope, RunRuntimeSelection
from backend.errors import InvalidRequestError


def _minimal_run(store: DomainStore, run_id: str = "run-1") -> None:
    connection = store._connect()
    try:
        connection.execute(
            """INSERT INTO runs(
                id, engine_id, installation_id, task_type,
                requested_payload_json, runtime_profile_id,
                requested_compute_json, status, submitted_at, warnings_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                "engine",
                "base",
                "generate",
                '{"seed":7}',
                "profile",
                "{}",
                "completed",
                "2026-01-01T00:00:00+00:00",
                "[]",
            ),
        )
        connection.execute(
            "INSERT INTO takes(id,run_id,ordinal,metadata_json,created_at) VALUES(?,?,?,?,?)",
            (f"{run_id}-take", run_id, 0, "{}", "2026-01-01T00:00:00+00:00"),
        )
        connection.execute(
            """INSERT INTO artifacts(
                id,run_id,take_id,artifact_key,kind,media_type,
                storage_root,relative_path,sha256,size_bytes,created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f"{run_id}-artifact",
                run_id,
                f"{run_id}-take",
                "audio",
                "audio",
                "audio/wav",
                ".",
                "missing.wav",
                "0" * 64,
                0,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()


def _asset_catalog(store: DomainStore) -> None:
    store.create_model_installation(
        id="base", engine_id="engine", model_id="base/model", source="local"
    )
    store.create_model_installation(
        id="adapter", engine_id="engine", model_id="adapter/model", source="local"
    )


def test_migration6_is_additive_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    store = DomainStore(path)
    assert LATEST_SCHEMA_VERSION == 6
    assert store.schema_version == 1
    assert store.runtime_migration_version == 6
    _asset_catalog(store)
    store_reopened = DomainStore(path)
    assert store_reopened.runtime_migration_version == 6
    names = {
        row[0]
        for row in store_reopened._connect().execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert {
        "model_installation_assets",
        "lab_comparisons",
        "lab_comparison_items",
        "lab_evaluation_events",
        "current_item_reviews",
        "current_comparison_decisions",
        "current_adoptions",
    } <= names


def test_adapter_asset_is_one_to_one_and_immutable(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    _asset_catalog(store)
    asset = store.create_model_installation_asset(
        id="asset-1",
        installation_id="adapter",
        base_installation_id="base",
        content_sha256="a" * 64,
        size_bytes=42,
        managed_relpath="adapters/a.safetensors",
        manifest={"rank": 8},
    )
    assert asset["asset_kind"] == "adapter"
    assert asset["format"] == "peft-lora"
    assert len(asset["identity_sha256"]) == 64
    with pytest.raises(Exception):
        store.create_model_installation_asset(
            id="asset-2",
            installation_id="adapter",
            base_installation_id="base",
            content_sha256="b" * 64,
            size_bytes=1,
        )
    connection = store._connect()
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE model_installation_assets SET size_bytes=1 WHERE id='asset-1'"
            )
    finally:
        connection.close()


def test_adapter_asset_enablement_is_mutable_but_identity_is_not(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    _asset_catalog(store)
    created = store.create_model_installation_asset(
        id="asset-state",
        installation_id="adapter",
        base_installation_id="base",
        content_sha256="d" * 64,
        size_bytes=1,
    )
    digest_identity = created["identity_sha256"]
    disabled = store.update_model_installation_asset("asset-state", enabled=False)
    assert disabled["enabled"] is False
    assert disabled["identity_sha256"] == digest_identity
    with pytest.raises(Exception):
        store.delete_model_installation_asset("asset-state")


def test_run_adapter_binding_persists_server_snapshot(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    _asset_catalog(store)
    store.create_model_installation_asset(
        id="asset-1",
        installation_id="adapter",
        base_installation_id="base",
        content_sha256="c" * 64,
        size_bytes=9,
    )
    envelope = RunEnvelope(
        id="adapter-run",
        engine_id="engine",
        installation_id="base",
        task_type="generate",
        task={},
        runtime=RunRuntimeSelection(profile_id="profile"),
        adapter_installation_id="adapter",
        adapter_asset_id="asset-1",
        adapter_snapshot={"content_sha256": "forged"},
    )
    run = SimpleNamespace(
        created_at=datetime.now(timezone.utc),
        started_at=None,
        finished_at=None,
    )
    connection = store._connect()
    try:
        connection.execute("BEGIN")
        store._insert_run(connection, envelope, run)
        connection.commit()
    finally:
        connection.close()
    persisted = store.get_run("adapter-run")
    assert persisted["adapter_installation_id"] == "adapter"
    assert persisted["adapter_asset_id"] == "asset-1"
    assert persisted["adapter_snapshot"]["content_sha256"] == "c" * 64


def test_lab_snapshot_sha_and_append_only_projections(tmp_path: Path) -> None:
    store = DomainStore(tmp_path / "state.sqlite3")
    _asset_catalog(store)
    _minimal_run(store)
    comparison = store.create_lab_comparison(
        id="comparison-1",
        kind="engine",
        basis={"seed": 7},
        candidates=[
            {
                "id": "candidate-1",
                "kind": "engine",
                "run_id": "run-1",
                "take_id": "run-1-take",
                "artifact_id": "run-1-artifact",
                # Caller metadata is deliberately ignored by the store.
                "snapshot": {"forged": True},
            }
        ],
    )
    item = comparison["items"][0]
    assert item["snapshot"]["run"]["id"] == "run-1"
    assert "forged" not in item["snapshot"]
    with pytest.raises(InvalidRequestError):
        store.create_lab_review(item["id"], rating=6)
    review = store.create_lab_review(item["id"], rating=5, note="good")
    assert store.get_current_item_review(item["id"])["id"] == review["id"]
    decision = store.append_lab_decision("comparison-1", winner_item_id=item["id"], decision="keep")
    assert store.get_current_comparison_decision("comparison-1")["id"] == decision["id"]
    adoption = store.append_lab_adoption("comparison-1", item["id"])
    assert store.get_current_adoption(item["id"])["id"] == adoption["id"]
    assert len(store.list_lab_evaluation_events("comparison-1")) == 3


def test_lab_contracts_reject_extra_fields_and_bound_notes() -> None:
    with pytest.raises(Exception):
        LabReviewRequest(item_id="x", rating=3, unknown=True)
    with pytest.raises(Exception):
        LabReviewRequest(item_id="x", rating=3, note="x" * 4001)
    request = RunSubmitRequest(engine_id="engine", task={}, adapter_installation_id="adapter")
    assert request.adapter is not None
