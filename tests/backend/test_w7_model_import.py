"""Focused security/atomicity coverage for the W7 adapter importer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from backend.model_imports import (
    ModelImportDigestMismatch,
    ModelImportRejected,
    ModelImportService,
    ModelImportTooLarge,
)


class _Store:
    def __init__(self) -> None:
        self.installations: dict[str, dict[str, object]] = {}
        self.assets: dict[str, dict[str, object]] = {}

    def get_model_installation(self, identifier: str) -> dict[str, object]:
        try:
            return self.installations[identifier]
        except KeyError:
            from backend.errors import ModelInstallationNotFoundError

            raise ModelInstallationNotFoundError()

    def create_model_installation(self, **kwargs: object) -> dict[str, object]:
        identifier = str(kwargs["id"])
        if identifier in self.installations:
            from backend.errors import CatalogConflictError

            raise CatalogConflictError()
        self.installations[identifier] = {
            "id": identifier,
            "engine_id": kwargs["engine_id"],
            "model_id": kwargs["model_id"],
            "pinned_revision": kwargs.get("pinned_revision"),
            "observed_revision": None,
        }
        return self.installations[identifier]

    def delete_model_installation(self, identifier: str) -> None:
        self.installations.pop(identifier, None)

    def get_model_installation_asset(self, identifier: str) -> dict[str, object]:
        try:
            return self.assets[identifier]
        except KeyError:
            from backend.errors import ModelInstallationNotFoundError

            raise ModelInstallationNotFoundError()

    def create_model_installation_asset(self, **kwargs: object) -> dict[str, object]:
        identifier = str(kwargs["asset_id"])
        if identifier in self.assets:
            from backend.errors import CatalogConflictError

            raise CatalogConflictError()
        self.assets[identifier] = dict(kwargs)
        return self.assets[identifier]

    def observe_model_installation(self, identifier: str, observed: str, *, trusted: bool = False) -> None:
        assert trusted
        self.installations[identifier]["observed_revision"] = observed


def _fixture(tmp_path: Path, *, config: dict[str, object] | None = None) -> tuple[ModelImportService, Path, _Store]:
    root = tmp_path / "model_import_roots"
    source = root / "inbox" / "handoff"
    source.mkdir(parents=True)
    (source / "adapter_config.json").write_text(
        json.dumps(config or {"peft_type": "LORA", "base_model_name_or_path": "C:/untrusted"}),
        encoding="utf-8",
    )
    (source / "adapter_model.safetensors").write_bytes(b"adapter-bytes")
    store = _Store()
    # The asset API requires a pre-existing base installation.
    store.installations["ace-step-1.5.xl-sft"] = {
        "id": "ace-step-1.5.xl-sft",
        "engine_id": "ace-step-1.5",
        "model_id": "ACE-Step/acestep-v15-xl-sft",
        "pinned_revision": "known-good",
        "observed_revision": None,
    }
    return ModelImportService(store, model_import_roots=root), source, store


def test_valid_import_is_managed_and_path_free(tmp_path: Path) -> None:
    service, source, store = _fixture(tmp_path)
    result = service.import_adapter(source)
    assert result["format"] == "peft-lora"
    assert result["license"] == "unknown"
    assert result["pinned_revision"] == f"sha256:{result['content_sha256']}"
    assert result["observed_revision"] == result["content_sha256"]
    assert store.installations[result["installation_id"]]["model_id"] == (
        f"local:ace-step-1.5:adapter:{result['content_sha256']}"
    )
    assert result["asset_id"] in store.assets
    assert str(source) not in json.dumps(result)
    assert (tmp_path / "model_import_roots" / "managed" / "objects").is_dir()


def test_declared_origin_and_license_round_trip_without_config_inference(tmp_path: Path) -> None:
    service, source, store = _fixture(
        tmp_path,
        config={"peft_type": "LORA", "license": "MIT", "base_model_name_or_path": "C:/ignored"},
    )
    result = service.import_adapter(
        source,
        origin_locator="https://example.invalid/handoff/42",
        license_name="Producer License",
        license_spdx_id="LicenseRef-Producer",
    )
    assert result["origin"] == {"status": "declared", "locator": "https://example.invalid/handoff/42"}
    assert result["license_provenance"] == {
        "status": "declared",
        "spdx_id": "LicenseRef-Producer",
        "name": "Producer License",
        "url": None,
    }
    asset = store.assets[result["asset_id"]]
    assert asset["license"] == "Producer License"
    assert asset["producer"]["license"]["name"] == "Producer License"
    assert "C:/ignored" not in json.dumps(result)


def test_same_content_is_idempotent(tmp_path: Path) -> None:
    service, source, store = _fixture(tmp_path)
    first = service.import_adapter(source)
    second = service.import_adapter(source)
    assert first["asset_id"] == second["asset_id"]
    assert len(store.assets) == 1


@pytest.mark.parametrize(
    "config",
    [None, {"peft_type": "ADALORA"}, {"peft_type": "LORA", "x": "a" * (2 * 1024 * 1024)}],
)
def test_missing_or_malformed_or_non_lora_config_is_rejected(tmp_path: Path, config: dict[str, object] | None) -> None:
    service, source, _store = _fixture(tmp_path, config=config or {"peft_type": "LORA"})
    if config is None:
        (source / "adapter_config.json").unlink()
    with pytest.raises(ModelImportRejected):
        service.import_adapter(source)


def test_outside_inbox_is_rejected(tmp_path: Path) -> None:
    service, _source, _store = _fixture(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ModelImportRejected):
        service.import_adapter(outside)


def test_oversized_adapter_is_rejected(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    service.limits = type(service.limits)(max_config_bytes=100, max_adapter_bytes=4, max_total_bytes=100)
    with pytest.raises(ModelImportTooLarge):
        service.import_adapter(source)


def test_expected_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    with pytest.raises(ModelImportDigestMismatch):
        service.import_adapter(source, expected_sha256="0" * 64)


def test_training_state_is_ignored_and_never_registered(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    (source / "training_state.pt").write_bytes(b"not-a-model")
    result = service.import_adapter(source)
    assert "training_state.pt" not in {item["path"] for item in result["files"]}
    assert result["content_sha256"] == hashlib.sha256(
        b"adapter_config.json\0" + (source / "adapter_config.json").read_bytes()
        + b"adapter_model.safetensors\0" + (source / "adapter_model.safetensors").read_bytes()
    ).hexdigest()


def test_minimax_engine_is_rejected(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    with pytest.raises(ModelImportRejected):
        service.import_adapter(source, engine_id="minimax-music3")


def test_symlinked_source_is_rejected(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    link = source.parent / "link"
    try:
        link.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ModelImportRejected):
        service.import_adapter(link)


def test_producer_metadata_cannot_smuggle_paths(tmp_path: Path) -> None:
    service, source, _store = _fixture(tmp_path)
    with pytest.raises(ModelImportRejected):
        service.import_adapter(source, producer={"source_path": "C:/secret"})
