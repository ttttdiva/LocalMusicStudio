from __future__ import annotations

import json

import pytest

from backend.model_snapshot import (
    missing_required_files,
    missing_snapshot_components,
    snapshot_complete,
    snapshot_strict_complete,
)


def _write_minimal_snapshot(root) -> None:
    index = {
        "condition_encoder": [],
        "language_model": [],
        "rvq_depth_decoder": [],
        "scheduler": [],
        "tokenizer": [],
        "transformer": [],
        "vocoder": [],
    }
    (root / "modular_model_index.json").write_text(json.dumps(index), encoding="utf-8")
    for component in index:
        directory = root / component
        directory.mkdir()
        if component == "scheduler":
            (directory / "scheduler_config.json").write_text("{}", encoding="utf-8")
        elif component == "tokenizer":
            (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
        else:
            (directory / "config.json").write_text("{}", encoding="utf-8")
            (directory / "weights.safetensors").write_bytes(b"mock")


def test_missing_snapshot_components_reports_directory(tmp_path) -> None:
    assert missing_snapshot_components(tmp_path / "missing") == ["model directory"]


def test_zero_byte_weight_is_incomplete(tmp_path) -> None:
    _write_minimal_snapshot(tmp_path)
    (tmp_path / "transformer" / "weights.safetensors").write_bytes(b"")
    assert "transformer/weights" in missing_snapshot_components(tmp_path)
    assert snapshot_complete(tmp_path) is False


def test_required_files_list_is_used_for_strict_check(tmp_path) -> None:
    _write_minimal_snapshot(tmp_path)
    assert snapshot_complete(tmp_path) is True
    assert missing_required_files(tmp_path)
    assert snapshot_strict_complete(tmp_path) is False
