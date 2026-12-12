from __future__ import annotations

import hashlib
import json
import threading

import numpy as np
import pytest

from backend.history import HistoryStore, _to_audio_array, read_wav_metadata, safe_output_path
from backend.errors import OutputWriteError


def test_history_writes_stereo_pcm16_and_reads_actual_metadata(tmp_path) -> None:
    store = HistoryStore(tmp_path / "outputs")
    caption = "  exact caption\n"
    lyrics = "[Verse]\nwords\n"
    metadata = store.save_generation(
        audio=np.zeros((1, 2, 4), dtype=np.float32),
        sample_rate=44_100,
        caption=caption,
        lyrics=lyrics,
        instrumental=True,
        seed=7,
        requested_duration=10,
        generation_seconds=0.25,
        memory_mode="full",
        requested_memory_mode="auto",
        dtype="bfloat16",
        history_id="history-1",
    )
    assert metadata["caption"] == caption
    assert metadata["lyrics"] == lyrics
    assert metadata["instrumental"] is True
    assert metadata["caption_sha256"] == hashlib.sha256(caption.encode()).hexdigest()
    assert metadata["lyrics_sha256"] == hashlib.sha256(lyrics.encode()).hexdigest()
    assert metadata["sample_rate"] == 44_100
    assert metadata["channels"] == 2
    assert metadata["bit_depth"] == 16
    assert metadata["requested_memory_mode"] == "auto"
    assert metadata["subtype"] == "PCM_16"
    wav_path = store.audio_path("history-1")
    assert wav_path.is_file()
    assert read_wav_metadata(wav_path)["sample_rate"] == 44_100
    assert store.get("history-1")["audio_path"].endswith("song.wav")
    assert len(store.list()) == 1


@pytest.mark.parametrize("bad", ["../escape", "..\\escape", "nested/name", "", ".", ".."])
def test_output_path_sanitization_rejects_traversal(bad: str, tmp_path) -> None:
    with pytest.raises(ValueError):
        safe_output_path(tmp_path, bad)


def test_history_delete_and_unknown_id_are_safe(tmp_path) -> None:
    store = HistoryStore(tmp_path)
    with pytest.raises(Exception):
        store.get("does-not-exist")
    store.save_generation(
        audio=np.zeros((2, 4), dtype=np.float32),
        sample_rate=48_000,
        caption="c",
        lyrics="words",
        seed=1,
        requested_duration=10,
        generation_seconds=0,
        memory_mode="auto",
        dtype="float32",
        history_id="delete-me",
    )
    store.delete("delete-me")
    assert store.list() == []


def test_history_retention_prunes_oldest_records(tmp_path) -> None:
    store = HistoryStore(tmp_path, history_retention="last_10")
    for index in range(12):
        store.save_generation(
            audio=np.zeros((1, 2, 2), dtype=np.float32),
            sample_rate=44_100,
            caption=f"caption {index}",
            lyrics="words",
            seed=index,
            requested_duration=10,
            generation_seconds=0,
            memory_mode="auto",
            dtype="float32",
            history_id=f"item-{index}",
        )
    records = store.list(limit=None)
    assert len(records) == 10
    assert {record["id"] for record in records} == {f"item-{index}" for index in range(2, 12)}


def test_history_save_and_output_root_change_are_serialized(tmp_path, monkeypatch) -> None:
    store = HistoryStore(tmp_path / "old")
    started = threading.Event()
    release = threading.Event()
    original_write = __import__("backend.history", fromlist=["_write_wav"])._write_wav

    def blocked_write(path, array, sample_rate):
        started.set()
        assert release.wait(timeout=5)
        return original_write(path, array, sample_rate)

    monkeypatch.setattr("backend.history._write_wav", blocked_write)
    saved: list[dict] = []
    errors: list[BaseException] = []

    def save() -> None:
        try:
            saved.append(
                store.save_generation(
                    audio=np.zeros((1, 2, 2), dtype=np.float32),
                    sample_rate=44_100,
                    caption="c",
                    lyrics="words",
                    seed=1,
                    requested_duration=10,
                    generation_seconds=0,
                    memory_mode="auto",
                    dtype="float32",
                    history_id="race",
                )
            )
        except BaseException as exc:  # pragma: no cover - assertion below
            errors.append(exc)

    save_thread = threading.Thread(target=save, daemon=True)
    save_thread.start()
    assert started.wait(timeout=2)
    root_changed = threading.Event()

    def change_root() -> None:
        store.set_root(tmp_path / "new")
        root_changed.set()

    root_thread = threading.Thread(target=change_root, daemon=True)
    root_thread.start()
    assert not root_changed.wait(timeout=0.1)
    release.set()
    save_thread.join(timeout=5)
    root_thread.join(timeout=5)
    assert not errors
    assert saved and saved[0]["audio_path"].replace("\\", "/").endswith("race/song.wav")
    assert root_changed.is_set()


@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (1, 4),
        (3, 4),
        (1, 1, 4),
        (1, 3, 4),
        (2, 2),
        (2, 0),
    ],
)
def test_audio_shape_rejects_non_stereo_or_ambiguous(shape: tuple[int, ...]) -> None:
    with pytest.raises(OutputWriteError):
        _to_audio_array(np.zeros(shape, dtype=np.float32))


def test_audio_shape_accepts_exact_stereo_layouts() -> None:
    assert _to_audio_array(np.zeros((1, 2, 4), dtype=np.float32)).shape == (2, 4)
    assert _to_audio_array(np.zeros((2, 4), dtype=np.float32)).shape == (2, 4)
    assert _to_audio_array(np.zeros((4, 2), dtype=np.float32)).shape == (2, 4)


def test_metadata_failure_cleans_up_generated_audio_record(tmp_path, monkeypatch) -> None:
    store = HistoryStore(tmp_path / "outputs")

    def fail_metadata(*args, **kwargs):
        raise OSError("simulated metadata disk failure")

    monkeypatch.setattr(store, "save_metadata", fail_metadata)
    with pytest.raises(OSError):
        store.save_generation(
            audio=np.zeros((1, 2, 4), dtype=np.float32),
            sample_rate=44_100,
            caption="caption",
            lyrics="words",
            seed=3,
            requested_duration=10,
            generation_seconds=0,
            memory_mode="full",
            requested_memory_mode="auto",
            dtype="bfloat16",
            history_id="orphan-check",
        )
    assert store.list(limit=None) == []
    assert not list((tmp_path / "outputs").rglob("song.wav"))
    assert not list((tmp_path / "outputs").rglob("metadata.json"))
