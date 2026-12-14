import hashlib
import shutil
import wave

import pytest

from backend import opus_export
from backend.history import HistoryStore


def _wave(path):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(48000)
        stream.writeframes(b"\0" * 48000 * 2 * 4)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_real_opus_export_is_small_decodable_and_keeps_master(tmp_path):
    import soundfile as sf

    source = tmp_path / "song.wav"
    _wave(source)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output = opus_export.export_opus(source)
    assert output == source.with_suffix(".opus")
    assert output.stat().st_size < source.stat().st_size / 10
    samples, rate = sf.read(str(output), always_2d=True)
    assert rate == 48000 and samples.shape == (96000, 2)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    previous = output.stat().st_mtime_ns
    assert opus_export.export_opus(source) == output
    assert output.stat().st_mtime_ns == previous


def test_failed_export_cleans_temporary_and_keeps_master(tmp_path, monkeypatch):
    source = tmp_path / "song.wav"
    _wave(source)
    before = source.read_bytes()
    monkeypatch.setattr(opus_export.shutil, "which", lambda _: "ffmpeg")
    def fail(executable, *args):
        from pathlib import Path
        Path(args[-1]).write_bytes(b"partial")
        raise opus_export.OpusExportError("simulated failure")
    monkeypatch.setattr(opus_export, "_ffmpeg", fail)
    with pytest.raises(opus_export.OpusExportError):
        opus_export.export_opus(source)
    assert source.read_bytes() == before
    assert list(tmp_path.iterdir()) == [source]


def test_managed_history_preserves_master_when_ffmpeg_missing(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(opus_export.shutil, "which", lambda _: None)
    store = HistoryStore(tmp_path)
    result = store.save_audio(np.zeros((2, 4800), dtype=np.float32), 48000)
    assert result.path.is_file() and not result.path.with_suffix(".opus").exists()
    assert result.opus_error and "FFmpeg" in result.opus_error


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_managed_history_creates_sidecar(tmp_path):
    import numpy as np

    store = HistoryStore(tmp_path)
    result = store.save_audio(np.zeros((2, 4800), dtype=np.float32), 48000)
    assert result.opus_path == result.path.with_suffix(".opus")
    assert result.opus_path.is_file() and result.opus_error is None
