"""Durable local WAV output and generation history storage."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import functools
import threading
import uuid
import wave
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_OUTPUT_DIR,
    DIFFUSERS_COMMIT,
    HistoryRetention,
    MODEL_ID,
    MODEL_REVISION,
    normalize_history_retention,
)
from .engine_contracts import (
    ArtifactAudioMetadata,
    ArtifactRecord,
    ExecutionResult,
    ProvenanceRecord,
    RunEnvelope,
)
from .errors import HistoryNotFoundError, OutputWriteError
from .opus_export import OpusExportError, export_opus
from .schemas import JobType


logger = logging.getLogger(__name__)


def _listening_copy(path: Path) -> tuple[Path | None, str | None]:
    try:
        return export_opus(path), None
    except (OpusExportError, OSError) as exc:
        warning = f"Opus export failed for {path.name}: {exc}"
        logger.warning("%s", warning)
        return None, warning


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _synchronized(method):
    """Serialize filesystem operations against root/retention updates.

    ``HistoryStore`` can be used by the generation worker while the settings
    endpoint changes ``output_dir``.  A re-entrant lock lets nested helpers
    retain their public API while ensuring one save observes one root for its
    entire audio+metadata transaction.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_component(value: str, *, name: str = "path component") -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError(f"invalid {name}")
    if "\x00" in value or "/" in value or "\\" in value:
        raise ValueError(f"invalid {name}")
    if not COMPONENT_RE.fullmatch(value):
        raise ValueError(f"invalid {name}")
    return value


def safe_output_path(
    root: str | Path,
    generation_id: str,
    filename: str = "song.wav",
    *,
    day: str | date | None = None,
) -> Path:
    """Build an output path and prove it remains below ``root``.

    User-provided IDs and filenames are treated as untrusted values.  The
    final resolved path check also protects against a pre-existing symlink in
    an output directory.
    """

    root_path = Path(root).expanduser().resolve()
    safe_id = sanitize_component(generation_id, name="generation id")
    safe_name = sanitize_component(filename, name="filename")
    if day is None:
        day_text = datetime.now(timezone.utc).date().isoformat()
    elif isinstance(day, date):
        day_text = day.isoformat()
    else:
        day_text = str(day)
    if not DATE_RE.fullmatch(day_text):
        raise ValueError("invalid output date")
    path = (root_path / day_text / safe_id / safe_name).resolve()
    try:
        path.relative_to(root_path)
    except ValueError as exc:
        raise ValueError("output path escapes output directory") from exc
    return path


@dataclass(slots=True)
class AudioWriteResult:
    path: Path
    sample_rate: int
    channels: int
    subtype: str
    bit_depth: int
    frames: int
    duration: float
    sha256: str
    size_bytes: int
    opus_path: Path | None = None
    opus_error: str | None = None


def _to_audio_array(audio: Any) -> Any:
    """Convert a tensor/list to a numpy channel-first array lazily."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - numpy is a base dependency
        raise OutputWriteError("numpy is required to write audio", cause=exc)
    if hasattr(audio, "detach"):
        tensor = audio.detach().cpu()
        # bfloat16 tensors cannot be converted to numpy directly on some
        # PyTorch versions; PCM output is float32 regardless.
        if hasattr(tensor, "float"):
            tensor = tensor.float()
        audio = tensor.numpy()
    array = np.asarray(audio)
    if array.ndim == 3:
        # Diffusers emits exactly one batch of stereo channel-first samples.
        if array.shape[0] != 1 or array.shape[1] != 2:
            raise OutputWriteError(
                "audio tensor must have exact stereo shape (1, 2, samples)"
            )
        array = array[0]
    elif array.ndim == 2:
        if array.shape == (2, 2):
            # Both orientations are possible, so guessing would risk
            # swapping channels and samples.
            raise OutputWriteError("audio tensor shape (2, 2) is ambiguous")
        channel_first = array.shape[0] == 2
        samples_first = array.shape[1] == 2 and array.shape[0] != 2
        if channel_first:
            pass
        elif samples_first:
            array = array.T
        else:
            raise OutputWriteError(
                "audio tensor must have exact stereo shape (2, samples) or (samples, 2)"
            )
    else:
        raise OutputWriteError(
            "audio tensor must have exact stereo shape (1, 2, samples), (2, samples), or (samples, 2)"
        )
    if array.shape[0] != 2 or array.shape[1] < 1:
        raise OutputWriteError("audio tensor must contain exactly two non-empty channels")
    return array


def _write_wav(path: Path, array: Any, sample_rate: int) -> None:
    """Write stereo PCM16 WAV, preferring soundfile when available."""

    import numpy as np

    # The model returns floating-point samples in [-1, 1].  Preserve finite
    # values and clamp only at the PCM boundary.
    values = np.asarray(array, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)
    values = np.clip(values, -1.0, 1.0)
    try:
        import soundfile as sf  # type: ignore

        sf.write(str(path), values.T, int(sample_rate), format="WAV", subtype="PCM_16")
        return
    except ImportError:
        pass
    pcm = (values.T * 32767.0).astype("<i2", copy=False)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _write_artifact_audio(path: Path, payload: Any, metadata: dict[str, Any]) -> None:
    """Generic artifact writer; legacy stereo-only save_generation stays unchanged."""
    import numpy as np
    channels = metadata.get("channels")
    if channels is None:
        _write_wav(path, _to_audio_array(payload), int(metadata["sample_rate"]))
        return
    if channels not in (1, 2):
        raise OutputWriteError("Audio artifacts must be mono or stereo")
    array = np.asarray(payload, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != channels or array.shape[1] < 1 or not np.isfinite(array).all():
        raise OutputWriteError("Audio artifact must be finite channel-first data matching its metadata")
    subtype = str(metadata.get("subtype") or "PCM_16")
    if subtype not in {"PCM_16", "PCM_24", "PCM_32"}:
        raise OutputWriteError("Unsupported audio artifact PCM subtype")
    if subtype == "PCM_16" and channels == 2:
        _write_wav(path, array, int(metadata["sample_rate"]))
    else:
        import soundfile as sf
        sf.write(str(path), np.clip(array, -1, 1).T, int(metadata["sample_rate"]), format="WAV", subtype=subtype)


def read_wav_metadata(path: str | Path) -> dict[str, Any]:
    """Read metadata from the actual file on disk, never from requested args."""

    path = Path(path)
    try:
        import soundfile as sf  # type: ignore
    except ImportError:
        pass
    else:
        try:
            info = sf.info(str(path))
            subtype = str(info.subtype or "PCM_16")
            bit_depth = 16
            match = re.search(r"(\d+)$", subtype)
            if match:
                bit_depth = int(match.group(1))
            return {
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "subtype": subtype,
                "bit_depth": bit_depth,
                "frames": int(info.frames),
                "duration": float(info.duration),
            }
        except (OSError, RuntimeError, EOFError):
            # libsndfile reports malformed/unsupported audio as RuntimeError
            # (LibsndfileError on current soundfile). Fall back to stdlib wave
            # so every malformed-WAV failure is normalized below.
            pass
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            return {
                "sample_rate": int(sample_rate),
                "channels": int(channels),
                "subtype": f"PCM_{width * 8}",
                "bit_depth": width * 8,
                "frames": int(frames),
                "duration": float(frames / sample_rate if sample_rate else 0.0),
            }
    except (OSError, wave.Error, EOFError) as exc:
        raise OutputWriteError("The generated WAV file could not be read back", cause=exc)


class HistoryStore:
    """Filesystem-backed history store with traversal-safe IDs."""

    def __init__(
        self,
        root: str | Path = DEFAULT_OUTPUT_DIR,
        *,
        history_retention: str | HistoryRetention = HistoryRetention.KEEP_ALL,
        retention: str | HistoryRetention | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.history_retention = normalize_history_retention(retention if retention is not None else history_retention)
        self._lock = threading.RLock()

    @property
    def retention(self) -> str:
        with self._lock:
            return self.history_retention

    @retention.setter
    def retention(self, value: str | HistoryRetention) -> None:
        with self._lock:
            self.history_retention = normalize_history_retention(value)

    @_synchronized
    def set_root(self, root: str | Path) -> Path:
        """Switch future writes/listing to a new output directory."""

        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    @_synchronized
    def set_retention(self, value: str | HistoryRetention) -> str:
        self.history_retention = normalize_history_retention(value)
        self.prune()
        return self.history_retention

    @_synchronized
    def prune(self, retention: str | HistoryRetention | None = None) -> int:
        """Delete oldest records so the configured retention limit is met."""

        policy = normalize_history_retention(retention or self.history_retention)
        limit = {
            HistoryRetention.KEEP_ALL.value: None,
            HistoryRetention.LAST_50.value: 50,
            HistoryRetention.LAST_10.value: 10,
        }[policy]
        if limit is None:
            return 0
        records = self.list(limit=None)
        deleted = 0
        for record in records[limit:]:
            if self._history_protected(str(record["id"])):
                continue
            try:
                self.delete(str(record["id"]))
                deleted += 1
            except HistoryNotFoundError:
                continue
        return deleted

    @_synchronized
    def _metadata_path(self, history_id: str) -> Path:
        safe_id = sanitize_component(history_id, name="history id")
        # Search only the expected date directories.  A metadata file is never
        # accepted outside the configured root.
        for day_dir in self.root.iterdir():
            if not day_dir.is_dir() or not DATE_RE.fullmatch(day_dir.name):
                continue
            candidate = (day_dir / safe_id / "metadata.json").resolve()
            try:
                candidate.relative_to(self.root)
            except ValueError:
                continue
            if candidate.is_file():
                return candidate
        raise HistoryNotFoundError()

    @_synchronized
    def _record_dir(self, history_id: str, *, day: str | date | None = None) -> Path:
        return safe_output_path(self.root, history_id, "metadata.json", day=day).parent

    @_synchronized
    def save_audio(
        self,
        audio: Any,
        sample_rate: int,
        *,
        history_id: str | None = None,
        day: str | date | None = None,
    ) -> AudioWriteResult:
        history_id = history_id or str(uuid.uuid4())
        path = safe_output_path(self.root, history_id, "song.wav", day=day)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        destination_written = False
        try:
            array = _to_audio_array(audio)
            # Keep WAV writes atomic so an interrupted generation cannot leave
            # a metadata entry pointing at a partial file.
            with tempfile.NamedTemporaryFile(prefix=".song-", suffix=".wav", dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            _write_wav(tmp_path, array, int(sample_rate))
            os.replace(tmp_path, path)
            destination_written = True
            tmp_path = None
            info = read_wav_metadata(path)
            if info["channels"] != 2:
                raise OutputWriteError("Generated WAV is not stereo")
            opus_path, opus_error = _listening_copy(path)
            return AudioWriteResult(
                path=path, opus_path=opus_path, opus_error=opus_error,
                sha256=sha256_file(path),
                size_bytes=int(path.stat().st_size),
                **info,
            )
        except OutputWriteError:
            if destination_written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        except Exception as exc:
            if destination_written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise OutputWriteError(cause=exc) from exc
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            # Do not leave an empty per-generation directory when validation
            # or WAV readback failed before a usable destination was committed.
            if not destination_written:
                try:
                    parent = path.parent.resolve()
                    parent.relative_to(self.root.resolve())
                    if parent != self.root.resolve() and parent.is_dir() and not any(parent.iterdir()):
                        parent.rmdir()
                except (OSError, ValueError):
                    pass

    # Compatibility names used by small integrations/tests.
    write_audio = save_audio

    @_synchronized
    def save_metadata(self, metadata: dict[str, Any], *, history_id: str | None = None) -> dict[str, Any]:
        history_id = history_id or str(metadata.get("id") or uuid.uuid4())
        safe_id = sanitize_component(history_id, name="history id")
        record_dir = self._record_dir(safe_id, day=metadata.get("created_at", "")[:10] or None)
        record_dir.mkdir(parents=True, exist_ok=True)
        metadata = dict(metadata)
        metadata["id"] = safe_id
        path = record_dir / "metadata.json"
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise OutputWriteError("The history metadata could not be written", cause=exc) from exc
        return metadata

    @_synchronized
    def save_generation(
        self,
        *,
        audio: Any,
        sample_rate: int,
        caption: str,
        lyrics: str,
        instrumental: bool = False,
        seed: int,
        requested_duration: float,
        generation_seconds: float,
        memory_mode: str,
        dtype: str,
        requested_memory_mode: str | None = None,
        gpu: str | None = None,
        model: str = MODEL_ID,
        model_revision: str | None = MODEL_REVISION,
        torch_version: str | None = None,
        diffusers_version_or_commit: str | None = DIFFUSERS_COMMIT,
        job_type: str | JobType = JobType.FULL,
        history_id: str | None = None,
        run: RunEnvelope[Any] | None = None,
        provenance: ProvenanceRecord | None = None,
        artifact_id: str = "audio.primary",
    ) -> dict[str, Any]:
        history_id = history_id or str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        result = self.save_audio(audio, sample_rate, history_id=history_id, day=created_at[:10])
        audio_path = str(result.path.relative_to(self.root))
        metadata: dict[str, Any] = {
            "schema_version": 1,
            "id": history_id,
            "created_at": created_at,
            "model": model,
            "model_revision": model_revision,
            "backend": "diffusers",
            "caption": caption,
            "lyrics": lyrics,
            "instrumental": bool(instrumental),
            "caption_sha256": sha256_text(caption),
            "lyrics_sha256": sha256_text(lyrics),
            "seed": int(seed),
            "requested_duration": float(requested_duration),
            "actual_duration": float(result.duration),
            "sample_rate": int(result.sample_rate),
            "channels": int(result.channels),
            "subtype": result.subtype,
            "bit_depth": int(result.bit_depth),
            "frames": int(result.frames),
            "memory_mode": memory_mode,
            "requested_memory_mode": requested_memory_mode or memory_mode,
            "dtype": dtype,
            "gpu": gpu,
            "torch_version": torch_version,
            "diffusers_version_or_commit": diffusers_version_or_commit,
            "generation_seconds": float(generation_seconds),
            "type": job_type.value if isinstance(job_type, JobType) else str(job_type),
            "audio_path": audio_path,
        }
        metadata["artifacts"] = [
            ArtifactRecord(
                id=artifact_id,
                kind="audio",
                media_type="audio/wav",
                path=audio_path,
                sha256=result.sha256,
                size_bytes=result.size_bytes,
                audio=ArtifactAudioMetadata(
                    sample_rate=result.sample_rate,
                    channels=result.channels,
                    subtype=result.subtype,
                    bit_depth=result.bit_depth,
                    frames=result.frames,
                    duration=result.duration,
                ),
            ).model_dump(mode="json")
        ]
        if result.opus_path is not None:
            metadata["opus_exports"] = [str(result.opus_path.relative_to(self.root))]
        if result.opus_error:
            metadata["warnings"] = [{"code": "opus_export_failed", "message": result.opus_error}]
        if run is not None:
            metadata["run"] = run.to_record().model_dump(mode="json")
        if provenance is not None:
            metadata["provenance"] = provenance.model_dump(mode="json")
        try:
            saved = self.save_metadata(metadata, history_id=history_id)
        except Exception:
            # Metadata and audio form one history record.  If metadata cannot
            # be committed, remove only this generated record directory after
            # proving it remains below the active root/date/id path.
            try:
                record_dir = result.path.parent.resolve()
                root_path = self.root.resolve()
                record_dir.relative_to(root_path)
                expected_dir = safe_output_path(
                    root_path,
                    history_id,
                    "metadata.json",
                    day=created_at[:10],
                ).parent.resolve()
                if record_dir == expected_dir:
                    shutil.rmtree(record_dir, ignore_errors=True)
            except (OSError, ValueError):
                pass
            raise
        self.prune()
        return saved

    @_synchronized
    def save_execution(
        self,
        run: RunEnvelope[Any],
        result: ExecutionResult,
        *,
        history_id: str | None = None,
    ) -> dict[str, Any]:
        history_id = history_id or str(uuid.uuid4())
        safe_id = sanitize_component(history_id, name="history id")
        created_at = datetime.now(timezone.utc).isoformat()
        final_dir = safe_output_path(
            self.root,
            safe_id,
            "metadata.json",
            day=created_at[:10],
        ).parent
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            raise OutputWriteError("History record already exists")

        artifacts = tuple(result.artifacts)
        primary = next(
            (item for item in artifacts if item.media_type == "audio/wav"),
            None,
        )
        if primary is None:
            raise OutputWriteError(
                "Execution result did not provide an audio/wav artifact"
            )

        stage_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{safe_id}-",
                dir=final_dir.parent,
            )
        )
        committed = False
        staged: list[tuple[Any, Path]] = []
        used_paths: set[str] = set()
        used_keys: set[tuple[int, str]] = set()
        opus_relatives: list[Path] = []
        opus_warnings: list[dict[str, str]] = []
        try:
            for artifact in artifacts:
                artifact_key = sanitize_component(
                    str(artifact.id),
                    name="artifact id",
                )
                take_index = int(getattr(artifact, "take_index", 0))
                if take_index < 0:
                    raise OutputWriteError(
                        "Artifact take index must be non-negative"
                    )
                logical_key = (take_index, artifact_key)
                if logical_key in used_keys:
                    raise OutputWriteError(
                        "Execution result contains duplicate artifact keys"
                    )
                used_keys.add(logical_key)

                if artifact is primary:
                    relative = Path("song.wav")
                else:
                    suffix = {
                        "audio/wav": ".wav",
                        "application/json": ".json",
                        "text/plain": ".txt",
                    }.get(str(artifact.media_type), ".bin")
                    filename = sanitize_component(
                        f"take-{take_index}-{artifact_key}{suffix}",
                        name="artifact filename",
                    )
                    relative = Path("artifacts") / filename

                relative_key = relative.as_posix()
                if relative_key in used_paths:
                    raise OutputWriteError(
                        "Execution result contains duplicate artifact paths"
                    )
                used_paths.add(relative_key)
                stage_path = stage_dir / relative
                stage_path.parent.mkdir(parents=True, exist_ok=True)

                if artifact.media_type == "audio/wav":
                    sample_rate = artifact.metadata.get("sample_rate")
                    if sample_rate is None:
                        raise OutputWriteError(
                            "Execution audio artifact did not provide a sample rate"
                        )
                    _write_artifact_audio(stage_path, artifact.payload, artifact.metadata)
                else:
                    payload = artifact.payload
                    if (
                        isinstance(payload, str)
                        and str(artifact.media_type).startswith("text/")
                    ):
                        data = payload.encode("utf-8")
                    elif isinstance(
                        payload,
                        (bytes, bytearray, memoryview),
                    ):
                        data = bytes(payload)
                    else:
                        raise OutputWriteError(
                            "Non-audio artifacts must provide bytes or text payloads"
                        )
                    stage_path.write_bytes(data)
                staged.append((artifact, relative))

            # Generate sidecars in the same atomic staging directory, after all
            # WAV masters are present. Do not add a second editable Take or
            # replace the lossless artifact used by existing API clients.
            for artifact, relative in staged:
                if artifact.media_type == "audio/wav":
                    opus_path, warning = _listening_copy(stage_dir / relative)
                    if opus_path is not None:
                        opus_relatives.append(opus_path.relative_to(stage_dir))
                    if warning:
                        opus_warnings.append({"code": "opus_export_failed", "message": warning})

            os.replace(stage_dir, final_dir)
            committed = True

            artifact_records: list[dict[str, Any]] = []
            primary_audio: dict[str, Any] | None = None
            primary_path: str | None = None
            root_path = self.root.resolve()
            for artifact, relative in staged:
                final_path = (final_dir / relative).resolve()
                final_path.relative_to(root_path)
                audio = None
                if artifact.media_type == "audio/wav":
                    audio = read_wav_metadata(final_path)
                    if audio["channels"] != int(artifact.metadata.get("channels", 2)):
                        raise OutputWriteError("Saved audio channels do not match the artifact metadata")
                relative_root = str(final_path.relative_to(root_path))
                record = ArtifactRecord(
                    id=str(artifact.id),
                    kind=str(artifact.kind),
                    media_type=str(artifact.media_type),
                    path=relative_root,
                    sha256=sha256_file(final_path),
                    size_bytes=int(final_path.stat().st_size),
                    audio=(
                        ArtifactAudioMetadata(**audio)
                        if audio is not None
                        else None
                    ),
                    take_index=int(
                        getattr(artifact, "take_index", 0)
                    ),
                    parent_artifact_id=getattr(
                        artifact,
                        "parent_artifact_id",
                        None,
                    ),
                    lineage=dict(
                        getattr(artifact, "lineage", {}) or {}
                    ),
                ).model_dump(mode="json")
                artifact_records.append(record)
                if artifact is primary:
                    primary_audio = audio
                    primary_path = relative_root

            if primary_audio is None or primary_path is None:
                raise OutputWriteError(
                    "Primary audio artifact could not be finalized"
                )

            fields = dict(result.history_fields or {})
            # W5 adds generic result metadata while retaining the legacy
            # MiniMax history shape.  Derive optional values from the
            # immutable provenance/run envelope instead of requiring every
            # engine to invent caption/lyrics fields.
            provenance_value = getattr(result, "provenance", None)
            job_type = fields.get("job_type") or fields.get("task_type") or run.task_type
            job_type_value = getattr(job_type, "value", str(job_type))
            caption = str(fields.get("caption") or "")
            lyrics = str(fields.get("lyrics") or "")
            resolved_seed = fields.get("seed")
            if resolved_seed is None and provenance_value is not None:
                resolved_seed = getattr(provenance_value, "resolved_seed", None)
            requested_duration = fields.get("requested_duration")
            if requested_duration is None:
                requested_duration = fields.get("duration")
            try:
                requested_duration_value = float(requested_duration) if requested_duration is not None else None
            except (TypeError, ValueError):
                requested_duration_value = None
            effective_payload = fields.get("effective_payload")
            if effective_payload is None:
                effective_payload = getattr(result, "effective_payload", None)
            if not isinstance(effective_payload, dict):
                effective_payload = None
            warnings = fields.get("warnings")
            if warnings is None:
                warnings = getattr(result, "warnings", None)
            if not isinstance(warnings, list):
                warnings = []
            warnings = [*warnings, *opus_warnings]
            requested_payload = fields.get("requested_payload")
            if not isinstance(requested_payload, dict):
                try:
                    requested_payload = run.to_record().task
                except Exception:
                    requested_payload = None
            backend = fields.get("backend")
            if not backend and provenance_value is not None:
                backend = getattr(provenance_value, "adapter_id", None)
            backend = str(backend or "diffusers")
            metadata: dict[str, Any] = {
                "schema_version": 1,
                "id": safe_id,
                "created_at": created_at,
                "model": fields.get("model") or (
                    getattr(getattr(provenance_value, "model", None), "model_id", None)
                    if provenance_value is not None
                    else None
                ) or "unknown",
                "model_revision": fields.get("model_revision"),
                "backend": backend,
                "engine_id": run.engine_id,
                "installation_id": run.installation_id,
                "runtime_profile_id": run.runtime.profile_id,
                "task_type": run.task_type,
                "requested_payload": requested_payload,
                "effective_payload": effective_payload,
                "warnings": warnings,
                "opus_exports": [str((final_dir / relative).relative_to(root_path))
                                 for relative in opus_relatives],
                "effective_compute": fields.get("effective_compute"),
                "caption": caption,
                "lyrics": lyrics,
                "instrumental": bool(
                    fields.get("instrumental", False)
                ),
                "caption_sha256": sha256_text(caption),
                "lyrics_sha256": sha256_text(lyrics),
                "seed": int(resolved_seed) if resolved_seed is not None else None,
                "requested_duration": requested_duration_value,
                "actual_duration": float(primary_audio["duration"]),
                "sample_rate": int(primary_audio["sample_rate"]),
                "channels": int(primary_audio["channels"]),
                "subtype": str(primary_audio["subtype"]),
                "bit_depth": int(primary_audio["bit_depth"]),
                "frames": int(primary_audio["frames"]),
                "memory_mode": fields.get("memory_mode") or fields.get("effective_memory_mode"),
                "requested_memory_mode": (
                    fields.get("requested_memory_mode")
                    or fields.get("memory_mode")
                ),
                "effective_memory_mode": (
                    fields.get("effective_memory_mode")
                    or fields.get("memory_mode")
                ),
                "dtype": fields.get("dtype"),
                "gpu": fields.get("gpu"),
                "torch_version": fields.get("torch_version"),
                "diffusers_version_or_commit": fields.get(
                    "diffusers_version_or_commit"
                ),
                "runtime_version_or_revision": fields.get(
                    "runtime_version_or_revision"
                ),
                "runtime_package": fields.get("runtime_package"),
                "runtime_pinned_revision": fields.get("runtime_pinned_revision"),
                "runtime_observed_revision": fields.get("runtime_observed_revision"),
                "runtime_version": fields.get("runtime_version"),
                "app_source_revision": fields.get("app_source_revision"),
                "python_executable": fields.get("python_executable"),
                "model_components": (
                    dict(getattr(provenance_value, "model_components", {}) or {})
                    if provenance_value is not None
                    else fields.get("model_components")
                ),
                "generation_seconds": float(fields.get("generation_seconds") or 0.0),
                "type": job_type_value,
                "audio_path": primary_path,
                "run": run.to_record().model_dump(mode="json"),
                "artifacts": artifact_records,
                "provenance": result.provenance.model_dump(mode="json"),
            }
            saved = self.save_metadata(
                metadata,
                history_id=safe_id,
            )
        except BaseException as exc:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            if committed and final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            if isinstance(exc, OutputWriteError):
                raise
            raise OutputWriteError(
                "Execution artifacts could not be finalized",
                cause=exc,
            ) from exc

        self.prune()
        returned = dict(saved)
        returned["_storage_root"] = str(self.root)
        return returned

    save = save_generation

    @staticmethod
    def _normalize_record(record: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(record)

        # Files written before foundation work have no schema_version.
        # Do not synthesize provenance that cannot be proven.
        if "schema_version" not in normalized:
            normalized["schema_version"] = 0

        return normalized

    @_synchronized
    def get(self, history_id: str) -> dict[str, Any]:
        try:
            metadata_path = self._metadata_path(history_id)
        except (TypeError, ValueError) as exc:
            raise HistoryNotFoundError() from exc
        try:
            return self._normalize_record(
                json.loads(metadata_path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise HistoryNotFoundError("History metadata is missing or corrupt", cause=exc)

    @_synchronized
    def audio_path(self, history_id: str) -> Path:
        try:
            metadata_path = self._metadata_path(history_id)
        except (TypeError, ValueError) as exc:
            raise HistoryNotFoundError() from exc
        audio = metadata_path.parent / "song.wav"
        try:
            audio.resolve().relative_to(self.root)
        except ValueError as exc:
            raise HistoryNotFoundError() from exc
        if not audio.is_file():
            raise HistoryNotFoundError("The history audio file was not found")
        return audio

    @_synchronized
    def list(self, *, limit: int | None = 100) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if limit is not None and limit <= 0:
            return records
        for metadata_path in self.root.glob("*/*/metadata.json"):
            # This glob is intentionally constrained to date/id directories;
            # recursive globbing could follow user-created symlink trees.
            if metadata_path.name != "metadata.json" or not metadata_path.is_file():
                continue
            try:
                resolved = metadata_path.resolve()
                resolved.relative_to(self.root)
                if not DATE_RE.fullmatch(metadata_path.parent.parent.name):
                    continue
                records.append(
                    self._normalize_record(
                        json.loads(resolved.read_text(encoding="utf-8"))
                    )
                )
            except ValueError:
                # A symlinked metadata file outside the configured root is
                # ignored rather than exposing arbitrary local files.
                continue
            except (OSError, json.JSONDecodeError):
                continue
        records.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        return records if limit is None else records[:limit]

    def _history_protected(self, history_id: str) -> bool:
        checker = getattr(self, "retention_guard", None)
        if checker is None:
            return False
        try:
            return bool(checker(history_id))
        except Exception:
            # Do not destroy editor inputs if a metadata DB is unavailable.
            return True

    @_synchronized
    def delete(self, history_id: str) -> None:
        if self._history_protected(history_id):
            from .errors import InvalidRequestError
            raise InvalidRequestError("This audio is retained by the editor or a derived run. Archive it in Audio Edit instead of deleting its source bytes.")
        try:
            metadata_path = self._metadata_path(history_id)
        except (TypeError, ValueError) as exc:
            raise HistoryNotFoundError() from exc
        record_dir = metadata_path.parent.resolve()
        try:
            record_dir.relative_to(self.root)
        except ValueError as exc:
            raise HistoryNotFoundError() from exc
        shutil.rmtree(record_dir)


# Friendly aliases for embedding applications and older tests.
OutputStore = HistoryStore
HistoryManager = HistoryStore


__all__ = [
    "HistoryStore",
    "HistoryManager",
    "OutputStore",
    "AudioWriteResult",
    "sha256_file",
    "sha256_text",
    "sanitize_component",
    "safe_output_path",
    "read_wav_metadata",
]
