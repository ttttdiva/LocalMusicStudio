"""Durable source library and editor annotations on top of immutable Run/Artifact.

Audio bytes remain in HistoryStore; the small separate workspace DB contains
only labels, bookmarks and retention pins. It never accepts a filesystem path
from the client. Original uploads are retained as an additional immutable blob.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from ..engine_contracts import (ExecutionResult, GeneratedArtifact, ModelIdentity, ProvenanceRecord,
                                RunEnvelope, RunRuntimeSelection, RuntimeRevision)
from ..execution import ExecutionRun
from ..schemas import JobStatus
from ..errors import InvalidRequestError
from .contracts import MAX_AUDIO_SECONDS, OPERATION_MAP

MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_DECODED_SAMPLES = 120_000_000


class AudioWorkspace:
    def __init__(self, store, history, state_dir: Path):
        self.store, self.history = store, history
        self.import_limiter = asyncio.Semaphore(2)
        self.diagnostic_limiter = asyncio.Semaphore(1)
        self.db_path = Path(state_dir) / "audio-workspace.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS audio_notes(
                    artifact_id TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '', favorite INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0, regions_json TEXT NOT NULL DEFAULT '[]');
                CREATE TABLE IF NOT EXISTS pinned_history(id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS editor_state(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def protect(self, artifact_id: str):
        asset = self.store.get_artifact(artifact_id)
        if asset.get("media_type") != "audio/wav" or not asset.get("audio"):
            raise InvalidRequestError("Select a managed WAV audio artifact")
        run = self.store.get_run(asset["run_id"])
        if run["status"] != "completed":
            raise InvalidRequestError("The source run must be completed before editing")
        if run.get("history_id"):
            with closing(self.connect()) as db:
                db.execute("INSERT OR IGNORE INTO pinned_history VALUES(?)", (run["history_id"],))
        return asset

    def is_protected(self, history_id: str) -> bool:
        with closing(self.connect()) as db:
            if db.execute("SELECT 1 FROM pinned_history WHERE id=?", (history_id,)).fetchone(): return True
        with closing(self.store._connect()) as db:
            return bool(db.execute("""SELECT 1 FROM runs r WHERE r.history_id=? AND
                ((r.engine_id IN ('auk','audio-tools') AND r.status='completed') OR
                 EXISTS(SELECT 1 FROM runs child WHERE child.parent_run_id=r.id))""", (history_id,)).fetchone())

    def notes(self, artifact_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM audio_notes WHERE artifact_id=?", (artifact_id,)).fetchone()
        return dict(name=row["name"], note=row["note"], favorite=bool(row["favorite"]), archived=bool(row["archived"]),
                    regions=json.loads(row["regions_json"])) if row else dict(name="", note="", favorite=False, archived=False, regions=[])

    def asset(self, artifact_id):
        item = self.store.get_artifact(artifact_id)
        if item["media_type"] != "audio/wav": raise InvalidRequestError("Select an audio artifact")
        run = self.store.get_run(item["run_id"])
        notes = self.notes(artifact_id)
        task = run.get("requested_payload") or {}
        with closing(self.store._connect()) as db:
            take = db.execute("SELECT ordinal FROM takes WHERE id=?", (item["take_id"],)).fetchone()
        ordinal = int(take["ordinal"]) if take else 0
        name = notes["name"] or task.get("original_filename") or task.get("caption", "")[:70] or item["key"]
        if not notes["name"] and task.get("operation"):
            name = OPERATION_MAP.get(task["operation"], {}).get("label", task["operation"])
        if not notes["name"] and run["task_type"] != "audio-tools.import":
            name += f" · Take {ordinal + 1}"
            if item["key"] != "audio.primary": name += " · " + item["key"]
            if task.get("preview"): name += " · Preview"
        return {**item, **notes, "name": name, "take_index": ordinal,
                "engine_id": run["engine_id"], "operation": task.get("operation"), "project_id": run.get("project_id"),
                "history_id": run.get("history_id"), "warnings": [w if isinstance(w, str) else json.dumps(w, ensure_ascii=False) for w in run.get("warnings", [])],
                "url": f"/api/artifacts/{artifact_id}/download", "original_available": run["task_type"] == "audio-tools.import"}

    def list_assets(self, *, limit=100, offset=0, project_id=None, history_id=None):
        query = """SELECT a.id FROM artifacts a JOIN runs r ON a.run_id=r.id
                   WHERE a.media_type='audio/wav' AND r.status='completed'"""
        args = []
        if project_id:
            query += " AND r.project_id=?"
            args.append(project_id)
        if history_id:
            query += " AND r.history_id=?"
            args.append(history_id)
        query += " ORDER BY a.created_at DESC,a.id LIMIT ? OFFSET ?"
        args.extend([limit, offset])
        with closing(self.store._connect()) as db:
            ids = [r["id"] for r in db.execute(query, args).fetchall()]
        return [self.asset(i) for i in ids]

    def update(self, artifact_id, values):
        self.protect(artifact_id)
        old = self.notes(artifact_id)
        old.update(values)
        duration = self.store.get_artifact(artifact_id)["audio"]["duration"]
        for region in old["regions"]:
            if region["end"] > duration or region["start"] >= region["end"]:
                raise InvalidRequestError("Saved region is outside the source duration")
        with closing(self.connect()) as db:
            db.execute("""INSERT INTO audio_notes VALUES(?,?,?,?,?,?) ON CONFLICT(artifact_id) DO UPDATE SET
                name=excluded.name,note=excluded.note,favorite=excluded.favorite,archived=excluded.archived,regions_json=excluded.regions_json""",
                (artifact_id, old["name"], old["note"], int(old["favorite"]), int(old["archived"]), json.dumps(old["regions"], ensure_ascii=False)))
        return self.asset(artifact_id)

    def import_audio(self, raw: bytes, filename: str, project_id: str | None):
        import numpy as np
        import soundfile as sf
        if not raw or len(raw) > MAX_UPLOAD_BYTES: raise InvalidRequestError("Audio upload must be between 1 byte and 256 MiB")
        try:
            info = sf.info(io.BytesIO(raw))
            if info.format not in {"WAV", "WAVEX", "FLAC", "OGG", "AIFF", "MP3"}:
                raise ValueError("Unsupported audio container")
            if info.channels not in (1, 2) or not 8000 <= info.samplerate <= 192000:
                raise ValueError("Use mono/stereo audio at 8–192 kHz")
            if not 0 < info.duration <= MAX_AUDIO_SECONDS or info.frames * info.channels > MAX_DECODED_SAMPLES:
                raise ValueError("Audio exceeds the duration or decoded sample limit")
            data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            if not len(data) or not np.isfinite(data).all(): raise ValueError("Non-finite or empty audio")
        except (ValueError, RuntimeError) as exc:
            raise InvalidRequestError(f"Audio could not be decoded: {exc}") from exc
        if project_id: self.store.get_project(project_id)
        safe_name = Path(filename.replace("\\", "/")).name[:180] or "Imported audio"
        source_hash = hashlib.sha256(raw).hexdigest()
        envelope = RunEnvelope(id=str(uuid.uuid4()), engine_id="audio-tools", installation_id="audio-tools.builtin",
            task_type="audio-tools.import", task={"original_filename": safe_name, "original_sha256": source_hash},
            runtime=RunRuntimeSelection(profile_id="audio-tools.cpu"), project_id=project_id)
        run = ExecutionRun(envelope=envelope, _event_sink=self.store.persist_execution_event)
        run.emit(JobStatus.QUEUED, "queued")
        run.started_at = datetime.now(timezone.utc)
        saved = None
        try:
            run.emit(JobStatus.LOADING, "decoding_upload")
            run.emit(JobStatus.GENERATING, "importing")
            warnings = ["編集用WAVへ変換しました。アップロード原本は別アーティファクトとして保持しています。"]
            if float(np.max(np.abs(data))) > 1: warnings.append("原本に0 dBFS超過があり、編集用PCMではクリップします。原本は変更していません。")
            result = ExecutionResult(artifacts=(
                GeneratedArtifact(id="audio.primary", kind="source_audio", media_type="audio/wav", payload=data.T,
                    metadata={"sample_rate": rate, "channels": data.shape[1], "subtype": "PCM_24"}),
                GeneratedArtifact(id="file.original", kind="original_upload", media_type="application/octet-stream", payload=raw),
            ), provenance=ProvenanceRecord(engine_id="audio-tools", installation_id="audio-tools.builtin",
                runtime_profile_id="audio-tools.cpu", adapter_id="audio-tools.native", model=ModelIdentity(model_id="local/audio-tools"),
                runtime=RuntimeRevision(package_name="soundfile", observed_version=sf.__version__), device="cpu", dtype="float32"),
                history_fields={"caption": safe_name, "requested_duration": len(data) / rate,
                    "backend": "audio-import", "warnings": warnings, "effective_payload": envelope.task})
            run.emit(JobStatus.SAVING, "saving")
            saved = self.history.save_execution(envelope, result)
            run.history_record = saved
            run.history_id = saved["id"]
            run.finished_at = datetime.now(timezone.utc)
            run.emit(JobStatus.COMPLETED, "completed")
        except BaseException:
            if saved:
                self.history.delete(saved["id"])
            run.finished_at = datetime.now(timezone.utc)
            run.emit(JobStatus.FAILED, "failed")
            raise
        artifact = next(a for take in self.store.list_takes(run.id) for a in take["artifacts"] if a["media_type"] == "audio/wav")
        self.protect(artifact["id"])
        return self.asset(artifact["id"])

    def waveform(self, artifact_id: str, bins: int):
        import numpy as np
        import soundfile as sf
        self.protect(artifact_id)
        path, _ = self.store.resolve_artifact_file(artifact_id)
        info = sf.info(str(path))
        bins = min(bins, info.frames)
        # Read buckets, not a browser-sized decoded copy of the entire file.
        peaks, peak, sum_squares, clips, count = [], 0.0, 0.0, 0, 0
        with sf.SoundFile(str(path)) as handle:
            for index in range(bins):
                end = round((index + 1) * info.frames / bins)
                values = handle.read(end - handle.tell(), dtype="float32", always_2d=True)
                if not np.isfinite(values).all(): raise InvalidRequestError("Audio contains non-finite samples")
                abs_values = np.abs(values)
                peaks.append([[float(x.min()), float(x.max())] for x in values.T])
                peak = max(peak, float(abs_values.max()))
                sum_squares += float(np.square(values.astype(np.float64)).sum())
                clips += int(np.sum(abs_values >= .9999))
                count += values.size
        return dict(peaks=peaks, duration=info.duration, sample_rate=info.samplerate, channels=info.channels,
            peak_dbfs=20 * math.log10(peak) if peak else None,
            rms_dbfs=10 * math.log10(sum_squares / count) if sum_squares else None, clipping_ratio=clips / count)

    def get_state(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT payload FROM editor_state WHERE id='default'").fetchone()
        return json.loads(row["payload"]) if row else {}

    def save_state(self, values):
        serialized = json.dumps(values, ensure_ascii=False, allow_nan=False)
        if len(serialized.encode()) > 64000: raise InvalidRequestError("Editor state is too large")
        with closing(self.connect()) as db:
            db.execute("INSERT INTO editor_state VALUES('default',?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload", (serialized,))
        return values
