"""Small dependency-free child process for W3 lifecycle/integration tests.

This is not a production engine.  It emits protocol messages only on stdout,
keeps diagnostics on stderr, writes artifacts beneath the supplied staging
directory, and exercises cooperative cancellation/crash/error paths used by
the supervisor tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import struct
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Mapping

from ..runtime_protocol import (
    MessageType,
    ProtocolMessage,
    decode_message,
    encode_message,
    make_message,
)


def _identity() -> tuple[str, str, str]:
    return (
        os.getenv("LMS_WORKER_ENGINE_ID", "minimax-music3"),
        os.getenv("LMS_WORKER_PROFILE_ID", "minimax-music3.cuda-default"),
        os.getenv("LMS_WORKER_ADAPTER_ID", "reference"),
    )


def _write_stdout(message: ProtocolMessage) -> None:
    sys.stdout.buffer.write(encode_message(message))
    sys.stdout.buffer.flush()


def _write_wav(path: Path, *, seconds: float = 0.25, sample_rate: int = 8000) -> dict[str, Any]:
    frames = max(1, int(seconds * sample_rate))
    channels = 2
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        for index in range(frames):
            value = int(8000 * math.sin(index * 2 * math.pi * 220 / sample_rate))
            handle.writeframes(struct.pack("<hh", value, value))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "subtype": "PCM_16",
        "bit_depth": 16,
        "frames": frames,
        "duration": frames / sample_rate,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
    }


class ReferenceWorker:
    def __init__(self) -> None:
        self.engine_id, self.profile_id, self.adapter_id = _identity()
        self.loaded = False
        self.closed = False
        self._installation: dict[str, Any] = {}
        self._components: dict[str, dict[str, Any]] = {}
        # Reference mode participates in the same adapter contract as the
        # ACE worker without importing PEFT.  It echoes only the stable
        # identity fields needed by the control plane; no path is returned.
        self._adapter_snapshot: dict[str, Any] | None = None
        self._active: dict[str, threading.Event] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _installation_identity(value: Mapping[str, Any]) -> dict[str, Any]:
        """Return only immutable, JSON-shaped model identity fields.

        The reference worker is intentionally dependency-free, but it still
        participates in the same identity/provenance contract as production
        workers.  Never echo filesystem paths or arbitrary caller fields back
        as runtime identity.
        """

        nested = value.get("identity")
        identity = nested if isinstance(nested, Mapping) else {}
        model_id = value.get("model_id") or identity.get("model_id")
        if model_id in (None, ""):
            return {}
        result: dict[str, Any] = {"model_id": str(model_id)}
        installation_id = value.get("id")
        if installation_id not in (None, ""):
            result["installation_id"] = str(installation_id)
        for public, aliases in (
            ("pinned_revision", ("pinned_revision",)),
            ("observed_revision", ("observed_revision",)),
        ):
            observed = next(
                (
                    value.get(alias)
                    if value.get(alias) is not None
                    else identity.get(alias)
                    for alias in aliases
                ),
                None,
            )
            if observed is not None:
                result[public] = str(observed)
        return result

    def _runtime_identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "worker": "reference",
            "worker_kind": "reference",
            "protocol": 1,
            "protocol_version": 1,
            "adapter_id": self.adapter_id,
            "runtime_version": "reference-1",
            # Keep the historical package label used by W3 provenance tests;
            # this is a logical adapter name, not a Python distribution.
            "runtime_package": "reference",
            "python_executable": sys.executable,
        }
        model = self._installation_identity(self._installation)
        if model:
            identity.update(
                {
                    "model_id": model["model_id"],
                    "installation_id": model.get("installation_id"),
                    "model_pinned_revision": model.get("pinned_revision"),
                    "model_observed_revision": model.get("observed_revision"),
                }
            )
        if self._components:
            identity["component_models"] = {
                role: self._installation_identity(value)
                for role, value in self._components.items()
                if self._installation_identity(value)
            }
        if self._adapter_snapshot is not None:
            snapshot = self._adapter_snapshot
            asset = snapshot.get("asset") if isinstance(snapshot.get("asset"), Mapping) else snapshot
            adapter_identity = {
                key: value
                for key, value in {
                    "adapter_id": snapshot.get("adapter_id") or asset.get("adapter_id") or asset.get("asset_id") or asset.get("id"),
                    "adapter_installation_id": snapshot.get("adapter_installation_id") or asset.get("installation_id"),
                    "adapter_asset_id": snapshot.get("adapter_asset_id") or asset.get("asset_id") or asset.get("id"),
                    "format": snapshot.get("format") or asset.get("format"),
                    "content_sha256": snapshot.get("content_sha256") or asset.get("content_sha256") or asset.get("sha256"),
                    "base_installation_id": snapshot.get("base_installation_id") or asset.get("base_installation_id"),
                    "base_model_id": snapshot.get("base_model_id") or asset.get("base_model_id"),
                    "base_pinned_revision": snapshot.get("base_pinned_revision") or asset.get("base_pinned_revision"),
                    "scale": snapshot.get("scale") if snapshot.get("scale") is not None else asset.get("scale", 1.0),
                }.items()
                if value is not None
            }
            identity["model_adapter"] = adapter_identity
        return identity

    @staticmethod
    def _managed_source(
        task: Mapping[str, Any],
        payload: Mapping[str, Any],
        stage_dir: Path,
    ) -> dict[str, Any] | None:
        """Validate a control-plane managed source descriptor.

        Reference workers are used by browser/runtime integration tests, so
        they must exercise the same relative-path + hash/size boundary as a
        production worker.  The public task carries only ``source_artifact_id``;
        the control plane supplies the private descriptor under ``inputs``.
        """

        source_id = task.get("source_artifact_id")
        if source_id in (None, ""):
            return None
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_artifact_id must be a non-empty string")
        raw_inputs = payload.get("inputs")
        descriptor: Mapping[str, Any] | None = None
        if isinstance(raw_inputs, Mapping):
            candidate = raw_inputs.get("source")
            if isinstance(candidate, Mapping):
                descriptor = candidate
        elif isinstance(raw_inputs, list):
            for candidate in raw_inputs:
                if isinstance(candidate, Mapping) and (
                    candidate.get("role") == "source"
                    or candidate.get("artifact_id") == source_id
                ):
                    descriptor = candidate
                    break
        if descriptor is None:
            raise ValueError("managed source_artifact_id requires a control-plane input descriptor")
        if str(descriptor.get("artifact_id") or "") != source_id:
            raise ValueError("managed source descriptor artifact id does not match task source_artifact_id")
        relative_text = str(descriptor.get("relative_path") or "")
        relative = Path(relative_text)
        if (
            not relative_text
            or relative.is_absolute()
            or ".." in relative.parts
            or not relative.as_posix().startswith("inputs/")
        ):
            raise ValueError("managed source descriptor path must be relative")
        try:
            source_path = (stage_dir / relative).resolve(strict=True)
            source_path.relative_to(stage_dir.resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("managed source descriptor escaped the run staging directory") from exc
        if source_path.is_symlink() or not source_path.is_file():
            raise ValueError("managed source descriptor file is missing or unsafe")
        observed_size = source_path.stat().st_size
        expected_size = descriptor.get("size_bytes")
        if expected_size is not None and int(expected_size) != observed_size:
            raise ValueError("managed source descriptor size does not match staged file")
        observed_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        expected_hash = str(descriptor.get("sha256") or "").lower()
        if expected_hash and expected_hash != observed_hash:
            raise ValueError("managed source descriptor hash does not match staged file")
        return {
            "artifact_id": source_id,
            "parent_run_id": descriptor.get("parent_run_id"),
            "relative_path": relative.as_posix(),
            "sha256": observed_hash,
            "size_bytes": observed_size,
            "media_type": str(descriptor.get("media_type") or "audio/wav"),
        }

    def hello(self) -> None:
        _write_stdout(
            make_message(
                MessageType.HELLO,
                payload={
                    "engine_id": self.engine_id,
                    "profile_id": self.profile_id,
                    "adapter_id": self.adapter_id,
                    "protocol_version": 1,
                    "worker_kind": "reference",
                    "python_version": platform.python_version(),
                    "python_executable": sys.executable,
                    "runtime_identity": {
                        **self._runtime_identity(),
                    },
                    "capabilities": {
                        "streaming": True,
                        "interruptible": True,
                        "supports_terminate": True,
                        "multi_artifact": True,
                    },
                },
            )
        )

    def _run_execute(self, message: ProtocolMessage) -> None:
        payload = dict(message.payload)
        task_payload = payload.get("task")
        # W3 protocol keeps engine task/config opaque and nested.  Accept the
        # historical flat shape as a private compatibility fallback for
        # directly embedded test callers.
        task = dict(task_payload) if isinstance(task_payload, dict) else payload
        started = time.perf_counter()
        request_id = message.request_id
        run_id = str(payload.get("run_id") or request_id or uuid.uuid4())
        cancel_event = self._active[run_id]
        stage_dir = Path(str(payload.get("stage_dir", ""))).expanduser().resolve()
        try:
            if task.get("behavior") == "crash":
                print("reference worker intentional crash", file=sys.stderr, flush=True)
                os._exit(23)
            if task.get("behavior") == "malformed":
                sys.stdout.write("not-json\n")
                sys.stdout.flush()
                return
            duration = max(0.05, float(task.get("work_seconds", 0.1)))
            steps = max(1, min(100, int(task.get("progress_steps", 5))))
            managed_source = self._managed_source(task, payload, stage_dir)
            for index in range(steps):
                if cancel_event.is_set():
                    _write_stdout(make_message(MessageType.CANCELLED, request_id=request_id, payload={"run_id": run_id, "cancelled": True, "cooperative": True}))
                    return
                time.sleep(duration / steps)
                _write_stdout(make_message(MessageType.PROGRESS, request_id=request_id, payload={"run_id": run_id, "step": index + 1, "steps": steps, "fraction": (index + 1) / steps}))
            stage_dir.mkdir(parents=True, exist_ok=True)
            raw_take_count = task.get("num_takes", task.get("take_count", 1))
            try:
                take_count = int(raw_take_count)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("num_takes must be an integer") from exc
            if take_count < 1 or take_count > 16:
                raise ValueError("num_takes must be between 1 and 16")
            requested_artifact_id = str(task.get("artifact_id") or "audio.primary")
            base_seed = int(task.get("seed") or 0)
            resolved_seeds = [base_seed + take_index for take_index in range(take_count)]
            artifacts: list[dict[str, Any]] = []
            for take_index in range(take_count):
                filename = "song.wav" if take_index == 0 else f"song-{take_index}.wav"
                audio_path = stage_dir / filename
                audio = _write_wav(audio_path, seconds=float(task.get("audio_seconds", 0.25)))
                artifact_id = (
                    requested_artifact_id
                    if take_index == 0
                    else (
                        f"audio.take-{take_index}"
                        if requested_artifact_id == "audio.primary"
                        else f"{requested_artifact_id}.take-{take_index}"
                    )
                )
                lineage: dict[str, Any] = {}
                parent_artifact_id: str | None = None
                parent_run_id: str | None = None
                if managed_source is not None:
                    parent_artifact_id = str(managed_source["artifact_id"])
                    parent_run_id = (
                        str(managed_source["parent_run_id"])
                        if managed_source.get("parent_run_id") is not None
                        else None
                    )
                    lineage = {
                        "source_artifact_id": parent_artifact_id,
                        "source_relative_path": managed_source["relative_path"],
                        "source_sha256": managed_source["sha256"],
                        "source_size_bytes": managed_source["size_bytes"],
                    }
                    if parent_run_id is not None:
                        lineage["source_parent_run_id"] = parent_run_id
                artifact: dict[str, Any] = {
                    "id": artifact_id,
                    "key": artifact_id,
                    "kind": "audio",
                    "media_type": "audio/wav",
                    "relative_path": filename,
                    "sha256": audio["sha256"],
                    "size_bytes": audio["size_bytes"],
                    "audio": {key: audio[key] for key in ("sample_rate", "channels", "subtype", "bit_depth", "frames", "duration")},
                    "take_index": take_index,
                    "resolved_seed": resolved_seeds[take_index],
                    "lineage": lineage,
                }
                # Staging validation requires the parent run whenever an
                # artifact claims a parent.  A standalone protocol test may
                # provide only the managed id, in which case lineage remains
                # descriptive without becoming an invalid foreign key claim.
                if parent_artifact_id is not None and parent_run_id is not None:
                    artifact["parent_artifact_id"] = parent_artifact_id
                    artifact["parent_run_id"] = parent_run_id
                artifacts.append(artifact)
            if task.get("multi_artifact"):
                note_path = stage_dir / "notes.json"
                note_payload = json.dumps({"run_id": run_id, "source": "reference"}, separators=(",", ":")).encode("utf-8")
                note_path.write_bytes(note_payload)
                artifacts.append({
                    "id": "notes.json",
                    "key": "notes.json",
                    "kind": "metadata",
                    "media_type": "application/json",
                    "relative_path": "notes.json",
                    "sha256": hashlib.sha256(note_payload).hexdigest(),
                    "size_bytes": len(note_payload),
                    "take_index": 0,
                    "lineage": {},
                })
            manifest = {"schema_version": 1, "run_id": run_id, "artifacts": artifacts}
            # Manifest is the worker's claim, not the trust boundary.  The
            # supervisor re-hashes and re-reads every entry before finalizing.
            (stage_dir / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            # The browser integration harness can bind this dependency-free
            # worker to a catalog-owned CUDA profile without pretending to
            # perform GPU inference.  Normal unit tests leave the defaults
            # (CPU/float32) untouched.
            reported_device = os.getenv("LMS_WORKER_DEVICE", "cpu")
            reported_dtype = os.getenv("LMS_WORKER_DTYPE", "float32")
            effective_compute: dict[str, Any] = {
                "worker_pid": os.getpid(),
                "device": reported_device,
                "dtype": reported_dtype,
                "memory_mode": "none",
                "runtime_version": "reference-1",
                "resolved_seed": int(task.get("seed") or 0),
                "resolved_seeds": resolved_seeds,
                "generation_seconds": time.perf_counter() - started,
                "num_takes": take_count,
            }
            if self._adapter_snapshot is not None:
                adapter = self._runtime_identity().get("model_adapter")
                if isinstance(adapter, Mapping):
                    effective_compute["model_adapter"] = dict(adapter)
            runtime_identity = self._runtime_identity()
            for key in (
                "model_id",
                "model_pinned_revision",
                "model_observed_revision",
                "component_models",
                "runtime_package",
                "runtime_version",
            ):
                if runtime_identity.get(key) is not None:
                    effective_compute[key] = runtime_identity[key]
            if managed_source is not None:
                effective_compute["managed_source"] = managed_source
            _write_stdout(make_message(MessageType.RESULT, request_id=request_id, payload={"run_id": run_id, "manifest": manifest, "effective_compute": effective_compute, "effective_payload": dict(task)}))
        except Exception as exc:
            print(f"reference worker error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            _write_stdout(make_message(MessageType.ERROR, request_id=request_id, payload={"code": "worker_execute_failed", "message": str(exc), "run_id": run_id}))
        finally:
            with self._lock:
                self._active.pop(run_id, None)

    def handle(self, message: ProtocolMessage) -> None:
        if message.type is MessageType.HELLO_ACK:
            _write_stdout(make_message(MessageType.READY, request_id=message.request_id, payload={"engine_id": self.engine_id, "profile_id": self.profile_id, "adapter_id": self.adapter_id, "python_version": platform.python_version(), "python_executable": sys.executable, "runtime_identity": self._runtime_identity(), "capabilities": {"streaming": True, "interruptible": True, "supports_terminate": True, "multi_artifact": True}}))
        elif message.type is MessageType.LOAD:
            load_payload = dict(message.payload)
            installation = load_payload.get("installation")
            self._installation = dict(installation) if isinstance(installation, Mapping) else {}
            components = load_payload.get("components") or load_payload.get("component_installations")
            self._components = {
                str(role): dict(value)
                for role, value in components.items()
                if isinstance(components, Mapping) and isinstance(value, Mapping)
            } if isinstance(components, Mapping) else {}
            adapter = load_payload.get("adapter_snapshot") or load_payload.get("adapter")
            self._adapter_snapshot = dict(adapter) if isinstance(adapter, Mapping) else None
            self.loaded = True
            _write_stdout(make_message(MessageType.LOADED, request_id=message.request_id, payload={"loaded": True, "pid": os.getpid(), "engine_id": self.engine_id, "profile_id": self.profile_id, "runtime_identity": self._runtime_identity()}))
        elif message.type is MessageType.UNLOAD:
            self.loaded = False
            self._installation = {}
            self._components = {}
            self._adapter_snapshot = None
            _write_stdout(make_message(MessageType.UNLOADED, request_id=message.request_id, payload={"loaded": False}))
        elif message.type is MessageType.EXECUTE:
            if not self.loaded:
                _write_stdout(make_message(MessageType.ERROR, request_id=message.request_id, payload={"code": "worker_not_loaded", "message": "runtime worker is not loaded"}))
                return
            run_id = str(message.payload.get("run_id") or message.request_id)
            with self._lock:
                if self._active:
                    _write_stdout(make_message(MessageType.ERROR, request_id=message.request_id, payload={"code": "worker_busy", "message": "runtime worker already has an active run"}))
                    return
                self._active[run_id] = threading.Event()
            threading.Thread(target=self._run_execute, args=(message,), daemon=True, name=f"reference-run-{run_id}").start()
        elif message.type is MessageType.CANCEL:
            run_id = str(message.payload.get("run_id") or "")
            with self._lock:
                event = self._active.get(run_id)
            if event is None:
                _write_stdout(make_message(MessageType.ERROR, request_id=message.request_id, payload={"code": "run_not_found", "message": "active run was not found", "run_id": run_id}))
            else:
                event.set()
                _write_stdout(make_message(MessageType.CANCELLED, request_id=message.request_id, payload={"run_id": run_id, "accepted": True, "cooperative": True}))
        elif message.type is MessageType.SHUTDOWN:
            self.closed = True
            _write_stdout(make_message(MessageType.SHUTDOWN_ACK, request_id=message.request_id, payload={"shutdown": True}))

    def run(self) -> int:
        self.hello()
        for raw in sys.stdin.buffer:
            try:
                message = decode_message(raw)
                self.handle(message)
                if self.closed:
                    break
            except Exception as exc:
                print(f"reference worker protocol error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                try:
                    _write_stdout(make_message(MessageType.ERROR, payload={"code": "protocol_error", "message": str(exc)}))
                except Exception:
                    return 2
        return 0


def main() -> int:
    return ReferenceWorker().run()


if __name__ == "__main__":
    raise SystemExit(main())
