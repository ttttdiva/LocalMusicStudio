"""ACE Music v1 Flash worker: a protocol bridge to the official HTTP service.

No model code runs here.  LOAD starts (or adopts) the official ``acemusic``
service with the BF16 model folder and waits until it reports ``ready``;
EXECUTE creates one song through ``POST /api/sessions`` (or ``/retake``),
follows ``/events`` and stores the official WAV, ABC score and metadata as
managed artifacts; CANCEL calls the official ``/stop``; UNLOAD and SHUTDOWN
send ``POST /api/shutdown`` so the service's GPU memory is released.
Stdout is reserved for the JSONL protocol.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from ..acemusic_flash import paths as flash
from ..acemusic_flash.contracts import FlashGenerateTask, FlashRetakeTask
from ..acemusic_flash.models import MODEL_REVISION, verify_models
from ..acemusic_flash.service import AceMusicClient, AceMusicServiceError, ServiceController
from ..runtime_protocol import MessageType
from .audio_worker import AudioWorker

TERMINAL = {"complete", "stopped", "failed"}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class GpuSampler:
    """Samples whole-GPU memory with nvidia-smi while a song is generated."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.peak_mib: int | None = None
        self.baseline_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def read() -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                                 capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW)
            return int(out.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def start(self) -> None:
        self.baseline_mib = self.read()
        self.peak_mib = self.baseline_mib

        def loop() -> None:
            while not self._stop.wait(self.interval):
                value = self.read()
                if value is not None and (self.peak_mib is None or value > self.peak_mib):
                    self.peak_mib = value

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=6)


def wav_info(raw: bytes) -> dict[str, Any]:
    import soundfile as sf

    info = sf.info(io.BytesIO(raw))
    return {"sample_rate": info.samplerate, "channels": info.channels, "frames": info.frames,
            "duration": info.duration, "subtype": info.subtype, "format": info.format}


class FlashWorker(AudioWorker):
    def __init__(self) -> None:
        super().__init__()
        self.controller: ServiceController | None = None
        self.client: AceMusicClient | None = None
        self.service_info: dict[str, Any] = {}
        self.service_version: str | None = None
        self.launch: dict[str, Any] = {}
        self.model_report: dict[str, Any] = {}
        self.session_id: str | None = None
        self.device = "cuda:0"
        self.dtype = "bfloat16"

    # Identity --------------------------------------------------------------
    def identity(self) -> dict[str, Any]:
        model = self.installation.get("identity") or self.installation
        verified = bool(self.model_report.get("loadable"))
        return {
            "worker_kind": flash.ENGINE_ID,
            "protocol_version": 1,
            "model_id": model.get("model_id") or flash.MODEL_REPOSITORY,
            "model_pinned_revision": model.get("pinned_revision") or MODEL_REVISION,
            "model_observed_revision": MODEL_REVISION if verified else None,
            "runtime_package": "acemusic",
            "runtime_version": self.service_version,
            "runtime_pinned_revision": flash.RUNTIME_TAG,
            "runtime_observed_revision": f"v{self.service_version}" if self.service_version else None,
            "service_url": self.client.base_url if self.client else None,
            "service_owned": bool(self.controller and self.controller.handle and self.controller.handle.owned),
            "lm_backend": self.service_info.get("lm_backend"),
            "flash_precision": self.service_info.get("flash_precision"),
            "audio_backend": self.service_info.get("audio_backend"),
            "audio_device": self.service_info.get("audio_device"),
            "python_executable": sys.executable,
        }

    def hello_payload(self) -> dict[str, Any]:
        value = super().hello_payload()
        value["worker_kind"] = flash.ENGINE_ID
        value["capabilities"] = {
            "max_concurrency": 1, "streaming": True, "interruptible": True, "supports_terminate": True,
            "requires_explicit_load": True, "multi_artifact": True, "device_families": ["cuda"],
            "output_media_types": ["audio/wav", "text/vnd.abc", "application/json"],
        }
        return value

    # Lifecycle -------------------------------------------------------------
    def load(self, payload: dict[str, Any], request_id: str | None = None) -> None:
        import soundfile  # noqa: F401  (initialise native DLLs on this thread)

        def report(message: str, data: dict[str, Any]) -> None:
            # PROGRESS for the LOAD request; queued Runs show it as events.
            if request_id is not None:
                self.send(MessageType.PROGRESS, request_id, run_id="load", message=message, data=data)

        self.loaded = False
        self.installation = dict(payload.get("installation") or {})
        profile = payload.get("runtime_profile") or {}
        self.device = str(profile.get("device") or "cuda:0")
        location = self.installation.get("location")
        models = Path(location) if location else flash.models_dir()
        self.model_report = verify_models(models, hash_small=True)
        if not self.model_report["loadable"]:
            raise AceMusicServiceError(
                "ACE Music v1 Flash model folder is incomplete: "
                + ", ".join(self.model_report["missing"] + [x["path"] for x in self.model_report["wrong_size"]]
                            + self.model_report["wrong_hash"])[:600],
                code="acemusic_models_incomplete")
        self.load_warnings = []
        if not self.model_report["complete"]:
            self.load_warnings.append("Optional DSpark drafter files are missing; the default NVIDIA launch does not need them.")
        self.controller = ServiceController(models=models)
        try:
            handle = self.controller.ensure_started(timeout=float(os.getenv("ACEMUSIC_FLASH_LOAD_TIMEOUT", "1800")),
                                                    progress=report)
            self.client = AceMusicClient(handle.url)
            self.service_version = str(self.client.identity().get("version") or "") or None
            self.service_info = self.client.info()
        except Exception:
            # Never leave a half-started service holding GPU memory.
            try:
                self.controller.stop(timeout=30)
            finally:
                self.client = None
            raise
        try:
            self.launch = self.client.launch()
        except AceMusicServiceError:
            self.launch = {}
        if not handle.owned:
            self.load_warnings.append("74 reused an ACE Music service that was already running from its runtime folder.")
        self.loaded = True

    def release(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.controller is not None:
            result = self.controller.stop(timeout=float(os.getenv("ACEMUSIC_FLASH_SHUTDOWN_TIMEOUT", "60")))
        self.client = None
        self.loaded = False
        return result

    def handle(self, message):  # noqa: C901 - protocol dispatch
        kind, rid, payload = message.type, message.request_id, message.payload
        if kind == MessageType.HELLO_ACK:
            ready = self.hello_payload()
            ready.pop("worker_kind", None)
            self.send(MessageType.READY, rid, **ready)
        elif kind == MessageType.LOAD:
            if self.active:
                raise RuntimeError("A song is being generated")
            with redirect_stdout(sys.stderr):
                self.load(payload, rid)
            self.send(MessageType.LOADED, rid, loaded=True,
                      runtime_identity={**self.identity(), "load_warnings": list(self.load_warnings)})
        elif kind == MessageType.UNLOAD:
            if self.active:
                raise RuntimeError("A song is being generated")
            with redirect_stdout(sys.stderr):
                result = self.release()
            print(f"ACE Music service released: {json.dumps(result)}", file=sys.stderr, flush=True)
            self.send(MessageType.UNLOADED, rid, loaded=False)
        elif kind == MessageType.EXECUTE:
            with self.lock:
                if not self.loaded or self.active:
                    raise RuntimeError("ACE Music worker is not loaded or is busy")
                self.active = str(payload["run_id"])
                self.cancel_event.clear()
            threading.Thread(target=self.execute, args=(message,), daemon=True).start()
        elif kind == MessageType.CANCEL:
            if str(payload.get("run_id")) != self.active:
                raise ValueError("No matching active song")
            self.cancel_event.set()
            self.send(MessageType.CANCELLED, rid, run_id=self.active, accepted=True, cooperative=True)
        elif kind == MessageType.SHUTDOWN:
            self.cancel_event.set()
            with redirect_stdout(sys.stderr):
                try:
                    self.release()
                except Exception as exc:  # shutdown must still be acknowledged
                    print(f"ACE Music shutdown failed: {exc}", file=sys.stderr, flush=True)
            self.closed = True
            self.send(MessageType.SHUTDOWN_ACK, rid, shutdown=True)
        else:
            raise ValueError("Unsupported ACE Music worker message")

    # Execution -------------------------------------------------------------
    def _ensure_service(self, progress=None) -> AceMusicClient:
        if self.client is not None and self.client.is_acemusic():
            return self.client
        # The service went away (crash, external stop): restart it on the
        # same model folder instead of failing every later run.
        if self.controller is None:
            raise AceMusicServiceError("ACE Music service is not loaded", code="acemusic_not_loaded")
        self.controller.handle = None
        handle = self.controller.ensure_started(progress=progress)
        self.client = AceMusicClient(handle.url)
        self.service_info = self.client.info()
        return self.client

    def progress(self, rid: str, run_id: str, message: str, data: dict[str, Any]) -> None:
        fraction = data.get("fraction")
        extra = {"fraction": float(fraction)} if isinstance(fraction, (int, float)) and 0 <= fraction <= 1 else {}
        self.send(MessageType.PROGRESS, rid, run_id=run_id, message=message, data=data, **extra)

    def execute(self, message) -> None:  # noqa: C901 - one linear song lifecycle
        rid, payload = message.request_id, message.payload
        run_id = str(payload["run_id"])
        started = time.perf_counter()
        sampler = GpuSampler()
        session_id: str | None = None
        try:
            with redirect_stdout(sys.stderr):
                raw_task = dict(payload["task"])
                task_type = str(raw_task.pop("task_type", flash.TASK_ID))
                stage = Path(payload["stage_dir"]).resolve(strict=True)
                allowed = Path(os.environ["LMS_WORKER_STAGING_ROOT"]).resolve()
                if stage == allowed or not stage.is_relative_to(allowed):
                    raise ValueError("Invalid staging directory")
                client = self._ensure_service(lambda message, data: self.progress(rid, run_id, message, data))
                sampler.start()
                if task_type.endswith(".retake"):
                    task = FlashRetakeTask.model_validate(raw_task)
                    if not task.source_session_id:
                        raise ValueError("The source take has no official ACE Music song id")
                    body: dict[str, Any] = {"seconds": task.keep_seconds}
                    if task.seed is not None:
                        body["seed"] = task.seed
                    created = client.retake(task.source_session_id, body)
                    requested = {"retake_of": task.source_session_id, **body}
                    expected_duration = None
                else:
                    task = FlashGenerateTask.model_validate(raw_task)
                    requested = task.service_request()
                    created = client.create_session(requested)
                    expected_duration = task.duration
                session_id = str(created["id"])
                self.session_id = session_id
                options = dict(created.get("options") or {})
                base = {"session_id": session_id, "service_url": client.base_url, "phase": "queued"}
                self.progress(rid, run_id, f"ACE Music song {session_id[:8]} {created.get('status', 'queued')}", base)

                since = 0
                status = str(created.get("status") or "queued")
                metadata: dict[str, Any] = {}
                abc_text = None
                stage_tokens: dict[str, Any] = {}
                stage_ends: list[dict[str, Any]] = []
                audio_end = 0
                first_pcm = None
                warnings: list[str] = []
                errors: list[str] = []
                fork: dict[str, Any] | None = None
                windows = {"dit": [], "decoder": []}
                last_sent = 0.0
                stop_requested = False
                while True:
                    if self.cancel_event.is_set() and not stop_requested:
                        stop_requested = True
                        try:
                            client.stop(session_id)
                        except AceMusicServiceError as exc:
                            print(f"stop request failed: {exc}", file=sys.stderr, flush=True)
                    page = client.events(session_id, since)
                    batch = page.get("events", [])
                    # The service returns at most 256 events per call; keep
                    # reading without sleeping until caught up.
                    behind = len(batch) >= 256
                    for event in batch:
                        since = max(since, int(event.get("seq", since)))
                        name = event.get("event")
                        if name == "metadata" and isinstance(event.get("metadata"), dict):
                            metadata = dict(event["metadata"])
                            if expected_duration is None and metadata.get("duration"):
                                expected_duration = float(metadata["duration"])
                        elif name in {"abc", "abc_final"}:
                            abc_text = event.get("text") or abc_text
                        elif name == "lm_progress":
                            stage_tokens[str(event.get("stage"))] = {"tokens": event.get("tokens"), "seconds": event.get("seconds")}
                        elif name == "stage_end":
                            stage_ends.append({k: event.get(k) for k in ("stage", "reason", "seconds", "tokens")})
                        elif name == "audio":
                            audio_end = max(audio_end, int(event.get("end") or 0))
                        elif name == "first_pcm":
                            first_pcm = event.get("elapsed")
                        elif name in windows:
                            windows[name].append({k: event.get(k) for k in ("start", "end", "seconds")})
                        elif name == "fork":
                            fork = {"source": event.get("source"), "seed": event.get("seed"), "cut": event.get("seconds") or event.get("cut")}
                        elif name == "warning" and event.get("message"):
                            warnings.append(str(event["message"]))
                        elif name == "error" and event.get("message"):
                            errors.append(str(event["message"]))
                        elif name == "status" and event.get("seed") is not None:
                            options.setdefault("seed", event.get("seed"))
                    status = str(page.get("status") or status)
                    now = time.perf_counter()
                    if now - last_sent >= 1.0 or status in TERMINAL:
                        last_sent = now
                        audio_seconds = audio_end / 48000.0
                        current_stage = next(reversed(stage_tokens), None) if stage_tokens else None
                        data = {**base, "phase": "music" if audio_end else (current_stage or status), "status": status,
                                "audio_seconds": round(audio_seconds, 2), "stage": current_stage,
                                "tokens": (stage_tokens.get(current_stage) or {}).get("tokens") if current_stage else None,
                                "first_audio_seconds": first_pcm, "elapsed_seconds": round(now - started, 2)}
                        if expected_duration:
                            data["fraction"] = max(0.0, min(1.0, audio_seconds / float(expected_duration)))
                        parts = [f"{current_stage or status}"]
                        if data["tokens"] is not None:
                            parts.append(f"{data['tokens']} tokens")
                        parts.append(f"{audio_seconds:.1f}s audio")
                        self.progress(rid, run_id, " · ".join(parts), data)
                    if behind:
                        continue
                    if status in TERMINAL:
                        break
                    if status == "paused" and not stop_requested:
                        raise AceMusicServiceError("The song was paused outside 74; resume or stop it in the official UI.",
                                                   code="acemusic_paused_externally")
                    time.sleep(0.5)

                if stop_requested or self.cancel_event.is_set():
                    raise InterruptedError("Cancelled")
                if status != "complete":
                    reason = errors[-1] if errors else f"song ended with status {status}"
                    raise AceMusicServiceError(f"ACE Music generation {status}: {reason}", code=f"acemusic_song_{status}")

                session = client.session(session_id)
                options = dict(session.get("options") or options)
                raw_wav = client.audio(session_id, "wav")
                source_info = wav_info(raw_wav)
                import soundfile as sf

                data_array, rate = sf.read(io.BytesIO(raw_wav), dtype="float32", always_2d=True)
                sf.write(str(stage / "song.wav"), data_array, rate, subtype="PCM_24")
                artifacts: list[dict[str, Any]] = []

                def artifact(filename: str, key: str, media_type: str, kind: str, extra: dict[str, Any] | None = None) -> None:
                    path = stage / filename
                    raw = path.read_bytes()
                    entry = {"id": key, "key": key, "kind": kind, "media_type": media_type, "relative_path": filename,
                             "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw), "take_index": 0,
                             "lineage": {"acemusic_session_id": session_id}}
                    entry.update(extra or {})
                    artifacts.append(entry)

                info = sf.info(str(stage / "song.wav"))
                artifact("song.wav", "audio.song", "audio/wav", "audio", {"audio": {
                    "sample_rate": info.samplerate, "channels": info.channels, "subtype": info.subtype,
                    "bit_depth": 24, "frames": info.frames, "duration": info.duration}})
                if abc_text:
                    (stage / "score.abc").write_text(abc_text, encoding="utf-8")
                    artifact("score.abc", "score.abc", "text/vnd.abc", "score")
                sampler.stop()
                wall = time.perf_counter() - started
                timing = {"wall_seconds": round(wall, 3), "first_audio_seconds": first_pcm,
                          "audio_seconds": round(info.duration, 3),
                          "realtime_factor": round(info.duration / wall, 3) if wall > 0 else None,
                          "stages": stage_ends, "dit_windows": len(windows["dit"]), "decoder_windows": len(windows["decoder"]),
                          "gpu_memory_baseline_mib": sampler.baseline_mib, "gpu_memory_peak_mib": sampler.peak_mib}
                report = {"session_id": session_id, "service_url": client.base_url, "service_version": self.service_version,
                          "request": requested, "options": options, "plan": metadata, "fork": fork,
                          "service_audio": source_info, "timing": timing, "warnings": warnings,
                          "service": {k: self.service_info.get(k) for k in ("lm_backend", "flash_precision", "audio_backend", "audio_device")},
                          "launch": self.launch.get("applied") if isinstance(self.launch, dict) else None}
                (stage / "flash.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                artifact("flash.json", "flash.report", "application/json", "metadata")
                manifest = {"schema_version": 1, "run_id": run_id, "artifacts": artifacts}
                (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                resolved_seed = options.get("seed")
                effective_payload = {
                    **({k: v for k, v in raw_task.items()}),
                    "acemusic_session_id": session_id,
                    "seed": resolved_seed,
                    "duration": round(info.duration, 3),
                    "requested_duration": options.get("duration"),
                    "abc": options.get("abc"),
                    "bpm": metadata.get("bpm", options.get("bpm")),
                    "keyscale": metadata.get("keyscale", options.get("keyscale")),
                    "timesignature": metadata.get("timesignature", options.get("timesignature")),
                    "language": metadata.get("language"),
                    "steps": options.get("steps"), "sampler": options.get("sampler"), "cfg_scale": options.get("cfg_scale"),
                    "streaming": options.get("streaming"),
                }
                if fork:
                    effective_payload["retake"] = fork
                all_warnings = list(dict.fromkeys(self.load_warnings + warnings))
                if not abc_text and options.get("abc"):
                    all_warnings.append("The service did not report an ABC score for this song.")
            self.send(MessageType.RESULT, rid, run_id=run_id, manifest=manifest, effective_payload=effective_payload,
                      warnings=all_warnings,
                      effective_compute={**self.identity(), "device": self.device, "dtype": "bfloat16",
                                         "memory_mode": "full", "resolved_seed": int(resolved_seed) if resolved_seed is not None else None,
                                         "generation_seconds": wall, "first_audio_seconds": first_pcm,
                                         "realtime_factor": timing["realtime_factor"],
                                         "gpu_memory_peak_mib": sampler.peak_mib,
                                         "gpu_memory_baseline_mib": sampler.baseline_mib,
                                         "acemusic_session_id": session_id})
        except InterruptedError:
            print(f"ACE Music song {session_id} stopped for cancellation", file=sys.stderr, flush=True)
            self.send(MessageType.CANCELLED, rid, run_id=run_id, cancelled=True, cooperative=True)
        except AceMusicServiceError as exc:
            traceback.print_exc(file=sys.stderr)
            self.send(MessageType.ERROR, rid, run_id=run_id, code=exc.code, message=str(exc),
                      details={**exc.details, "acemusic_session_id": session_id})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self.send(MessageType.ERROR, rid, run_id=run_id, code="acemusic_generation_failed", message=str(exc),
                      details={"acemusic_session_id": session_id})
        finally:
            sampler.stop()
            with self.lock:
                self.active = None
                self.session_id = None


def main() -> int:
    return FlashWorker().run()


if __name__ == "__main__":
    raise SystemExit(main())
