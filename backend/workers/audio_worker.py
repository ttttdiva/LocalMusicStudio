"""Production CPU/AuK worker. Stdout is reserved exclusively for JSONL protocol.

No cloud Prompt Enhancer or cloud ASR is invoked. AuK weights and encoder must
already be installed locally. Cancellation is acknowledged at chunk boundaries;
no partially edited audio is ever published as a completed take.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import secrets
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

from ..audio_edit.contracts import AUK_REVISION, AukEditTask, AudioToolsTask
from ..runtime_protocol import MessageType, decode_message, encode_message, make_message


class AudioWorker:
    def __init__(self):
        self.engine_id = os.environ["LMS_WORKER_ENGINE_ID"]
        self.profile_id = os.environ["LMS_WORKER_PROFILE_ID"]
        self.adapter_id = os.environ["LMS_WORKER_ADAPTER_ID"]
        self.stdout = sys.stdout.buffer
        self.output_lock = threading.Lock()
        self.lock = threading.RLock()
        self.loaded = False
        self.closed = False
        self.engine = None
        self.installation = {}
        self.components = {}
        self.observed = {}
        self.runtime_revision = None
        self.load_warnings = []
        self.device = "cpu"
        self.dtype = "float32"
        self.active = None
        self.cancel_event = threading.Event()

    def send(self, kind, request_id=None, **payload):
        with self.output_lock:
            self.stdout.write(encode_message(make_message(kind, request_id=request_id, payload=payload)))
            self.stdout.flush()

    def identity(self):
        model = self.installation.get("identity") or self.installation
        return dict(worker_kind="auk" if self.engine_id == "auk" else "audio-tools", protocol_version=1,
            model_id=model.get("model_id"), model_pinned_revision=model.get("pinned_revision"),
            model_observed_revision=self.observed.get("primary", {}).get("observed_revision") or model.get("observed_revision"), runtime_package=self.engine_id,
            runtime_version=importlib.metadata.version("auk") if self.engine is not None else "1",
            runtime_pinned_revision=AUK_REVISION if self.engine_id == "auk" else None,
            runtime_observed_revision=self.runtime_revision,
            component_models={role: {**(item.get("identity") or item), **self.observed.get(role, {})} for role, item in self.components.items()},
            snapshot_verification=self.observed,
            python_executable=sys.executable)

    def hello_payload(self):
        return dict(engine_id=self.engine_id, profile_id=self.profile_id, adapter_id=self.adapter_id,
            protocol_version=1, python_version=platform.python_version(), python_executable=sys.executable,
            worker_kind=self.engine_id, runtime_identity=self.identity(), capabilities=dict(
                max_concurrency=1, streaming=False, interruptible=True, supports_terminate=True,
                requires_explicit_load=True, multi_artifact=True,
                device_families=["cuda" if self.engine_id == "auk" else "cpu"],
                output_media_types=["audio/wav", "application/json"]))

    def load(self, payload):
        self.loaded = False
        self.engine = None
        # Initialize native audio/DSP DLLs on the protocol thread before it
        # blocks reading stdin. First-loading NumPy/OpenBLAS in the execution
        # thread can deadlock with Windows DLL initialization.
        import numpy  # noqa: F401
        import soundfile  # noqa: F401
        import scipy.signal  # noqa: F401
        gc.collect()
        if self.engine_id == "auk" and "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()
        self.installation = dict(payload.get("installation") or {})
        self.components = dict(payload.get("components") or {})
        profile = payload.get("runtime_profile") or {}
        self.device = profile.get("device", "cpu")
        self.dtype = profile.get("dtype", "float32")
        self.observed = {}
        self.load_warnings = []
        if self.engine_id == "auk":
            from ..audio_edit.model_files import inspect_snapshot, missing_model_files
            package = importlib.metadata.distribution("auk")
            direct = json.loads(package.read_text("direct_url.json") or "{}")
            installed_commit = direct.get("vcs_info", {}).get("commit_id")
            if installed_commit != AUK_REVISION:
                raise ValueError("AuK source revision differs from the pinned integration; run scripts/setup_auk.py")
            self.runtime_revision = installed_commit
            import torch
            from auk.infer.infer_auk import AukInfer
            if not self.device.startswith("cuda") or not torch.cuda.is_available():
                raise RuntimeError("AuK CUDA runtime unavailable; install a matching PyTorch wheel in .venv-auk")
            location = self.installation.get("location")
            model_id = self.installation.get("model_id") or (self.installation.get("identity") or {}).get("model_id")
            names = {"tencent/AuK": "auk_base.safetensors", "tencent/AuK-Flash": "auk_flash.safetensors"}
            if model_id not in names or not location:
                raise ValueError("Select an AuK Base/Flash installation, not the encoder")
            root = Path(location).expanduser().resolve(strict=True)
            encoder_location = (self.components.get("encoder") or {}).get("location")
            if not encoder_location: raise ValueError("AuK encoder installation is missing")
            encoder = Path(encoder_location).expanduser().resolve(strict=True)
            for directory, identity in ((root, model_id), (encoder, "Qwen/Qwen2.5-Omni-3B")):
                missing = missing_model_files(directory, identity)
                if missing:
                    raise ValueError(f"Missing {identity} files: {', '.join(missing)}")
            import yaml
            config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
            if (config["model"].get("name") == "AuK-Flash") != (model_id == "tencent/AuK-Flash"):
                raise ValueError("AuK Base/Flash configuration does not match the selected checkpoint; fixed Flash sampling must be preserved")
            for role, directory, identity_id, catalog in (
                ("primary", root, model_id, self.installation),
                ("encoder", encoder, "Qwen/Qwen2.5-Omni-3B", self.components["encoder"]),
            ):
                observed = inspect_snapshot(directory, identity_id, verify_hashes=True)
                pinned = catalog.get("pinned_revision") or (catalog.get("identity") or {}).get("pinned_revision")
                if pinned and observed["observed_revision"] != pinned:
                    raise ValueError(f"{role} snapshot does not match the selected pinned revision")
                self.observed[role] = observed
                if observed["verification"] == "no_receipt":
                    self.load_warnings.append(f"{role}: モデルの取得記録がなく、重みのrevisionは未検証です。")
            self.engine = AukInfer(config_path=str(root / "config.yaml"), ckpt_path=str(root / names[model_id]),
                device=self.device, dtype={"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}[self.dtype], qwen_path=str(encoder))
        self.loaded = True

    def infer(self, data, rate, instruction, seconds, seed):
        import numpy as np
        import torch
        from ..audio_edit.dsp import resample
        content = [{"type": "text", "text": instruction}]
        audio = None
        if data is not None:
            audio = (torch.from_numpy(np.ascontiguousarray(data.T)), rate)
            # Qwen receives a 16kHz array; VAE receives the original tuple.
            # This avoids temporary audio URLs and makes offline behavior explicit.
            content.append({"type": "audio", "audio": resample(data, rate, 16000)[:, 0]})
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        output, sample_rate = self.engine.generate([{ "role": "user", "content": content}], audio=audio,
            gen_seconds=seconds, seed=seed)
        output = output.detach().float().cpu()
        if output.ndim == 1:
            output = output.unsqueeze(0)
        if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] == 0 or not torch.isfinite(output).all():
            raise ValueError("AuK returned invalid mono output")
        return output.numpy().T, int(sample_rate)

    @staticmethod
    def source(payload, task, stage):
        import numpy as np
        import soundfile as sf
        if task.source_artifact_id is None: return None, 24000, None
        desc = (payload.get("inputs") or {}).get("source")
        if not isinstance(desc, dict) or desc.get("artifact_id") != task.source_artifact_id:
            raise ValueError("Missing managed source descriptor")
        rel = Path(str(desc.get("relative_path", "")))
        if rel.is_absolute() or ".." in rel.parts: raise ValueError("Invalid source relative path")
        path = (stage / rel).resolve(strict=True)
        if not path.is_relative_to(stage): raise ValueError("Source escaped staging root")
        raw = path.read_bytes()
        if len(raw) != desc.get("size_bytes") or hashlib.sha256(raw).hexdigest() != desc.get("sha256"):
            raise ValueError("Managed source failed integrity verification")
        info = sf.info(str(path))
        if info.duration > 1800 or info.channels not in (1, 2) or info.samplerate > 192000 or info.frames * info.channels > 120_000_000:
            raise ValueError("Audio exceeds the supported duration/channel/decoded-size limits")
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        if not np.isfinite(data).all(): raise ValueError("Source contains NaN or infinity")
        return data, rate, desc

    def execute(self, message):
        request_id = message.request_id
        payload = message.payload
        run_id = str(payload.get("run_id"))
        started = time.perf_counter()
        try:
            # Third-party model code prints progress; keep protocol stdout clean.
            with redirect_stdout(sys.stderr):
                import soundfile as sf
                from ..audio_edit.dsp import run_edit, check_cancel
                task = (AukEditTask if self.engine_id == "auk" else AudioToolsTask).model_validate(payload["task"])
                stage = Path(payload["stage_dir"]).resolve(strict=True)
                allowed = Path(os.environ["LMS_WORKER_STAGING_ROOT"]).resolve()
                if stage == allowed or not stage.is_relative_to(allowed): raise ValueError("Invalid staging directory")
                data, rate, descriptor = self.source(payload, task, stage)
                seed = task.seed if task.seed is not None else secrets.randbelow(2**53)
                artifacts, plans, seeds = [], [], []
                for take in range(task.num_takes):
                    resolved_seed = (seed + take * 1009) % (2**53)
                    seeds.append(resolved_seed)
                    selected = task.model_copy(update={"seed": resolved_seed})
                    outputs, plan = run_edit(data, rate, selected,
                        infer=self.infer if self.engine_id == "auk" else None, cancel=self.cancel_event.is_set,
                        progress=lambda p: self.send(MessageType.PROGRESS, request_id, run_id=run_id,
                            step=p.get("step"), steps=p.get("steps"), message=f"Take {take + 1}/{task.num_takes}",
                            data={"take": take + 1, "takes": task.num_takes, **p}))
                    plans.append(plan)
                    for output in outputs:
                        check_cancel(self.cancel_event.is_set)
                        filename = f"take-{take}-{output['id']}.wav"
                        sf.write(str(stage / filename), output["audio"], output["sample_rate"], subtype="PCM_24")
                        info = sf.info(str(stage / filename))
                        raw = (stage / filename).read_bytes()
                        lineage = {"operation": task.operation, "selection_start": plan["start_seconds"], "selection_end": plan["end_seconds"], "seed": resolved_seed}
                        if descriptor:
                            lineage.update(source_artifact_id=task.source_artifact_id, source_sha256=descriptor["sha256"])
                        entry = dict(id=output["id"], key=output["id"], kind="audio", media_type="audio/wav", relative_path=filename,
                            sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw), take_index=take, lineage=lineage,
                            audio=dict(sample_rate=info.samplerate, channels=info.channels, subtype=info.subtype,
                                       bit_depth=24, frames=info.frames, duration=info.duration))
                        if descriptor and descriptor.get("parent_run_id"):
                            entry.update(parent_artifact_id=task.source_artifact_id, parent_run_id=descriptor["parent_run_id"])
                        artifacts.append(entry)
                report = json.dumps(dict(task=task.model_dump(), plans=plans, seeds=seeds, source=descriptor), ensure_ascii=False).encode()
                (stage / "edit-plan.json").write_bytes(report)
                artifacts.append(dict(id="edit.plan", key="edit.plan", kind="metadata", media_type="application/json", relative_path="edit-plan.json",
                    sha256=hashlib.sha256(report).hexdigest(), size_bytes=len(report), take_index=0, lineage={}))
                check_cancel(self.cancel_event.is_set)
                manifest = dict(schema_version=1, run_id=run_id, artifacts=artifacts)
                (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                effective = {**self.identity(), "device": self.device, "dtype": self.dtype,
                    "memory_mode": "full" if self.engine_id == "auk" else "none", "resolved_seed": seed, "resolved_seeds": seeds,
                    "generation_seconds": time.perf_counter() - started, "num_takes": task.num_takes,
                    "sampler": ({"nfe": 4, "cfg_strength": 0, "sway_sampling_coef": None,
                        "t_grid": [0.0, 0.07612049579620361, 0.2928932309150696, 0.6173166036605835, 1.0]}
                        if self.engine is not None and self.engine.is_flash else {"nfe": 32, "cfg_strength": 2, "sway_sampling_coef": -1.0}) if self.engine_id == "auk" else None}
            self.send(MessageType.RESULT, request_id, run_id=run_id, manifest=manifest, effective_compute=effective,
                effective_payload={**task.model_dump(), "duration": plans[0]["output_seconds"], "instruction": plans[0]["instruction"], "plans": plans},
                warnings=list(dict.fromkeys(self.load_warnings + [w for p in plans for w in p["warnings"]])))
        except Exception as exc:
            from ..audio_edit.dsp import EditCancelled
            if isinstance(exc, EditCancelled):
                self.send(MessageType.CANCELLED, request_id, run_id=run_id, cancelled=True, cooperative=True)
            else:
                print(f"Audio edit failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self.send(MessageType.ERROR, request_id, run_id=run_id, code="audio_edit_failed", message=str(exc))
        finally:
            with self.lock: self.active = None

    def handle(self, message):
        kind, rid, payload = message.type, message.request_id, message.payload
        if kind == MessageType.HELLO_ACK:
            ready = self.hello_payload()
            ready.pop("worker_kind", None)
            self.send(MessageType.READY, rid, **ready)
        elif kind in {MessageType.LOAD, MessageType.UNLOAD}:
            if self.active: raise RuntimeError("Audio edit is active")
            if kind == MessageType.LOAD:
                with redirect_stdout(sys.stderr): self.load(payload)
                self.send(MessageType.LOADED, rid, loaded=True, runtime_identity=self.identity())
            else:
                self.engine = None
                gc.collect()
                if self.engine_id == "auk" and "torch" in sys.modules:
                    sys.modules["torch"].cuda.empty_cache()
                self.loaded = False
                self.send(MessageType.UNLOADED, rid, loaded=False)
        elif kind == MessageType.EXECUTE:
            with self.lock:
                if not self.loaded or self.active: raise RuntimeError("Audio worker is not loaded or is busy")
                self.active = str(payload["run_id"])
                self.cancel_event.clear()
            threading.Thread(target=self.execute, args=(message,), daemon=True).start()
        elif kind == MessageType.CANCEL:
            if str(payload.get("run_id")) != self.active: raise ValueError("No matching active edit")
            self.cancel_event.set()
            self.send(MessageType.CANCELLED, rid, run_id=self.active, accepted=True, cooperative=True)
        elif kind == MessageType.SHUTDOWN:
            self.cancel_event.set()
            self.closed = True
            self.send(MessageType.SHUTDOWN_ACK, rid, shutdown=True)
        else: raise ValueError("Unsupported audio worker message")

    def run(self):
        self.send(MessageType.HELLO, **self.hello_payload())
        for raw in sys.stdin.buffer:
            message = None
            try:
                message = decode_message(raw)
                self.handle(message)
                if self.closed: break
            except Exception as exc:
                if message and message.type == MessageType.LOAD:
                    self.loaded = False
                    self.engine = None
                    gc.collect()
                    if self.engine_id == "auk" and "torch" in sys.modules:
                        sys.modules["torch"].cuda.empty_cache()
                self.send(MessageType.ERROR, message.request_id if message else None, code="audio_worker_error", message=str(exc))
        return 0


def main():
    return AudioWorker().run()


if __name__ == "__main__":
    raise SystemExit(main())
