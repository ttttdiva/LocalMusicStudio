"""Actual official YuE2 and SheetSage2 inference, isolated and offline."""
from __future__ import annotations
import gc
import hashlib
import io
import json
import os
import re
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from .audio_worker import AudioWorker
from ..composition.contracts import Melody, YueTask, TranscribeTask, melody_abc
from ..runtime_protocol import MessageType

_SHEETSAGE_TAIL_GRID_ERROR = "cannot be represented on the decoded subbeat grid"
_SHEETSAGE_RETRY_PADDING_SECONDS = 1.0

def quantize_melody(tracks, bpm: int, clip_duration: float) -> Melody:
    def beat(seconds):
        return round(seconds * bpm / 60 * 4) / 4

    by_voice = {"Vocal": [], "Ins": []}
    for track in tracks:
        voice = "Ins" if "ins" in track.name.lower() else "Vocal"
        by_voice[voice].extend(
            note for note in track.notes
            if 36 <= note.pitch <= 96 and 0 <= note.start < min(note.end, clip_duration)
        )
    notes = []
    for voice, candidates in by_voice.items():
        cursor = 0.0
        for note in sorted(candidates, key=lambda item: (item.start, item.pitch, item.end)):
            start = beat(note.start)
            end = min(beat(clip_duration), max(start + .25, beat(min(note.end, clip_duration))))
            start = max(start, cursor)
            if end <= start:
                continue
            notes.append(dict(id=f"note-{len(notes)}", pitch=note.pitch, start=start,
                              duration=min(256, end - start), voice=voice))
            cursor = end
    return Melody(bpm=bpm, notes=notes)


class YueWorker(AudioWorker):
    def identity(self):
        import importlib.metadata
        return {"worker_kind": self.engine_id, "protocol_version": 1,
                "runtime_package": "yue2-infer" if self.engine_id == "yue2" else "transformers",
                "runtime_version": importlib.metadata.version("yue2-infer" if self.engine_id == "yue2" else "transformers"),
                "model_id": (self.installation.get("identity") or {}).get("model_id"),
                "model_pinned_revision": (self.installation.get("identity") or {}).get("pinned_revision"),
                "model_observed_revision": self.observed.get("primary"),
                "component_models": self.components, "python_executable": sys.executable}

    def hello_payload(self):
        value = super().hello_payload()
        value["capabilities"]["device_families"] = ["cuda"]
        value["capabilities"]["interruptible"] = self.engine_id == "yue2"
        value["capabilities"]["output_media_types"] = ["audio/wav", "application/json", "text/vnd.abc"]
        return value

    def load(self, payload):
        import torch
        import numpy  # native DLL initialization on the protocol thread
        import soundfile
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable in the isolated runtime")
        self.loaded = False
        self.installation = dict(payload["installation"])
        self.components = dict(payload.get("components") or {})
        profile = payload.get("runtime_profile") or {}
        self.device = profile.get("device", "cuda:0")
        self.dtype = profile.get("dtype", "bfloat16")
        root = Path(self.installation["location"]).resolve(strict=True)
        self.observed = {}
        for role, entry in {**self.components, "primary": self.installation}.items():
            directory = Path(entry["location"]).resolve(strict=True)
            receipt = json.loads((directory / "lms-receipt.json").read_text(encoding="utf-8"))
            expected = entry.get("identity") or entry
            if receipt["repository"] != expected["model_id"] or receipt["revision"] != expected["pinned_revision"]:
                raise ValueError("Model receipt does not match its catalog entry; run scripts/download_yue2.py")
            for name, recorded in receipt["files"].items():
                path = (directory / name).resolve(strict=True)
                if not path.is_relative_to(directory) or path.stat().st_size != recorded["size"]:
                    raise ValueError(f"Invalid model file: {name}")
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(8*1024*1024), b""): digest.update(block)
                if digest.hexdigest() != recorded["sha256"]: raise ValueError(f"Model checksum mismatch: {name}")
            self.observed[role] = receipt["revision"]
        if self.engine_id == "yue2":
            from yue2 import YuE2Pipeline
            vae = Path(self.components["vae"]["location"]).resolve(strict=True)
            self.engine = YuE2Pipeline.from_pretrained(str(root), vae=str(vae), device=self.device,
                local_files_only=True, memory_budget_gib=24,
                backend="torch-eager" if os.name == "nt" else "torch", progress=True, verify_hashes=False)
            self.engine._load_model()
        else:
            from transformers import AutoModel
            backbone = Path(self.components["backbone"]["location"]).resolve(strict=True)
            self.engine = AutoModel.from_pretrained(str(root), base_model_path=str(backbone),
                trust_remote_code=True, local_files_only=True).eval().to(self.device)
        self.loaded = True

    def handle(self, message):
        if message.type == MessageType.UNLOAD and not self.active:
            if self.engine_id == "yue2" and self.engine is not None: self.engine.close()
            self.engine = None
            gc.collect()
            if "torch" in sys.modules: sys.modules["torch"].cuda.empty_cache()
        return super().handle(message)

    def execute(self, message):
        rid, payload = message.request_id, message.payload
        run_id = str(payload["run_id"])
        started = time.perf_counter()
        try:
            with redirect_stdout(sys.stderr):
                import numpy as np
                import soundfile as sf
                task = (YueTask if self.engine_id == "yue2" else TranscribeTask).model_validate(payload["task"])
                stage = Path(payload["stage_dir"]).resolve(strict=True)
                allowed = Path(os.environ["LMS_WORKER_STAGING_ROOT"]).resolve()
                if stage == allowed or not stage.is_relative_to(allowed): raise ValueError("Invalid staging directory")
                artifacts = []
                def artifact(filename, key, media_type, kind):
                    path = stage / filename
                    entry = dict(id=key, key=key, kind=kind, media_type=media_type, relative_path=filename,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size, take_index=0)
                    if media_type == "audio/wav":
                        info = sf.info(str(path))
                        entry["audio"] = dict(sample_rate=info.samplerate, channels=info.channels, subtype=info.subtype,
                            bit_depth=24, frames=info.frames, duration=info.duration)
                    artifacts.append(entry)
                def progress(phase, count=0):
                    self.send(MessageType.PROGRESS, rid, run_id=run_id, message=f"{phase} · {count}", data={"phase": phase, "tokens": count})
                if self.engine_id == "yue2":
                    abc = melody_abc(task.melody) if task.use_melody else None
                    counts = {}
                    def on_token(phase, token):
                        counts[phase] = counts.get(phase, 0) + 1
                        if counts[phase] % 50 == 0: progress(phase, counts[phase])
                    progress("YuE2 score / semantic / synthesis")
                    song = self.engine(style=task.caption, lyrics=task.lyrics, cot=task.cot, abc=abc, seed=task.seed,
                        cfg_scale=task.cfg_scale, semantic_sampling={"max_tokens": task.max_tokens, "min_tokens": 1},
                        cancelled=self.cancel_event.is_set, on_token=on_token)
                    if self.cancel_event.is_set(): raise InterruptedError("Cancelled")
                    sf.write(str(stage / "song.wav"), song.audio, song.sample_rate, subtype="PCM_24")
                    score = song.abc or ""
                    truncated = any(song.truncated.values())
                    warnings = ["音高・リズムはABC譜による条件です。演奏の完全一致・声質・音色の継承は保証されません。"]
                    if truncated: warnings.append("トークン上限に達しました。曲の途中で終了しています。上限を増やして再生成してください。")
                    report = {"task": task.model_dump(), "input_abc": abc, "output_abc": score,
                              "input_abc_sha256": hashlib.sha256(abc.encode()).hexdigest() if abc else None,
                              "request_identity": song.request_identity,
                              "truncated": truncated, "truncation_by_stage": song.truncated,
                              "config": song.config, "weights": song.weights, "timing": song.timing}
                    artifact("song.wav", "audio.song", "audio/wav", "audio")
                    effective = {**task.model_dump(), "abc": abc, "truncated": truncated,
                                 "duration": len(song.audio) / song.sample_rate}
                else:
                    import pretty_midi
                    data, rate, descriptor = self.source(payload, task, stage)
                    start, end = round(task.start_seconds * rate), round(task.end_seconds * rate)
                    if end > len(data): raise ValueError("Reference range exceeds audio")
                    clip = data[start:end]
                    sf.write(str(stage / "reference.wav"), clip, rate, subtype="PCM_24")
                    progress("SheetSage2 · 選択範囲を採譜中")
                    mono = clip.mean(axis=1)
                    transcription_padding_seconds = 0.0
                    try:
                        result = self.engine.transcribe(mono, sampling_rate=rate, melody_only=True)
                    except Exception as exc:
                        if _SHEETSAGE_TAIL_GRID_ERROR not in str(exc):
                            raise
                        transcription_padding_seconds = _SHEETSAGE_RETRY_PADDING_SECONDS
                        pad_frames = max(1, round(rate * transcription_padding_seconds))
                        padded = np.pad(mono, (0, pad_frames), mode="constant")
                        progress("SheetSage2 · 末尾グリッド補正で再採譜")
                        result = self.engine.transcribe(padded, sampling_rate=rate, melody_only=True)
                    score = result["abc"]
                    tempo = re.search(r"Q:\s*(?:1/4\s*=\s*)?(\d+)", score)
                    bpm = max(30, min(300, int(tempo.group(1)))) if tempo else 120
                    midi = pretty_midi.PrettyMIDI(io.BytesIO(result["midi"]))
                    clip_duration = len(clip) / rate
                    melody = quantize_melody(midi.instruments, bpm, clip_duration)
                    if not melody.notes: raise ValueError("No melody was found; select another range")
                    report = {"melody": melody.model_dump(), "original_abc": score, "source": descriptor,
                              "reference": task.model_dump(), "edited_abc": melody_abc(melody),
                              "transcription_padding_seconds": transcription_padding_seconds}
                    warnings = ["採譜は推定です。ピアノロールでは4/4・一定BPM・16分音符に量子化し、和音を除いた歌唱／楽器メロディーを扱います。音符を確認・修正してください。"]
                    if transcription_padding_seconds:
                        warnings.append("参照末尾の極短ノートを安定して採譜するため、内部処理だけ末尾に1秒の無音を加えて再試行しました。参照範囲や生成条件には追加されません。")
                    artifact("reference.wav", "audio.reference", "audio/wav", "audio")
                    effective = {**task.model_dump(), "duration": clip_duration, "condition": "melody", "bpm": bpm,
                                 "transcription_padding_seconds": transcription_padding_seconds}
                (stage / "score.abc").write_text(score, encoding="utf-8")
                (stage / "composition.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
                artifact("score.abc", "score.abc", "text/vnd.abc", "score")
                artifact("composition.json", "composition.report", "application/json", "metadata")
                manifest = dict(schema_version=1, run_id=run_id, artifacts=artifacts)
                (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.send(MessageType.RESULT, rid, run_id=run_id, manifest=manifest, effective_payload=effective, warnings=warnings,
                effective_compute={**self.identity(), "device": self.device, "dtype": self.dtype, "memory_mode": "full",
                    "resolved_seed": getattr(task, "seed", 0), "generation_seconds": time.perf_counter()-started})
        except InterruptedError:
            self.send(MessageType.CANCELLED, rid, run_id=run_id, cancelled=True, cooperative=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self.send(MessageType.ERROR, rid, run_id=run_id, code="yue2_inference_failed", message=str(exc))
        finally:
            with self.lock: self.active = None

def main():
    return YueWorker().run()

if __name__ == "__main__":
    raise SystemExit(main())
