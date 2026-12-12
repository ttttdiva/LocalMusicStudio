"""CPU audio transforms and AuK segment assembly. Arrays are [frames, channels]."""
from __future__ import annotations

import math
from typing import Callable, Any

import numpy as np
from .contracts import EditTask, build_plan


class EditCancelled(Exception):
    pass


def check_cancel(cancel: Callable[[], bool]) -> None:
    if cancel():
        raise EditCancelled("Audio edit cancelled before publishing results")


def resample(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return data.copy()
    from scipy.signal import resample_poly
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(data, target_rate // divisor, source_rate // divisor, axis=0).astype(np.float32)


def match_frames(data: np.ndarray, count: int, sample_rate: int) -> np.ndarray:
    # VAE quantizes durations to latent frames. Never stretch a wrong-duration
    # generation to hide a model/runtime error.
    if abs(len(data) - count) > max(2, math.ceil(sample_rate * .15)):
        raise ValueError("model output duration differs from planned duration by more than 150 ms")
    if len(data) < count:
        data = np.pad(data, ((0, count - len(data)), (0, 0)))
    return data[:count]


def cpu_edit(data: np.ndarray, sample_rate: int, task: EditTask) -> np.ndarray:
    out = data.copy()
    p = task.parameters
    if task.operation == "gain": out *= 10 ** (float(p["db"]) / 20)
    elif task.operation == "normalize":
        peak = float(np.max(np.abs(out)))
        if peak > 0: out *= (10 ** (float(p["peak_db"]) / 20)) / peak
    elif task.operation == "fade":
        for name, reverse in (("fade_in", False), ("fade_out", True)):
            count = min(len(out), round(float(p[name]) * sample_rate))
            if count:
                curve = np.linspace(0, 1, count, dtype=np.float32)[:, None]
                if reverse: out[-count:] *= curve[::-1]
                else: out[:count] *= curve
    elif task.operation == "reverse": out = out[::-1].copy()
    elif task.operation == "silence": out[:] = 0
    elif task.operation == "remove": out = out[:0]
    elif task.operation != "trim": raise ValueError("unsupported CPU operation")
    return out


def run_edit(source: np.ndarray | None, sample_rate: int, task: EditTask, *,
             infer: Callable[..., tuple[np.ndarray, int]] | None = None,
             cancel: Callable[[], bool] = lambda: False,
             progress: Callable[[dict], None] = lambda _: None) -> tuple[list[dict[str, Any]], dict]:
    if source is not None:
        if source.ndim != 2 or not len(source) or not np.isfinite(source).all():
            raise ValueError("source must be a finite nonempty frames/channels array")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 192000:
        raise ValueError("sample rate must be an integer between 8000 and 192000")
    plan = build_plan(task, len(source) / sample_rate if source is not None else None)
    start = round(plan["start_seconds"] * sample_rate)
    end = round(plan["end_seconds"] * sample_rate)
    if source is not None and end <= start:
        raise ValueError("selection must contain at least one audio sample")
    plan["source_selection_frames"] = {"start": start, "end": end, "sample_rate": sample_rate}
    selected = source[start:end].copy() if source is not None else None
    check_cancel(cancel)
    if plan["engine_id"] == "audio-tools":
        edited = cpu_edit(selected, sample_rate, task)
        output_rate = sample_rate
    else:
        if infer is None: raise RuntimeError("AuK engine is not loaded")
        if selected is not None: selected = np.mean(selected, axis=1, keepdims=True)
        if task.auto_extract_vocals:
            progress(dict(phase="extracting_vocals", step=0, steps=plan["calls_per_take"]))
            selected, new_rate = infer(selected, sample_rate, "Keep only the singing voice and remove everything else.", plan["selected_seconds"], task.seed)
            if not isinstance(new_rate, int) or not 8000 <= new_rate <= 192000 or selected.ndim != 2 or selected.shape[1] != 1 or not len(selected) or not np.isfinite(selected).all():
                raise ValueError("vocal extraction returned invalid mono audio")
            selected = match_frames(resample(selected, new_rate, sample_rate), end - start, sample_rate)
            check_cancel(cancel)
        edited = None
        weights = None
        output_rate = 0
        for index, chunk in enumerate(plan["chunks"]):
            check_cancel(cancel)
            progress(dict(phase="editing", step=index + int(task.auto_extract_vocals), steps=plan["calls_per_take"], chunk=index + 1, chunks=len(plan["chunks"])))
            audio = selected[round(chunk["start"] * sample_rate):round(chunk["end"] * sample_rate)] if selected is not None else None
            seed = None if task.seed is None else (task.seed + index) % (2**53)
            result, rate = infer(audio, sample_rate, plan["instruction"], chunk["target_seconds"], seed)
            if isinstance(rate, bool) or not isinstance(rate, int) or not 8000 <= rate <= 192000 or not len(result) or result.ndim != 2 or result.shape[1] != 1 or not np.isfinite(result).all():
                raise ValueError("AuK returned invalid mono audio or sample rate")
            if edited is None:
                output_rate = rate
                total = max(1, round(plan["target_seconds"] * rate))
                edited = np.zeros((total, 1), dtype=np.float32)
                weights = np.zeros((total, 1), dtype=np.float32)
            elif output_rate != rate: raise ValueError("sample rate changed between AuK chunks")
            pos = round(chunk["output_start"] * rate)
            stop = min(len(edited), round((chunk["output_start"] + chunk["target_seconds"]) * rate))
            result = match_frames(result, stop - pos, rate)
            window = np.ones((len(result), 1), dtype=np.float32)
            if index:
                previous = plan["chunks"][index - 1]
                overlap = max(0, round((previous["output_start"] + previous["target_seconds"]) * rate) - pos)
                overlap = min(overlap, len(window))
                if overlap: window[:overlap] = np.linspace(0, 1, overlap + 2, dtype=np.float32)[1:-1, None]
            if index + 1 < len(plan["chunks"]):
                next_start = round(plan["chunks"][index + 1]["output_start"] * rate)
                overlap = min(len(window), max(0, stop - next_start))
                if overlap: window[-overlap:] = np.linspace(1, 0, overlap + 2, dtype=np.float32)[1:-1, None]
            edited[pos:stop] += result * window
            weights[pos:stop] += window
        if edited is None or np.any(weights <= 0): raise ValueError("segment plan left uncovered samples")
        edited /= weights
    check_cancel(cancel)
    artifacts = []
    if plan["output_mode"] == "full":
        replacement = resample(edited, output_rate, sample_rate) if len(edited) else np.zeros((0, source.shape[1]), dtype=np.float32)
        if len(replacement):
            wanted = end - start if abs(plan["target_seconds"] - plan["selected_seconds"]) < 1e-9 else round(plan["target_seconds"] * sample_rate)
            replacement = match_frames(replacement, wanted, sample_rate)
        if replacement.shape[1] == 1 and source.shape[1] > 1:
            replacement = np.repeat(replacement, source.shape[1], axis=1)
        # Apply a short in-region boundary blend only for equal-length AuK
        # replacement. Outside the chosen range remains sample-identical.
        if plan["engine_id"] == "auk" and len(replacement) == end - start:
            blend = min(round(.01 * sample_rate), len(replacement) // 2)
            if blend:
                curve = np.linspace(0, 1, blend, dtype=np.float32)[:, None]
                replacement[:blend] = source[start:start + blend] * (1 - curve) + replacement[:blend] * curve
                replacement[-blend:] = replacement[-blend:] * (1 - curve) + source[end - blend:end] * curve
        full = np.concatenate([source[:start], replacement, source[end:]])
        artifacts.append(dict(id="audio.primary", audio=full, sample_rate=sample_rate))
        if len(edited): artifacts.append(dict(id="audio.edited-clip", audio=edited, sample_rate=output_rate))
    else:
        artifacts.append(dict(id="audio.primary", audio=edited, sample_rate=output_rate))
    for item in artifacts:
        if not len(item["audio"]): raise ValueError("edit produced empty audio")
        peak = float(np.max(np.abs(item["audio"])))
        if not math.isfinite(peak): raise ValueError("edit produced non-finite audio")
        if peak > 1:
            # Do not silently normalize a requested gain. PCM export clips;
            # inform the user in durable metadata and the completion screen.
            plan["warnings"].append(f"{item['id']}: ピークが0 dBFSを超過（{20 * math.log10(peak):.2f} dBFS）。PCM出力でクリップします。")
    return artifacts, plan
