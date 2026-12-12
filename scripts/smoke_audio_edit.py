#!/usr/bin/env python3
"""Exercise the live audio-edit API and real worker, never a reference model.

CPU mode creates a synthetic tone when --input is omitted. AuK mode requires
an explicit recording, installed weights and CUDA. Both modes retain original
bytes, verify output hashes/PCM metadata and check server-owned derivation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path


class SmokeFailure(RuntimeError):
    pass


def request(base, method, path, payload=None, raw=None, content_type=None):
    headers = {"Accept": "application/json"}
    if payload is not None:
        raw = json.dumps(payload, ensure_ascii=False).encode()
        content_type = "application/json"
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(base + path, data=raw, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
            return json.loads(data) if "application/json" in response.headers.get("Content-Type", "") else data
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        details = exc.read().decode("utf-8", errors="replace") if isinstance(exc, urllib.error.HTTPError) else str(exc)
        raise SmokeFailure(f"{method} {path}: {details}") from exc


def synthetic_tone():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 8000, 16000, "NONE", "not compressed"))
        wav.writeframes(b"".join(struct.pack("<h", round(6000 * math.sin(2 * math.pi * 220 * i / 8000))) for i in range(16000)))
    return stream.getvalue()


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


def smoke(args, report):
    base = args.base_url.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    require(parsed.scheme in {"http", "https"} and bool(parsed.netloc) and not parsed.query and not parsed.fragment,
            "--base-url must be an HTTP(S) server URL")
    require(args.timeout > 0 and math.isfinite(args.timeout), "timeout must be finite and positive")
    require(args.seconds > 0 and math.isfinite(args.seconds), "seconds must be finite and positive")
    require(args.engine != "auk" or args.input is not None, "AuK mode requires --input with an explicit recording")
    if args.input:
        require(args.input.stat().st_size <= 256 * 1024**2, "Input exceeds 256 MiB")
        data = args.input.read_bytes()
    else:
        data = synthetic_tone()
    request(base, "GET", "/api/health")
    boundary = f"lms-smoke-{uuid.uuid4().hex}"
    # A constant multipart filename avoids interpolating user paths into headers.
    filename = "recording.audio" if args.input else "recording.wav"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + data + f"\r\n--{boundary}--\r\n".encode()
    asset = request(base, "POST", "/api/audio/assets", raw=body, content_type=f"multipart/form-data; boundary={boundary}")
    report["source"] = {"id": asset["id"], "sha256": asset["sha256"], "audio": asset["audio"]}
    original = request(base, "GET", f'/api/audio/assets/{asset["id"]}/original')
    require(original == data, "Stored original differs from the uploaded bytes")
    length = min(args.seconds, asset["audio"]["duration"])
    task = {"operation": args.operation if args.engine == "auk" else "gain", "source_artifact_id": asset["id"],
            "start_seconds": 0, "end_seconds": length, "output_mode": "clip" if args.engine == "auk" else "full",
            "parameters": {} if args.engine == "auk" else {"db": -6}, "seed": 1234}
    report["plan"] = request(base, "POST", "/api/audio/plan", task)
    installation = f"auk.{args.variant}" if args.engine == "auk" else "audio-tools.builtin"
    run = request(base, "POST", "/api/audio/edits", {"task": task, "installation_id": installation})
    report["run_id"] = run["id"]
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        run = request(base, "GET", f'/api/runs/{run["id"]}')
        if run["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            break
        time.sleep(.25)
    else:
        try:
            request(base, "POST", f'/api/runs/{run["id"]}/cancel', {})
        except SmokeFailure:
            pass
        raise SmokeFailure("Edit timed out; cancellation was requested")
    report["run_status"] = run["status"]
    report["error"] = run.get("error")
    require(run["status"] == "completed", f'Actual worker failed: {run.get("error")}')
    require(run["derivation"]["parent_artifact_id"] == asset["id"], "Source lineage was not preserved")
    takes = request(base, "GET", f'/api/runs/{run["id"]}/takes')
    primary = next(item for take in takes for item in take["artifacts"] if item["key"] == "audio.primary")
    output = request(base, "GET", f'/api/artifacts/{primary["id"]}/download')
    require(hashlib.sha256(output).hexdigest() == primary["sha256"], "Output hash mismatch")
    with wave.open(io.BytesIO(output), "rb") as wav:
        metadata = dict(sample_rate=wav.getframerate(), channels=wav.getnchannels(), frames=wav.getnframes(), bit_depth=wav.getsampwidth()*8)
    for key, value in metadata.items():
        require(primary["audio"][key] == value, f"WAV/header metadata mismatch: {key}")
    require(metadata["frames"] > 0 and metadata["bit_depth"] == 24, "Invalid PCM24 output")
    if args.engine == "auk":
        require(metadata["channels"] == 1, "AuK native clip must be mono")
    unchanged = request(base, "GET", asset["url"])
    require(hashlib.sha256(unchanged).hexdigest() == asset["sha256"], "Source asset was overwritten")
    profile = "auk.cuda-default" if args.engine == "auk" else "audio-tools.cpu"
    runtime = request(base, "GET", f"/api/runtime/profiles/{profile}/status")
    status = runtime.get("status") or {}
    require(runtime.get("available") is True and bool(status.get("pid") or status.get("last_pid")), "Real isolated worker PID is missing")
    report.update(output={"id": primary["id"], "sha256": primary["sha256"], **metadata},
                  runtime=runtime, provenance=run.get("provenance"), effective=run.get("effective_compute"),
                  warnings=run.get("warnings"), status="passed")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    output_path = args.report.with_suffix(".wav")
    output_path.write_bytes(output)
    report["output_file"] = str(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", choices=["cpu", "auk"], default="cpu")
    parser.add_argument("--variant", choices=["base", "flash"], default="base")
    parser.add_argument("--operation", choices=["denoise", "dereverb", "enhance", "vocals"], default="denoise")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--report", type=Path, default=Path(".tmp/audio-smoke/report.json"))
    args = parser.parse_args()
    report = {"schema_version": 1, "engine": args.engine, "status": "failed", "model_quality_verified": False}
    try:
        smoke(args, report)
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        print(report["failure"], file=sys.stderr)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f'{report["status"]}: {args.report}')
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
