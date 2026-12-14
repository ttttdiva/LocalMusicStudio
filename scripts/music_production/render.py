"""Render a manifest sequentially via LocalMusicStudio's official ACE Music HTTP client.

No service launch or shutdown is performed here. Check GPU/queue ownership first.
A request is recorded before POST; an uncertain or partial run is never resent.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.acemusic_flash.contracts import FlashGenerateTask
from backend.acemusic_flash.service import AceMusicClient, ServiceController
from backend.opus_export import export_opus

TERMINAL = {"complete", "failed", "stopped"}
QUIET_EVENTS = {"delta", "abc", "lm_progress", "dit", "decoder", "audio"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def safe_output(root: Path, value: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        raise ValueError("output paths must be relative to the manifest")
    out = (root / raw).resolve()
    if out == root or not out.is_relative_to(root):
        raise ValueError("output must be below the manifest directory")
    return out


def load_jobs(path: Path):
    spec = read_json(path)
    root = path.resolve().parent
    defaults = spec.get("defaults", {})
    jobs = []
    names = set()
    for job in spec["jobs"]:
        name = job["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("job names must be unique nonempty strings")
        names.add(name)
        out = safe_output(root, job["out"])
        if any(out == other or out.is_relative_to(other) or other.is_relative_to(out) for _, other, _ in jobs):
            raise ValueError("job output directories must not overlap")
        body = {**defaults, **job["body"]}
        for field in ("lyrics", "score"):
            key = f"{field}_file"
            if key in job:
                if field in body:
                    raise ValueError(f"{name}: specify either {field} or {key}")
                body[field] = (root / job[key]).read_text(encoding="utf-8-sig")
        music = body.pop("music", True)
        if not isinstance(music, bool):
            raise ValueError("music must be boolean")
        task = FlashGenerateTask.model_validate(body)
        request = task.service_request()
        if not music:
            request["music"] = False
        jobs.append((name, out, request))
    if not jobs:
        raise ValueError("manifest contains no jobs")
    return jobs


def wav_metadata(path: Path) -> dict:
    # Official service may return PCM or IEEE float; use the existing
    # libsndfile dependency rather than the stdlib PCM-only reader.
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        frames, rate = f.frames, f.samplerate
        if frames <= 0 or rate <= 0:
            raise ValueError("empty audio")
        decoded = sum(len(block) for block in f.blocks(blocksize=65536, dtype="float32"))
        if decoded != frames:
            raise ValueError("truncated WAV")
        return {"duration": frames / rate, "sample_rate": rate, "channels": f.channels,
                "subtype": f.subtype}


def completed(out: Path, body: dict) -> dict | None:
    if not out.exists():
        return None
    if out.is_dir() and not any(out.iterdir()):
        return None
    if (out / "request.json").is_file() and (out / "run.json").is_file():
        prior = read_json(out / "run.json")
        if prior.get("status") == "complete" and read_json(out / "request.json") == body:
            if body.get("music", True):
                if all((out / f"song.{ext}").is_file() and (out / f"song.{ext}").stat().st_size > 0
                       for ext in ("wav", "flac")):
                    wav_metadata(out / "song.wav")
                    return prior
            elif (out / "plan.json").is_file():
                return prior
    raise ValueError(f"output contains a different or incomplete run; inspect it before retrying: {out}")


def ensure_listening_copy(out: Path, result: dict, body: dict) -> dict:
    if result["status"] != "complete" or not body.get("music", True):
        return result
    path = export_opus(out / "song.wav")
    updated = {**result, "opus": {"file": path.name, "size_bytes": path.stat().st_size}}
    if updated != result:
        write_json(out / "run.json", updated)
    return updated


def render(client, name: str, out: Path, body: dict, timeout: float) -> dict:
    prior = completed(out, body)
    if prior:
        return ensure_listening_copy(out, prior, body)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "request.json").open("x", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2)
    start = time.monotonic()
    created = client.create_session(body)
    sid = created["id"]
    write_json(out / "session_start.json", created)
    since, status = 0, created.get("status")
    plan, abc = None, None
    with (out / "events.jsonl").open("x", encoding="utf-8") as log:
        while True:
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"session {sid} polling timed out; inspect session before retrying")
            reply = client.events(sid, since)
            events = reply.get("events", [])
            for event in events:
                seq = int(event.get("seq", since))
                since = max(since, seq)
                kind = event.get("event")
                if kind == "metadata":
                    plan = event.get("metadata")
                elif kind == "abc_final":
                    abc = event.get("text")
                if kind not in QUIET_EVENTS:
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
            log.flush()
            status = reply.get("status", status)
            if status in TERMINAL and not events:
                break
            if not events:
                time.sleep(0.5)
    session = client.session(sid)
    write_json(out / "session.json", session)
    if plan is not None:
        write_json(out / "plan.json", plan)
    if abc:
        (out / "score.abc").write_text(abc, encoding="utf-8")
    result = {"name": name, "session_id": sid, "status": status,
              "seed": session.get("options", {}).get("seed"),
              "wall_seconds": round(time.monotonic() - start, 2)}
    if status == "complete":
        if body.get("music", True):
            for fmt in ("wav", "flac"):
                data = client.audio(sid, fmt)
                if not data or (fmt == "flac" and not data.startswith(b"fLaC")):
                    raise ValueError(f"empty {fmt} artifact")
                (out / f"song.{fmt}").write_bytes(data)
            result["audio"] = wav_metadata(out / "song.wav")
        elif plan is None:
            raise ValueError("plan-only session completed without a metadata event")
    # Persist the completed master first, so an Opus error never causes another GPU session.
    write_json(out / "run.json", result)
    return ensure_listening_copy(out, result, body)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="validate manifest and outputs; no HTTP calls")
    p.add_argument("--timeout", type=float, default=7200)
    args = p.parse_args()
    if not 0 < args.timeout <= 7200:
        p.error("timeout must be in (0, 7200]")
    jobs = load_jobs(args.jobs)
    pending = []
    finished = []
    for name, out, body in jobs:
        prior = completed(out, body)
        if prior is None:
            pending.append((name, out, body))
        else:
            finished.append((out, prior, body))
    if args.check:
        missing = sum(body.get("music", True) and not (out / "song.opus").is_file()
                      for out, _, body in finished)
        print(json.dumps({"jobs": len(jobs), "pending": len(pending),
                          "missing_opus": missing, "check_only": True}))
        return 0
    for out, prior, body in finished:
        ensure_listening_copy(out, prior, body)
    if not pending:
        print(json.dumps({"jobs": len(jobs), "pending": 0, "check_only": False}))
        return 0
    controller = ServiceController()
    handle = controller.discover()
    if handle is None:
        raise RuntimeError("ACE Music service is not running; use the managed service helper")
    client = AceMusicClient(handle.url)
    if not client.is_acemusic():
        raise RuntimeError("not ACE Music")
    if not controller.verify_configuration(client):
        raise RuntimeError("could not verify ACE Music service configuration")
    for name, out, body in pending:
        info = client.info()
        if info.get("readiness") != "ready" or info.get("busy"):
            raise RuntimeError("ACE Music service is not ready or is busy")
        result = render(client, name, out, body, args.timeout)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if result["status"] != "complete":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
