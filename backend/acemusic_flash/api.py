"""Read-only bridge endpoints: runtime status, official UI address, live audio.

Generation always goes through the normal Runs API and its queue.  These
routes only read from the 74-managed official service (announced in the
isolated ``.runtime/acemusic/config``); they never start or stop it.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response

from . import paths as flash
from .contracts import SESSION_ID_PATTERN
from .models import MODEL_REVISION, verify_models
from .service import AceMusicClient, AceMusicServiceError, ServiceController

router = APIRouter(prefix="/api/acemusic", tags=["ACE Music v1 Flash"])
MAX_PCM_FRAMES = 1_536_000  # 32 s at 48 kHz, the official per-request limit
MAX_EVENT_PAGES = 40


def _client() -> AceMusicClient:
    handle = ServiceController().discover()
    if handle is None:
        raise HTTPException(status_code=409, detail={"code": "acemusic_not_running",
                                                     "message": "The ACE Music service is not running; load Flash first."})
    return AceMusicClient(handle.url)


def _session(session_id: str) -> str:
    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise HTTPException(status_code=400, detail={"code": "invalid_session", "message": "Invalid ACE Music song id."})
    return session_id


def _status() -> dict[str, Any]:
    runtime = flash.runtime_paths()
    receipt: dict[str, Any] | None = None
    try:
        receipt = json.loads(runtime.receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        receipt = None
    report = verify_models(flash.models_dir(), hash_small=False)
    service: dict[str, Any] = {"running": False}
    handle = ServiceController().discover()
    if handle is not None:
        client = AceMusicClient(handle.url)
        service = {"running": True, "url": handle.url, "pid": handle.pid}
        try:
            info = client.info()
            service.update({key: info.get(key) for key in (
                "readiness", "busy", "lm_backend", "flash_precision", "audio_backend", "audio_device")})
            service["version"] = client.identity().get("version")
        except AceMusicServiceError as exc:
            service["error"] = str(exc)
    return {
        "engine_id": flash.ENGINE_ID,
        "runtime": {
            "installed": runtime.executable.is_file() and receipt is not None,
            "version": flash.RUNTIME_VERSION,
            "program": str(runtime.executable),
            "python": (receipt or {}).get("python"),
        },
        "models": {key: report[key] for key in ("models", "revision", "loadable", "complete", "missing",
                                                 "wrong_size", "present_bytes", "expected_bytes",
                                                 "downloads_in_progress")},
        "model_revision": MODEL_REVISION,
        "service": service,
        "official_ui_url": service.get("url") if service.get("running") else None,
        "port": flash.configured_port(),
        "port_range": list(flash.DEFAULT_PORT_RANGE),
    }


@router.get("/status")
async def status() -> dict[str, Any]:
    return await asyncio.to_thread(_status)


@router.get("/sessions/{session_id}/events")
async def events(session_id: str, since: int = Query(default=0, ge=0)) -> dict[str, Any]:
    sid = _session(session_id)

    def read() -> dict[str, Any]:
        # The official endpoint returns at most 256 events per call and most
        # of them are language-model progress; page until caught up so the
        # audio events are never hidden behind them.
        keep = {"seq", "event", "start", "end", "sample_rate", "status", "elapsed"}
        cursor, status, events = since, None, []
        client = _client()
        for _ in range(MAX_EVENT_PAGES):
            try:
                page = client.events(sid, cursor)
            except AceMusicServiceError as exc:
                raise HTTPException(status_code=exc.status or 502, detail={"code": exc.code, "message": str(exc)}) from exc
            status = page.get("status")
            batch = page.get("events", [])
            for item in batch:
                cursor = max(cursor, int(item.get("seq") or cursor))
                if item.get("event") in {"audio", "status", "first_pcm"}:
                    # Only the fields a live player needs; scores/lyrics stay in the run.
                    events.append({k: v for k, v in item.items() if k in keep})
            if len(batch) < 256:
                break
        return {"status": status, "since": cursor, "events": events}

    return await asyncio.to_thread(read)


@router.get("/sessions/{session_id}/pcm")
async def pcm(session_id: str, start: int = Query(ge=0), end: int = Query(gt=0)) -> Response:
    sid = _session(session_id)
    if end <= start or end - start > MAX_PCM_FRAMES:
        raise HTTPException(status_code=400, detail={"code": "invalid_range", "message": "end must be within 32 s after start."})

    def read() -> bytes:
        try:
            return _client().pcm(sid, start, end)
        except AceMusicServiceError as exc:
            raise HTTPException(status_code=exc.status or 502, detail={"code": exc.code, "message": str(exc)}) from exc

    body = await asyncio.to_thread(read)
    return Response(content=body, media_type="application/octet-stream",
                    headers={"Cache-Control": "no-store", "X-Audio-Format": "f32le;rate=48000;channels=2"})


__all__ = ["router"]
