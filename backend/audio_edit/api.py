"""Source import, waveform, editor planning/submission and durable workspace API."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Literal
from fastapi import APIRouter, Request, UploadFile, File, Form, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from ..domain_models import RunSubmitRequest
from ..errors import InvalidRequestError, BackendError
from ..config import repo_root
from .contracts import EditTask, OPERATIONS, OPERATION_MAP, build_plan
from .workspace import MAX_UPLOAD_BYTES
from .model_files import missing_model_files

router = APIRouter(prefix="/api/audio", tags=["Audio editor"])


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(max_length=100)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class NotesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=180)
    note: str | None = Field(default=None, max_length=4000)
    favorite: bool | None = None
    archived: bool | None = None
    regions: list[Region] | None = Field(default=None, max_length=100)


class EditSubmit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: EditTask
    project_id: str | None = None
    installation_id: str | None = None
    runtime_profile_id: str | None = None


class EditorState(BaseModel):
    """Drafts may be incomplete, but their wire shape must stay safe for React."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sourceId: str | None = Field(default=None, max_length=128)
    operationId: str | None = None
    parameters: dict[str, str | float] | None = None
    start: float | None = None
    end: float | None = None
    outputMode: Literal["clip", "full"] | None = None
    quality: str | None = Field(default=None, max_length=128)
    target: float | None = None
    seed: str | None = Field(default=None, max_length=100)
    numTakes: int | None = None
    chunk: float | None = None
    overlap: float | None = None
    autoVocals: bool | None = None
    isolatedVocals: bool | None = None
    resultId: str | None = Field(default=None, max_length=128)
    zoom: int | None = Field(default=None, ge=1, le=8)
    loop: bool | None = None

    @field_validator("operationId")
    @classmethod
    def known_operation(cls, value):
        if value is not None and value not in OPERATION_MAP:
            raise ValueError("unknown editor operation")
        return value

    @field_validator("parameters")
    @classmethod
    def bounded_parameters(cls, value):
        if value is not None and (len(value) > 20 or any(len(k) > 100 or (isinstance(v, str) and len(v) > 4000) for k, v in value.items())):
            raise ValueError("editor parameters are too large")
        return value


def workspace(request):
    return request.app.state.audio_workspace


@router.get("/operations")
async def operations():
    return {"operations": OPERATIONS, "sequence_budget_seconds": 29, "max_upload_bytes": MAX_UPLOAD_BYTES,
            "note": "AuK uses locally installed weights only; no cloud Prompt Enhancer or ASR."}


@router.get("/setup")
async def setup_status(request: Request):
    """Filesystem preflight only: no subprocess, model load or network access."""
    def inspect():
        store = workspace(request).store
        environment = Path(os.getenv("AUK_WORKER_ENV", str(repo_root() / ".venv-auk"))).expanduser()
        python_present = any((environment / suffix).is_file() for suffix in ("Scripts/python.exe", "bin/python"))
        models = []
        for id, model_id in (("auk.base", "tencent/AuK"), ("auk.flash", "tencent/AuK-Flash"),
                             ("auk.encoder", "Qwen/Qwen2.5-Omni-3B")):
            try:
                entry = store.get_model_installation(id)
                location = Path(entry["location"]).expanduser() if entry.get("location") else None
                missing = missing_model_files(location, model_id)
                models.append({"id": id, "enabled": entry.get("enabled", True), "files_present": not missing, "missing": missing})
            except BackendError:
                models.append({"id": id, "enabled": False, "files_present": False, "missing": missing_model_files(None, model_id)})
        return {"worker_python_present": python_present, "models": models,
                "note": "ファイル配置の確認のみです。CUDA・依存関係・推論品質の確認は含みません。",
                "setup_command": "python scripts/setup_auk.py --check",
                "download_command": "python scripts/download_auk.py --variant both"}
    return await asyncio.to_thread(inspect)


@router.get("/assets")
async def assets(request: Request, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), project_id: str | None = None, history_id: str | None = None):
    return await asyncio.to_thread(workspace(request).list_assets, limit=limit, offset=offset, project_id=project_id, history_id=history_id)


@router.post("/diagnostics")
async def diagnostics(request: Request):
    from .diagnostics import worker_diagnostics
    environment = Path(os.getenv("AUK_WORKER_ENV", str(repo_root() / ".venv-auk"))).expanduser()
    async with workspace(request).diagnostic_limiter:
        return await asyncio.to_thread(worker_diagnostics, environment)


@router.post("/assets", status_code=201)
async def import_asset(request: Request, file: UploadFile = File(...), project_id: str | None = Form(None)):
    async with workspace(request).import_limiter:
        try:
            chunks, size = [], 0
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES: raise InvalidRequestError("Upload exceeds 256 MiB")
                chunks.append(chunk)
            return await asyncio.to_thread(workspace(request).import_audio, b"".join(chunks), file.filename or "audio", project_id)
        finally:
            await file.close()


@router.get("/assets/{artifact_id}")
async def asset(artifact_id: str, request: Request):
    ws = workspace(request)
    await asyncio.to_thread(ws.protect, artifact_id)
    return await asyncio.to_thread(ws.asset, artifact_id)


@router.patch("/assets/{artifact_id}")
async def update_asset(artifact_id: str, payload: NotesPatch, request: Request):
    return await asyncio.to_thread(workspace(request).update, artifact_id, payload.model_dump(exclude_none=True))


@router.get("/assets/{artifact_id}/waveform")
async def waveform(artifact_id: str, request: Request, bins: int = Query(1200, ge=32, le=4096)):
    return await asyncio.to_thread(workspace(request).waveform, artifact_id, bins)


@router.get("/assets/{artifact_id}/original")
async def original(artifact_id: str, request: Request):
    ws = workspace(request)
    asset = await asyncio.to_thread(ws.asset, artifact_id)
    takes = await asyncio.to_thread(ws.store.list_takes, asset["run_id"])
    raw = next((a for t in takes for a in t["artifacts"] if a["key"] == "file.original"), None)
    if raw is None: raise InvalidRequestError("This artifact has no original upload")
    path, _ = await asyncio.to_thread(ws.store.resolve_artifact_file, raw["id"])
    run = await asyncio.to_thread(ws.store.get_run, asset["run_id"])
    return FileResponse(path, media_type="application/octet-stream", filename=run["requested_payload"].get("original_filename", asset["name"]))


@router.post("/plan")
async def plan(task: EditTask, request: Request):
    source = await asyncio.to_thread(workspace(request).protect, task.source_artifact_id) if task.source_artifact_id else None
    try:
        return build_plan(task, source["audio"]["duration"] if source and source.get("audio") else None)
    except ValueError as exc: raise InvalidRequestError(str(exc)) from exc


@router.post("/edits", status_code=202)
async def submit(payload: EditSubmit, request: Request):
    task = payload.task
    engine = OPERATION_MAP[task.operation]["engine_id"]
    if task.source_artifact_id:
        await asyncio.to_thread(workspace(request).protect, task.source_artifact_id)
    # UI selections are explicit: Preview must not silently select a different
    # model from the one the user reviewed in the submit panel.
    installation = payload.installation_id or ("auk.base" if engine == "auk" else "audio-tools.builtin")
    if engine == "auk" and installation == "auk.encoder": raise InvalidRequestError("The encoder is not an editing model")
    return await request.app.state.run_service.submit(RunSubmitRequest(engine_id=engine, task_type=f"{engine}.edit",
        installation_id=installation, runtime_profile_id=payload.runtime_profile_id or ("auk.cuda-default" if engine == "auk" else "audio-tools.cpu"),
        project_id=payload.project_id, task=task.model_dump()))


@router.get("/workspace")
async def get_workspace(request: Request):
    return await asyncio.to_thread(workspace(request).get_state)


@router.put("/workspace")
async def save_workspace(payload: EditorState, request: Request):
    return await asyncio.to_thread(workspace(request).save_state, payload.model_dump(exclude_unset=True, exclude_none=True))
