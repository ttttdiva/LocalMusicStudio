"""Server-side drafts, exact score preview, and submission via the existing queue."""
import asyncio
import json
from contextlib import closing
from fastapi import APIRouter, Request
from ..domain_models import RunSubmitRequest
from .contracts import CompositionDraft, Melody, YueTask, TranscribeTask, melody_abc

router = APIRouter(prefix="/api/composition", tags=["Composition"])

def draft_key(request, project_id):
    if project_id: request.app.state.audio_workspace.store.get_project(project_id)
    return "composition:" + (project_id or "default")

@router.get("/draft")
async def get_draft(request: Request, project_id: str | None = None):
    def read():
        key = draft_key(request, project_id)
        with closing(request.app.state.audio_workspace.connect()) as db:
            row = db.execute("SELECT payload FROM editor_state WHERE id=?", (key,)).fetchone()
        return json.loads(row["payload"]) if row else None
    return await asyncio.to_thread(read)

@router.put("/draft")
async def save_draft(payload: CompositionDraft, request: Request, project_id: str | None = None):
    def save():
        key = draft_key(request, project_id)
        value = payload.model_dump(exclude={"editor"} if payload.editor is None else None)
        with closing(request.app.state.audio_workspace.connect()) as db:
            db.execute("INSERT INTO editor_state VALUES(?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                       (key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
        return value
    return await asyncio.to_thread(save)

@router.post("/score")
async def score(payload: Melody):
    return {"abc": melody_abc(payload), "melody": payload.model_dump()}

@router.post("/transcribe", status_code=202)
async def transcribe(payload: TranscribeTask, request: Request, project_id: str | None = None):
    return await request.app.state.run_service.submit(RunSubmitRequest(engine_id="sheetsage2", task_type="sheetsage2.transcribe",
        project_id=project_id, task=payload.model_dump()))

@router.post("/generate", status_code=202)
async def generate(payload: YueTask, request: Request, project_id: str | None = None):
    return await request.app.state.run_service.submit(RunSubmitRequest(engine_id="yue2", task_type="yue2.generate",
        project_id=project_id, task=payload.model_dump()), capture_composition=True)
