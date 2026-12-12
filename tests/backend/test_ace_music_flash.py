"""ACE Music v1 Flash integration: contracts, catalog, service bridge, worker.

The official service is replaced by a small loopback HTTP fake that follows
the documented API (``docs/API.md`` of release v0.1.0); no model or GPU is used.
"""
from __future__ import annotations

import io
import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.acemusic_flash import paths as flash
from backend.acemusic_flash.contracts import FlashGenerateTask, FlashRetakeTask
from backend.acemusic_flash.models import MODEL_MANIFEST, verify_models
from backend.acemusic_flash.service import AceMusicClient, AceMusicServiceError, ServiceController, ensure_loopback
from backend.engine_registry import EngineRegistry, get_engine_registry, reset_engine_registry
from backend.engines.ace_music_flash import RETAKE_TASK_ID, build_flash_registration
from backend.runtime_protocol import MessageType, make_message


# ---------------------------------------------------------------- fake service
class FakeAceMusic:
    def __init__(self, models: Path, songs: Path, *, fail: bool = False, slow: bool = False, warming: int = 0) -> None:
        self.models, self.songs, self.fail, self.slow = models, songs, fail, slow
        self.warming = warming
        self.sessions: dict[str, dict] = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        self.shutdown_requested = False
        self.stopped: list[str] = []
        buffer = io.BytesIO()
        rng = np.random.default_rng(0)
        sf.write(buffer, (rng.standard_normal((48000, 2)) * 0.05).astype("float32"), 48000, format="WAV", subtype="FLOAT")
        self.wav = buffer.getvalue()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep pytest output clean
                pass

            def _send(self, status, body, content_type="application/json"):
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                url = urlparse(self.path)
                owner.requests.append(("GET", url.path, None))
                if url.path == "/api/identity":
                    return self._send(200, {"service": "acemusic", "version": "0.1.0"})
                if url.path == "/api/startup":
                    return self._send(200, {"readiness": "warming", "seconds": 12.0,
                                            "models": [{"name": "Language model", "status": "loading"}]})
                if url.path == "/api/info":
                    if owner.warming > 0:
                        owner.warming -= 1
                        return self._send(200, {"readiness": "warming"})
                    return self._send(200, {"readiness": "ready", "busy": False, "lm_backend": "vllm",
                                            "flash_precision": "BF16", "audio_backend": "pytorch", "audio_device": "cuda"})
                if url.path == "/api/service/config":
                    return self._send(200, {"models": str(owner.models), "out": str(owner.songs)})
                if url.path == "/api/launch":
                    return self._send(200, {"applied": {"precision": "bf16", "staged": False}})
                match = re.fullmatch(r"/api/sessions/([0-9a-f]{32})(/[a-z]+)?", url.path)
                if not match or match.group(1) not in owner.sessions:
                    return self._send(404, {"error": "unknown session or range"})
                sid, tail = match.group(1), match.group(2) or ""
                session = owner.sessions[sid]
                if tail == "":
                    return self._send(200, {"id": sid, "status": session["status"], "options": session["options"]})
                if tail == "/events":
                    since = int(parse_qs(url.query).get("since", ["0"])[0])
                    if session["status"] == "running" and not owner.slow:
                        session["status"] = "failed" if owner.fail else "complete"
                    # Like the official service: at most 256 events per call.
                    events = [event for event in session["events"] if event["seq"] > since][:256]
                    if session["status"] == "stopped":
                        events.append({"seq": 99, "event": "status", "status": "stopped"})
                    return self._send(200, {"events": events, "status": session["status"]})
                if tail == "/wav":
                    return self._send(200, owner.wav, "audio/wav")
                if tail == "/pcm":
                    query = parse_qs(url.query)
                    frames = int(query["end"][0]) - int(query["start"][0])
                    return self._send(200, np.zeros(frames * 2, dtype="<f4").tobytes(), "application/octet-stream")
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                url = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.requests.append(("POST", url.path, body))
                if url.path == "/api/shutdown":
                    owner.shutdown_requested = True
                    return self._send(202, {"shutting_down": True})
                if url.path == "/api/sessions":
                    if not body.get("caption"):
                        return self._send(400, {"error": "caption is required"})
                    return self._send(200, owner.new_session(body))
                match = re.fullmatch(r"/api/sessions/([0-9a-f]{32})/(stop|retake)", url.path)
                if not match or match.group(1) not in owner.sessions:
                    return self._send(400, {"error": "unknown session"})
                if match.group(2) == "stop":
                    owner.stopped.append(match.group(1))
                    owner.sessions[match.group(1)]["status"] = "stopped"
                    return self._send(200, {"id": match.group(1), "status": "stopped"})
                created = owner.new_session({"caption": "retake", "seed": body.get("seed", 5)})
                owner.sessions[created["id"]]["events"].append({"seq": 8, "event": "fork", "source": match.group(1), "seed": 5})
                return self._send(200, created)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def new_session(self, body: dict) -> dict:
        sid = uuid.uuid4().hex
        options = {**body, "seed": body.get("seed", 4242), "abc": body.get("abc", True), "steps": 15, "sampler": "ab3"}
        events = [
            {"seq": 1, "event": "status", "status": "running", "seed": options["seed"], "elapsed": 0.0},
            {"seq": 2, "event": "metadata", "metadata": {"bpm": 120, "keyscale": "A major", "timesignature": "4",
                                                          "duration": body.get("duration") or 1.0, "language": "en"}},
            {"seq": 3, "event": "lm_progress", "stage": "music", "tokens": 25, "seconds": 0.5},
            {"seq": 4, "event": "abc_final", "text": "X:1\nM:4/4\nK:A\nABcd|"},
            {"seq": 5, "event": "first_pcm", "elapsed": 0.4},
            {"seq": 6, "event": "audio", "start": 0, "end": 48000, "sample_rate": 48000},
        ]
        if self.fail:
            events.append({"seq": 7, "event": "error", "message": "model process failed"})
        self.sessions[sid] = {"status": "running", "options": options, "events": events}
        return {"id": sid, "status": "running", "options": options, "batch": [sid]}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def isolated_runtime(tmp_path, monkeypatch):
    models = tmp_path / "models"
    songs = tmp_path / "songs"
    models.mkdir()
    songs.mkdir()
    monkeypatch.setenv("ACEMUSIC_FLASH_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("ACEMUSIC_FLASH_MODELS_DIR", str(models))
    monkeypatch.setenv("ACEMUSIC_FLASH_SONGS_DIR", str(songs))
    return models, songs


# ------------------------------------------------------------------ contracts
def test_generate_task_maps_to_official_request_and_omits_defaults():
    task = FlashGenerateTask.model_validate({
        "caption": "Synth pop", "lyrics": "[Verse]\nNeon", "duration_seconds": 30, "seed": 42,
        "timesignature": "3/4", "bpm": 118, "keyscale": "B♭ major",
        "sampling": {"temperature": 0.9, "top_k": 80},
    })
    body = task.service_request()
    assert body == {
        "caption": "Synth pop", "lyrics": "[Verse]\nNeon", "abc": True, "streaming": True, "batch": 1,
        "concurrency": 1, "duration": 30.0, "seed": 42, "bpm": 118.0, "keyscale": "B♭ major",
        "timesignature": "3", "sampling": {"music": {"temperature": 0.9, "top_k": 80}},
    }
    instrumental = FlashGenerateTask(caption="Piano", lyrics="ignored", instrumental=True, abc=False)
    assert instrumental.service_request()["lyrics"] == ""
    assert "duration" not in instrumental.service_request()  # model decides


@pytest.mark.parametrize("payload", [
    {"caption": "   "},
    {"caption": "x", "seed": 2**32},
    {"caption": "x", "duration": 601},
    {"caption": "x", "bpm": 400},
    {"caption": "x", "timesignature": "13"},
    {"caption": "x", "score": "no key header"},
    {"caption": "x" * 4000, "lyrics": "y" * 200},
    {"caption": "x", "unknown": 1},
    {"caption": "x", "steps": 0},
    {"caption": "x", "sampling": {"temperature": 3}},
])
def test_generate_task_rejects_values_the_service_rejects(payload):
    with pytest.raises(ValidationError):
        FlashGenerateTask.model_validate(payload)


def test_score_forces_abc_and_retake_validates_ids():
    task = FlashGenerateTask(caption="Jazz trio", score="X:1\nM:4/4\nK:C\nCDEF|", abc=False)
    assert task.service_request()["abc"] is True
    with pytest.raises(ValidationError):
        FlashRetakeTask(source_artifact_id="../x", keep_seconds=3)
    with pytest.raises(ValidationError):
        FlashRetakeTask(source_artifact_id="a1", keep_seconds=3, source_session_id="not-hex")
    assert FlashRetakeTask(source_artifact_id="a1", keep_seconds=3).source_session_id is None


# -------------------------------------------------------------------- catalog
def test_registry_keeps_compat_default_and_prefers_flash_only_when_ready():
    registration = build_flash_registration()
    assert {task.id for task in registration.definition.tasks} == {flash.TASK_ID, RETAKE_TASK_ID}
    assert registration.runtime_profile.execution_mode == "subprocess"
    assert registration.runtime_profile.exclusive_device is True
    reset_engine_registry()
    try:
        registry = get_engine_registry()
        assert registry.default_engine_id == "minimax-music3"
        assert registry.studio_default_engine_id == flash.ENGINE_ID
        registry = registry.clone()
        registry.studio_default_check = lambda: True
        assert registry.discovery().studio_default_engine_id == flash.ENGINE_ID
        assert registry.discovery().default_engine_id == "minimax-music3"
        registry.studio_default_check = lambda: False
        assert registry.discovery().studio_default_engine_id == "minimax-music3"
        registry.studio_default_check = lambda: (_ for _ in ()).throw(RuntimeError("probe"))
        assert registry.resolve_studio_default() == "minimax-music3"
    finally:
        reset_engine_registry()


def test_registry_without_studio_default_falls_back():
    registry = EngineRegistry(default_engine_id=flash.ENGINE_ID)
    registry.register(build_flash_registration())
    assert registry.resolve_studio_default() == flash.ENGINE_ID
    assert registry.discovery().studio_default_engine_id == flash.ENGINE_ID


def test_worker_factory_fixes_module_and_rejects_custom_interpreters(tmp_path):
    from backend.acemusic_flash.runtime import acemusic_worker_factory
    from backend.worker_supervisor import WorkerUnavailableError

    profile = build_flash_registration().runtime_profile
    supervisor = acemusic_worker_factory(profile, staging_root=tmp_path / "staging")
    assert supervisor.worker_module == "backend.workers.acemusic_worker"
    assert supervisor.shutdown_timeout >= 60
    with pytest.raises(WorkerUnavailableError):
        acemusic_worker_factory(profile.model_copy(update={"python_executable": "C:/evil/python.exe"}))
    with pytest.raises(WorkerUnavailableError):
        acemusic_worker_factory(profile.model_copy(update={"exclusive_device": False}))


# --------------------------------------------------------------------- models
def test_verify_models_reports_missing_wrong_size_and_hash(tmp_path, monkeypatch):
    content = b'{"model": "x"}'
    import hashlib

    blob = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
    weight = b"weights"
    manifest = {
        "config.json": (len(content), f"git:{blob}"),
        "lm/model.safetensors": (len(weight), "sha256:" + hashlib.sha256(weight).hexdigest()),
        "drafter/model.safetensors": (3, "sha256:00"),
    }
    monkeypatch.setattr("backend.acemusic_flash.models.MODEL_MANIFEST", manifest)
    (tmp_path / "lm").mkdir()
    (tmp_path / "config.json").write_bytes(content)
    (tmp_path / "lm" / "model.safetensors").write_bytes(weight)
    report = verify_models(tmp_path, hash_files=True)
    assert report["loadable"] is True and report["complete"] is False
    assert report["missing"] == ["drafter/model.safetensors"]
    (tmp_path / "lm" / "model.safetensors").write_bytes(b"WEIGHTS")
    assert verify_models(tmp_path, hash_files=True)["wrong_hash"] == ["lm/model.safetensors"]
    (tmp_path / "config.json").write_bytes(b"{}")
    assert verify_models(tmp_path)["wrong_size"][0]["path"] == "config.json"


def test_manifest_covers_required_bf16_files():
    for required in flash.MODEL_REQUIRED_FILES:
        assert required in MODEL_MANIFEST
    assert not any(path.startswith(("lm-int", "lm-fp8", "lm-mxfp8")) for path in MODEL_MANIFEST)


# ---------------------------------------------------------- service bridge
def test_client_is_loopback_only_and_maps_errors(isolated_runtime):
    with pytest.raises(AceMusicServiceError):
        ensure_loopback("http://192.168.1.2:23765")
    with pytest.raises(AceMusicServiceError):
        ensure_loopback("https://127.0.0.1:23765")
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs) as fake:
        client = AceMusicClient(f"http://localhost:{fake.port}")
        assert client.base_url == f"http://127.0.0.1:{fake.port}"
        with pytest.raises(AceMusicServiceError) as error:
            client.create_session({"caption": ""})
        assert error.value.code == "acemusic_bad_request" and error.value.status == 400
        with pytest.raises(AceMusicServiceError):
            client.events("not-a-session", 0)


def test_controller_adopts_matching_service_and_refuses_mismatch(isolated_runtime, monkeypatch, tmp_path):
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        controller = ServiceController()
        handle = controller.ensure_started(timeout=5)
        assert handle.owned is False and handle.url.endswith(str(fake.port))
        result = controller.stop(timeout=1)
        assert fake.shutdown_requested and result["shutdown_requested"]
        other = ServiceController(models=tmp_path / "other-models")
        with pytest.raises(AceMusicServiceError) as error:
            other.ensure_started(timeout=5)
        assert error.value.code == "acemusic_service_mismatch"
        # A refused adoption must never shut down someone else's service.
        fake.shutdown_requested = False
        other.stop(timeout=1)
        assert fake.shutdown_requested is False


def test_prefetch_reads_each_weight_file_once(tmp_path):
    from backend.acemusic_flash.service import prefetch_weights

    (tmp_path / "lm").mkdir()
    (tmp_path / "lm" / "model.safetensors").write_bytes(b"x" * 1000)
    seen = []
    result = prefetch_weights(tmp_path, progress=lambda m, d: seen.append(d), block=100)
    assert result["bytes"] == 1000  # missing dit/decoder files are skipped


def test_controller_reports_missing_runtime(isolated_runtime):
    with pytest.raises(AceMusicServiceError) as error:
        ServiceController(port=1).ensure_started(timeout=1)
    assert error.value.code == "acemusic_runtime_missing"


# --------------------------------------------------------------------- worker
class Capture:
    def __init__(self):
        self.messages: list[tuple[MessageType, str | None, dict]] = []

    def __call__(self, kind, request_id=None, **payload):
        make_message(kind, request_id=request_id, payload=payload)  # closed-world protocol check
        self.messages.append((MessageType(kind), request_id, payload))

    def of(self, kind):
        return [item for item in self.messages if item[0] == kind]


@pytest.fixture
def worker(isolated_runtime, monkeypatch, tmp_path):
    from backend.workers import acemusic_worker as module

    staging = tmp_path / "staging"
    (staging / "run-1").mkdir(parents=True)
    monkeypatch.setenv("LMS_WORKER_ENGINE_ID", flash.ENGINE_ID)
    monkeypatch.setenv("LMS_WORKER_PROFILE_ID", flash.PROFILE_ID)
    monkeypatch.setenv("LMS_WORKER_ADAPTER_ID", flash.ADAPTER_ID)
    monkeypatch.setenv("LMS_WORKER_STAGING_ROOT", str(staging))
    monkeypatch.setattr(module, "verify_models", lambda *a, **k: {"loadable": True, "complete": True, "missing": [],
                                                                     "wrong_size": [], "wrong_hash": []})
    monkeypatch.setattr(module.GpuSampler, "read", staticmethod(lambda: 4096))
    instance = module.FlashWorker()
    capture = Capture()
    instance.send = capture
    return instance, capture, staging / "run-1"


def _load(instance, models):
    registration = build_flash_registration()
    installation = registration.installation.model_copy(update={"location": str(models)}).model_dump(mode="json")
    instance.handle(make_message(MessageType.LOAD, request_id="load-1", payload={
        "engine_id": flash.ENGINE_ID, "installation": installation,
        "runtime_profile": registration.runtime_profile.model_dump(mode="json")}))


def test_worker_generates_wav_score_and_metadata(worker, isolated_runtime, monkeypatch):
    instance, capture, stage = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        _load(instance, models)
        loaded = capture.of(MessageType.LOADED)[0][2]
        assert loaded["runtime_identity"]["model_id"] == flash.MODEL_REPOSITORY
        assert loaded["runtime_identity"]["flash_precision"] == "BF16"
        instance.active = "run-1"
        instance.execute(make_message(MessageType.EXECUTE, request_id="run-1", payload={
            "run_id": "run-1", "stage_dir": str(stage),
            "task": {"task_type": flash.TASK_ID, "caption": "Bright pop", "lyrics": "[Verse]\nHi", "duration": 10, "seed": 9}}))
        result = capture.of(MessageType.RESULT)[0][2]
        keys = {item["key"]: item for item in result["manifest"]["artifacts"]}
        assert set(keys) == {"audio.song", "score.abc", "flash.report"}
        info = sf.info(str(stage / "song.wav"))
        assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_24")
        assert keys["audio.song"]["audio"]["duration"] == pytest.approx(1.0)
        assert (stage / "score.abc").read_text(encoding="utf-8").startswith("X:1")
        report = json.loads((stage / "flash.json").read_text(encoding="utf-8"))
        assert report["service_audio"]["subtype"] == "FLOAT" and report["plan"]["bpm"] == 120
        assert result["effective_payload"]["acemusic_session_id"] in fake.sessions
        assert result["effective_payload"]["seed"] == 9 and result["effective_compute"]["resolved_seed"] == 9
        assert result["effective_compute"]["gpu_memory_peak_mib"] == 4096
        sent = [body for method, path, body in fake.requests if path == "/api/sessions"][0]
        assert sent["caption"] == "Bright pop" and sent["duration"] == 10 and "task_type" not in sent
        assert any(item[2]["data"].get("session_id") for item in capture.of(MessageType.PROGRESS))
        instance.handle(make_message(MessageType.UNLOAD, request_id="unload-1", payload={}))
        assert fake.shutdown_requested and capture.of(MessageType.UNLOADED)


def test_worker_reads_every_event_page_before_finishing(worker, isolated_runtime, monkeypatch):
    instance, capture, stage = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        original = fake.new_session

        def noisy(body):
            created = original(body)
            events = fake.sessions[created["id"]]["events"]
            filler = [{"seq": 10 + i, "event": "lm_progress", "stage": "music", "tokens": i} for i in range(700)]
            late = [{"seq": 800, "event": "abc_final", "text": "X:1\nK:C\nCDEF|"},
                    {"seq": 801, "event": "audio", "start": 0, "end": 48000}]
            fake.sessions[created["id"]]["events"] = events[:3] + filler + late
            return created

        fake.new_session = noisy
        _load(instance, models)
        instance.execute(make_message(MessageType.EXECUTE, request_id="run-1", payload={
            "run_id": "run-1", "stage_dir": str(stage), "task": {"caption": "x", "duration": 10}}))
        assert capture.of(MessageType.RESULT), capture.of(MessageType.ERROR)
        assert (stage / "score.abc").read_text(encoding="utf-8") == "X:1\nK:C\nCDEF|"


def test_worker_reports_service_warmup_while_loading(worker, isolated_runtime, monkeypatch):
    instance, capture, _ = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs, warming=2) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        _load(instance, models)
        progress = [item for item in capture.of(MessageType.PROGRESS) if item[1] == "load-1"]
        assert progress and progress[0][2]["data"]["readiness"] == "warming"
        assert "Language model loading" in progress[0][2]["message"]
        assert capture.of(MessageType.LOADED)


def test_supervisor_forwards_load_progress_to_the_run(tmp_path):
    from backend.worker_supervisor import WorkerSupervisor

    profile = build_flash_registration().runtime_profile
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json,sys\n"
        "def send(t, rid=None, **p): sys.stdout.write(json.dumps({'version':1,'type':t,'request_id':rid,'payload':p})+'\\n'); sys.stdout.flush()\n"
        f"ident=dict(engine_id={flash.ENGINE_ID!r}, profile_id={flash.PROFILE_ID!r}, adapter_id={flash.ADAPTER_ID!r}, protocol_version=1)\n"
        "send('hello', **ident)\n"
        "for line in sys.stdin:\n"
        "    m=json.loads(line)\n"
        "    if m['type']=='hello_ack': send('ready', m['request_id'], **ident)\n"
        "    elif m['type']=='load':\n"
        "        send('progress', m['request_id'], run_id='load', message='warming', data={'readiness':'warming'})\n"
        "        send('loaded', m['request_id'], loaded=True)\n"
        "    elif m['type']=='shutdown': send('shutdown_ack', m['request_id']); break\n",
        encoding="utf-8")
    import sys as _sys

    supervisor = WorkerSupervisor(profile, worker_command=[_sys.executable, str(script)], startup_timeout=20, request_timeout=20)
    seen = []
    try:
        supervisor.start()
        supervisor.load({}, progress_callback=seen.append)
    finally:
        supervisor.stop()
    assert seen and seen[0]["data"] == {"readiness": "warming"}


def test_worker_retake_uses_official_endpoint(worker, isolated_runtime, monkeypatch):
    instance, capture, stage = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        _load(instance, models)
        source = fake.new_session({"caption": "source"})["id"]
        fake.sessions[source]["status"] = "complete"
        instance.execute(make_message(MessageType.EXECUTE, request_id="run-1", payload={
            "run_id": "run-1", "stage_dir": str(stage),
            "task": {"task_type": RETAKE_TASK_ID, "source_artifact_id": "artifact-1", "keep_seconds": 12.5,
                     "seed": 5, "source_session_id": source}}))
        assert ("POST", f"/api/sessions/{source}/retake", {"seconds": 12.5, "seed": 5}) in fake.requests
        result = capture.of(MessageType.RESULT)[0][2]
        assert result["effective_payload"]["retake"]["source"] == source


def test_worker_cancel_stops_official_song(worker, isolated_runtime, monkeypatch):
    instance, capture, stage = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs, slow=True) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        _load(instance, models)
        instance.cancel_event.set()
        instance.execute(make_message(MessageType.EXECUTE, request_id="run-1", payload={
            "run_id": "run-1", "stage_dir": str(stage), "task": {"caption": "Long song"}}))
        assert fake.stopped and capture.of(MessageType.CANCELLED)
        assert not capture.of(MessageType.RESULT)


def test_worker_reports_service_failure(worker, isolated_runtime, monkeypatch):
    instance, capture, stage = worker
    models, songs = isolated_runtime
    with FakeAceMusic(models, songs, fail=True) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        _load(instance, models)
        instance.execute(make_message(MessageType.EXECUTE, request_id="run-1", payload={
            "run_id": "run-1", "stage_dir": str(stage), "task": {"caption": "x"}}))
        error = capture.of(MessageType.ERROR)[0][2]
        assert error["code"] == "acemusic_song_failed" and "model process failed" in error["message"]


# ------------------------------------------------------------------- HTTP API
def test_bridge_api_status_and_live_audio_proxy(isolated_runtime, monkeypatch, tmp_path):
    from fastapi import FastAPI

    from backend.acemusic_flash.api import router

    models, songs = isolated_runtime
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    monkeypatch.delenv("ACEMUSIC_FLASH_PORT", raising=False)
    status = client.get("/api/acemusic/status").json()
    assert status["service"] == {"running": False} and status["official_ui_url"] is None
    assert status["runtime"]["installed"] is False and status["models"]["loadable"] is False
    assert client.get(f"/api/acemusic/sessions/{'a' * 32}/events").status_code == 409
    with FakeAceMusic(models, songs) as fake:
        monkeypatch.setenv("ACEMUSIC_FLASH_PORT", str(fake.port))
        sid = fake.new_session({"caption": "x"})["id"]
        status = client.get("/api/acemusic/status").json()
        assert status["service"]["readiness"] == "ready" and status["official_ui_url"].endswith(str(fake.port))
        page = client.get(f"/api/acemusic/sessions/{sid}/events?since=0").json()
        assert {event["event"] for event in page["events"]} <= {"audio", "status", "first_pcm"}
        assert all("text" not in event for event in page["events"])
        # Hundreds of language-model progress events must not hide the audio.
        noisy = fake.new_session({"caption": "long"})["id"]
        session = fake.sessions[noisy]
        progress = [{"seq": 100 + i, "event": "lm_progress", "stage": "music", "tokens": i} for i in range(600)]
        session["events"] = session["events"][:5] + progress + [{"seq": 900, "event": "audio", "start": 0, "end": 96000}]
        page = client.get(f"/api/acemusic/sessions/{noisy}/events?since=0").json()
        assert page["since"] == 900 and page["events"][-1] == {"seq": 900, "event": "audio", "start": 0, "end": 96000}
        assert client.get(f"/api/acemusic/sessions/{noisy}/events?since=900").json()["events"] == []
        pcm = client.get(f"/api/acemusic/sessions/{sid}/pcm?start=0&end=480")
        assert pcm.status_code == 200 and len(pcm.content) == 480 * 8
        assert client.get(f"/api/acemusic/sessions/{sid}/pcm?start=0&end=2000000").status_code == 400
        assert client.get("/api/acemusic/sessions/../pcm?start=0&end=1").status_code in {400, 404}
