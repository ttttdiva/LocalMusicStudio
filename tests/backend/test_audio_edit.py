"""Audio edit contracts, real CPU subprocess/API and deterministic signal tests.

Mock inference in the DSP unit tests checks application-owned assembly only;
it is deliberately not presented as a test of AuK's model/audio quality.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.audio_edit.contracts import (
    OPERATIONS, LENGTH_CHANGING, EditTask, AukEditTask, AudioToolsTask, build_plan,
)
from backend.audio_edit.dsp import run_edit, EditCancelled
from backend.audio_edit.runtime import audio_worker_factory
from backend.config import AppSettings
from backend.engine_registry import get_engine_registry
from backend.engines.auk import build_audio_registrations
from backend.worker_supervisor import WorkerUnavailableError


def task(operation="denoise", **kwargs):
    return EditTask(operation=operation, source_artifact_id="source-1", **kwargs)


@pytest.mark.parametrize("op", OPERATIONS, ids=lambda op: op["id"])
def test_every_published_operation_has_a_valid_plan_and_explicit_instruction(op):
    values = {f["name"]: f.get("default", "test text") for f in op["fields"]}
    payload = {"operation": op["id"], "source_artifact_id": None if op["id"] == "tts" else "source-1",
               "parameters": values, "output_mode": "full" if op["id"] == "remove" else "clip",
               "isolated_vocals": op["id"] == "lyrics"}
    if op["id"] in LENGTH_CHANGING - {"speed"}: payload["target_seconds"] = 2
    if op["id"] != "tts": payload["end_seconds"] = 2
    parsed = (AukEditTask if op["engine_id"] == "auk" else AudioToolsTask)(**payload)
    plan = build_plan(parsed, 5)
    assert plan["engine_id"] == op["engine_id"]
    assert bool(plan["instruction"]) == (op["engine_id"] == "auk")
    assert plan["calls_per_take"] >= 1
    assert plan["output_seconds"] > 0


@pytest.mark.parametrize("patch", [
    {"source_artifact_id": "../input.wav"}, {"source_artifact_id": "D:\\audio.wav"},
    {"seed": 2**53}, {"seed": True}, {"seed": 1.5}, {"num_takes": 0}, {"num_takes": 5},
    {"num_takes": True}, {"start_seconds": float("nan")}, {"overlap_seconds": float("inf")},
    {"end_seconds": 1, "start_seconds": 2}, {"parameters": {"strength": 50}},
    {"target_seconds": 5}, {"auto_extract_vocals": True}, {"operation": "drum_stems"},
])
def test_invalid_requests_fail_closed(patch):
    with pytest.raises(ValidationError):
        EditTask.model_validate({"operation": "denoise", "source_artifact_id": "source-1", **patch})


def test_operation_specific_validation_and_engine_binding():
    with pytest.raises(ValidationError): AukEditTask(operation="gain", source_artifact_id="source-1")
    with pytest.raises(ValidationError): AudioToolsTask(operation="denoise", source_artifact_id="source-1")
    with pytest.raises(ValidationError): AudioToolsTask(operation="gain", source_artifact_id="source-1", num_takes=2)
    with pytest.raises(ValidationError): task("lyrics", parameters={"original": "a", "replacement": "b"})
    with pytest.raises(ValidationError): task("speech_remove", parameters={"text": "a"})
    with pytest.raises(ValidationError): task("speaker_order", parameters={"speaker": 1.25})
    with pytest.raises(ValidationError): task("gain", parameters={"db": float("nan")})
    with pytest.raises(ValidationError): task("remove", output_mode="full", preview=True)


@pytest.mark.parametrize("factor", [0.5, 0.75, 1.25, 1.5, 2.0])
def test_speed_long_form_keeps_shared_budget_and_timeline(factor):
    plan = build_plan(task("speed", parameters={"factor": factor}, end_seconds=180), 180)
    assert plan["target_seconds"] == pytest.approx(180 / factor)
    assert len(plan["chunks"]) > 1
    assert plan["chunks"][0]["start"] == 0
    assert plan["chunks"][-1]["end"] == 180
    for i, chunk in enumerate(plan["chunks"]):
        assert chunk["end"] - chunk["start"] + chunk["target_seconds"] <= 29.000001
        assert chunk["output_start"] == pytest.approx(chunk["start"] / factor)
        if i: assert chunk["start"] < plan["chunks"][i - 1]["end"]


@pytest.mark.parametrize("operation,params", [("speaker_order", {}), ("target_speaker", {"text": "hello"}),
                                               ("lyrics", {"original": "a", "replacement": "b"})])
def test_speaker_and_content_tasks_never_silently_split_or_shorten_preview(operation, params):
    for preview in (False, True):
        with pytest.raises(ValueError, match="cannot be split"):
            build_plan(task(operation, parameters=params, end_seconds=20, preview=preview, isolated_vocals=True), 30)


def test_preview_and_bounds():
    plan = build_plan(task(end_seconds=30, preview=True), 60)
    assert plan["selected_seconds"] == 5 and plan["output_mode"] == "clip"
    with pytest.raises(ValueError): build_plan(task(end_seconds=61), 60)
    with pytest.raises(ValueError): build_plan(task(), 1801)
    with pytest.raises(ValueError): build_plan(task("fade", end_seconds=.5, parameters={"fade_in": .4, "fade_out": .4}), 1)
    with pytest.raises(ValueError): build_plan(task("remove", output_mode="full"), 1)
    plan = build_plan(task("lyrics", parameters={"original": "a", "replacement": "b"}, auto_extract_vocals=True), 5)
    assert plan["calls_per_take"] == 2


def signal(seconds=2, channels=2, rate=8000):
    samples = np.arange(round(seconds * rate), dtype=np.float32)
    mono = np.sin(samples * 2 * np.pi * 220 / rate) * .2
    return np.column_stack([mono * (i + 1) for i in range(channels)])


@pytest.mark.parametrize("operation,params", [
    ("gain", {"db": -6}), ("normalize", {"peak_db": -3}), ("fade", {"fade_in": .1, "fade_out": .1}),
    ("reverse", {}), ("silence", {}),
])
def test_cpu_full_edits_preserve_every_sample_outside_selection(operation, params):
    source = signal()
    original = source.copy()
    results, plan = run_edit(source, 8000, task(operation, parameters=params, start_seconds=.5, end_seconds=1.5, output_mode="full"))
    full, clip = [item["audio"] for item in results]
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(full[:4000], source[:4000])
    np.testing.assert_array_equal(full[12000:], source[12000:])
    assert full.shape == source.shape and clip.shape == (8000, 2)
    if operation == "silence": assert not np.any(clip)
    if operation == "gain": np.testing.assert_allclose(clip, source[4000:12000] * 10 ** (-6 / 20), atol=1e-7)
    if operation == "normalize": assert np.max(np.abs(clip)) == pytest.approx(10 ** (-3 / 20), abs=1e-6)
    if operation == "reverse": np.testing.assert_array_equal(clip, source[4000:12000][::-1])
    if operation == "fade": assert not np.any(clip[0]) and not np.any(clip[-1])
    assert plan["source_selection_frames"] == {"start": 4000, "end": 12000, "sample_rate": 8000}


def test_trim_remove_clipping_and_zero_selection():
    source = signal()
    clip, _ = run_edit(source, 8000, task("trim", start_seconds=.5, end_seconds=1.5))
    np.testing.assert_array_equal(clip[0]["audio"], source[4000:12000])
    removed, plan = run_edit(source, 8000, task("remove", start_seconds=.5, end_seconds=1.5, output_mode="full"))
    assert len(removed) == 1
    np.testing.assert_array_equal(removed[0]["audio"], np.concatenate([source[:4000], source[12000:]]))
    assert plan["output_seconds"] == 1
    _, boosted = run_edit(source, 8000, task("gain", parameters={"db": 24}))
    assert any("クリップ" in w for w in boosted["warnings"])
    with pytest.raises(ValueError, match="one audio sample"):
        run_edit(source, 8000, task("gain", end_seconds=.000001))


def test_chunk_overlap_is_normalized_and_original_stereo_is_untouched():
    source = np.full((8000 * 26, 2), .25, np.float32)
    calls = []
    def infer(data, rate, instruction, seconds, seed):
        calls.append((len(data) / rate, seconds, seed))
        assert data.shape[1] == 1
        return np.full((round(seconds * 8000), 1), .25, np.float32), 8000
    output, plan = run_edit(source, 8000, task(seed=7), infer=infer)
    assert output[0]["audio"].shape == (8000 * 26, 1)
    np.testing.assert_allclose(output[0]["audio"], .25, atol=1e-7)
    assert len(calls) > 1
    assert [x[2] for x in calls] == list(range(7, 7 + len(calls)))
    assert all(a + b <= 29.000001 for a, b, _ in calls)
    assert plan["calls_per_take"] == len(calls)


def test_full_auk_result_keeps_source_format_and_native_mono_clip():
    source = signal(seconds=3, rate=44100)
    def infer(data, rate, instruction, seconds, seed):
        return np.full((round(seconds * 24000), 1), .1, np.float32), 24000
    outputs, _ = run_edit(source, 44100, task(start_seconds=.501, end_seconds=1.509, output_mode="full"), infer=infer)
    assert outputs[0]["sample_rate"] == 44100 and outputs[0]["audio"].shape == source.shape
    assert outputs[1]["sample_rate"] == 24000 and outputs[1]["audio"].shape[1] == 1
    start, end = round(.501 * 44100), round(1.509 * 44100)
    np.testing.assert_array_equal(outputs[0]["audio"][:start], source[:start])
    np.testing.assert_array_equal(outputs[0]["audio"][end:], source[end:])


def test_lyric_prerequisite_and_cancellation_are_real_pipeline_boundaries():
    source = signal(seconds=2)
    calls = []
    def infer(data, rate, instruction, seconds, seed):
        calls.append(instruction)
        return data.copy(), rate
    outputs, plan = run_edit(source, 8000, task("lyrics", auto_extract_vocals=True,
        parameters={"original": "old", "replacement": "new"}), infer=infer)
    assert len(calls) == 2 and "singing voice" in calls[0] and '"old"' in calls[1]
    assert plan["calls_per_take"] == 2
    with pytest.raises(EditCancelled): run_edit(source, 8000, task(), infer=infer, cancel=lambda: True)
    calls.clear()
    with pytest.raises(EditCancelled):
        run_edit(np.zeros((8000 * 30, 1), np.float32), 8000, task(), infer=infer, cancel=lambda: len(calls) > 0)
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["empty", "nan", "stereo", "wrong_duration", "bad_rate"])
def test_invalid_model_output_is_not_published(kind):
    def infer(data, rate, instruction, seconds, seed):
        if kind == "empty": return np.zeros((0, 1), np.float32), rate
        if kind == "nan": return np.full((len(data), 1), np.nan), rate
        if kind == "stereo": return np.zeros((len(data), 2)), rate
        if kind == "wrong_duration": return np.zeros((rate, 1)), rate
        return np.zeros((len(data), 1)), 0
    with pytest.raises(ValueError): run_edit(signal(), 8000, task(), infer=infer)


@pytest.fixture
def client(tmp_path):
    settings = AppSettings(output_dir=tmp_path / "outputs", state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    with TestClient(create_app(settings)) as c:
        yield c


def wav_bytes(channels=1, subtype="PCM_24", seconds=1):
    stream = io.BytesIO()
    sf.write(stream, signal(seconds, channels), 8000, format="WAV", subtype=subtype)
    return stream.getvalue()


def upload(client, raw=None, name="voice.wav"):
    raw = raw or wav_bytes()
    response = client.post("/api/audio/assets", files={"file": (name, raw, "audio/wav")})
    assert response.status_code == 201, response.text
    return response.json()


def wait_run(client, run_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = client.get(f"/api/runs/{run_id}").json()
        if result["status"] in {"completed", "failed", "cancelled", "interrupted"}: return result
        time.sleep(.03)
    pytest.fail(f"worker did not finish: {result}")


def test_original_waveform_annotations_and_workspace_survive_reopen(client):
    raw = wav_bytes(channels=2)
    asset = upload(client, raw, "original.wav")
    original = client.get(f"/api/audio/assets/{asset['id']}/original")
    assert original.status_code == 200 and original.content == raw
    wave = client.get(f"/api/audio/assets/{asset['id']}/waveform?bins=32").json()
    assert len(wave["peaks"]) == 32 and wave["channels"] == 2
    assert wave["peak_dbfs"] < 0 and wave["clipping_ratio"] == 0
    patched = client.patch(f"/api/audio/assets/{asset['id']}", json={"name": "New name", "note": "review",
        "favorite": True, "regions": [{"name": "line", "start": .2, "end": .6}]})
    assert patched.status_code == 200, patched.text
    assert client.get(f"/api/audio/assets/{asset['id']}").json()["favorite"] is True
    assert client.patch(f"/api/audio/assets/{asset['id']}", json={"regions": [{"name": "bad", "start": 0, "end": 2}]}).status_code == 422
    draft = {"operationId": "gain", "sourceId": asset["id"], "parameters": {"db": -6}, "start": .2, "end": .6}
    assert client.put("/api/audio/workspace", json=draft).status_code == 200
    # New workspace instance uses the same server-owned database, not a browser store.
    from backend.audio_edit.workspace import AudioWorkspace
    ws = client.app.state.audio_workspace
    reopened = AudioWorkspace(ws.store, ws.history, ws.db_path.parent)
    assert reopened.get_state() == draft
    assert reopened.notes(asset["id"])["note"] == "review"
    assert reopened.notes(asset["id"])["regions"][0]["name"] == "line"


@pytest.mark.parametrize("channels", [1, 2])
def test_production_cpu_subprocess_import_edit_lineage_selection_and_retention(client, channels):
    asset = upload(client, wav_bytes(channels=channels))
    before = client.get(asset["url"]).content
    payload = {"operation": "gain", "source_artifact_id": asset["id"], "start_seconds": .2,
               "end_seconds": .8, "output_mode": "full", "parameters": {"db": -6}}
    submitted = client.post("/api/audio/edits", json={"task": payload})
    assert submitted.status_code == 202, submitted.text
    run = wait_run(client, submitted.json()["id"])
    assert run["status"] == "completed", run
    assert run["derivation"]["parent_artifact_id"] == asset["id"]
    takes = client.get(f"/api/runs/{run['id']}/takes").json()
    primary = next(a for a in takes[0]["artifacts"] if a["key"] == "audio.primary")
    assert primary["audio"]["channels"] == channels and primary["audio"]["subtype"] == "PCM_24"
    result_bytes = client.get(f"/api/artifacts/{primary['id']}/download").content
    assert hashlib.sha256(result_bytes).hexdigest() == primary["sha256"]
    original, _ = sf.read(io.BytesIO(before), dtype="float32", always_2d=True)
    result, _ = sf.read(io.BytesIO(result_bytes), dtype="float32", always_2d=True)
    np.testing.assert_array_equal(result[:1600], original[:1600])
    np.testing.assert_array_equal(result[6400:], original[6400:])
    np.testing.assert_allclose(result[1600:6400], original[1600:6400] * 10**(-6/20), atol=2e-7)
    assert client.get(asset["url"]).content == before
    selected = client.post(f"/api/runs/{run['id']}/selection", json={"take_id": takes[0]["id"], "artifact_id": primary["id"]})
    assert selected.status_code == 200, selected.text
    assert client.get(f"/api/runs/{run['id']}/selection").json()["artifact_id"] == primary["id"]
    assert client.delete(f"/api/history/{asset['history_id']}").status_code == 422
    assert client.get(asset["url"]).status_code == 200
    # Derive again from the result, not a frontend-local file.
    again = client.post("/api/audio/edits", json={"task": {"operation": "trim", "source_artifact_id": primary["id"], "end_seconds": .2}})
    assert again.status_code == 202, again.text
    assert wait_run(client, again.json()["id"])["status"] == "completed"


def test_reject_invalid_uploads_ranges_ids_and_engine_payloads(client):
    assert client.post("/api/audio/assets", files={"file": ("bad.wav", b"not audio")}).status_code == 422
    assert client.post("/api/audio/assets", files={"file": ("empty.wav", b"")}).status_code == 422
    stream = io.BytesIO(); sf.write(stream, np.full((8000, 1), np.nan), 8000, format="WAV", subtype="FLOAT")
    assert client.post("/api/audio/assets", files={"file": ("nan.wav", stream.getvalue())}).status_code == 422
    asset = upload(client)
    assert client.post("/api/audio/plan", json={"operation": "denoise", "source_artifact_id": asset["id"], "end_seconds": 2}).status_code == 422
    assert client.post("/api/audio/edits", json={"task": {"operation": "gain", "source_artifact_id": "../source.wav"}}).status_code == 422
    assert client.post("/api/audio/edits", json={"task": {"operation": "denoise", "source_artifact_id": asset["id"]}, "installation_id": "auk.encoder"}).status_code == 422
    assert client.get("/api/audio/assets/unknown").status_code == 404


def test_missing_auk_environment_does_not_return_success_or_publish_fake_audio(client, monkeypatch, tmp_path):
    # The actual factory is exercised without installing AuK or synthesizing a fake GPU.
    reg = next(r for r in build_audio_registrations() if r.definition.id == "auk")
    missing = tmp_path / "missing-auk"
    monkeypatch.setenv("AUK_WORKER_ENV", str(missing))
    with pytest.raises(WorkerUnavailableError, match="environment is missing"):
        audio_worker_factory(reg.runtime_profile.model_copy(update={"environment": str(missing)}))
    invalid = reg.runtime_profile.model_copy(update={"environment": str(tmp_path / "wrong")})
    with pytest.raises(WorkerUnavailableError, match="AUK_WORKER_ENV"): audio_worker_factory(invalid)


def test_cpu_factory_rejects_caller_selected_interpreter():
    reg = next(r for r in build_audio_registrations() if r.definition.id == "audio-tools")
    bad = reg.runtime_profile.model_copy(update={"python_executable": "/tmp/untrusted-python"})
    with pytest.raises(WorkerUnavailableError): audio_worker_factory(bad)


def test_local_setup_status_is_configuration_only_and_editor_state_is_typed(client):
    status = client.get("/api/audio/setup")
    assert status.status_code == 200, status.text
    assert {m["id"] for m in status.json()["models"]} == {"auk.base", "auk.flash", "auk.encoder"}
    assert "CUDA" in status.json()["note"]
    assert client.put("/api/audio/workspace", json={"parameters": {"text": {"not": "a string"}}}).status_code == 422
    assert client.put("/api/audio/workspace", json={"operationId": "invented"}).status_code == 422
    assert client.put("/api/audio/workspace", json={"source_path": "/tmp/untrusted"}).status_code == 422


def test_original_filename_is_not_replaced_by_display_label(client):
    asset = upload(client, name="original.wav")
    client.patch(f"/api/audio/assets/{asset['id']}", json={"name": "My favourite vocal"})
    original = client.get(f"/api/audio/assets/{asset['id']}/original")
    assert "original.wav" in original.headers["content-disposition"]


def test_model_receipt_verifies_hashes_and_rejects_extra_shards(tmp_path):
    from backend.audio_edit.model_files import MANIFEST_NAME, inspect_snapshot, file_sha256
    data = tmp_path / "model.safetensors"
    data.write_bytes(b"test fixture, not a model")
    receipt = {"schema_version": 1, "model_id": "test/model", "revision": "a" * 40,
               "files": [{"path": data.name, "size_bytes": data.stat().st_size, "sha256": file_sha256(data)}]}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(receipt))
    observed = inspect_snapshot(tmp_path, "test/model", verify_hashes=True)
    assert observed["verification"] == "sha256" and observed["observed_revision"] == "a" * 40
    with pytest.raises(ValueError): inspect_snapshot(tmp_path, "wrong/model")
    data.write_bytes(b"x" * data.stat().st_size)
    with pytest.raises(ValueError, match="integrity"): inspect_snapshot(tmp_path, "test/model", verify_hashes=True)
    receipt["files"][0]["sha256"] = file_sha256(data)
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(receipt))
    (tmp_path / "old-shard.safetensors").write_bytes(b"old")
    with pytest.raises(ValueError, match="Unrecorded"): inspect_snapshot(tmp_path, "test/model", verify_hashes=True)


@pytest.mark.parametrize("name", ["../other.json", "/tmp/other.json", "..\\other.json"])
def test_model_receipt_paths_cannot_escape_snapshot(tmp_path, name):
    from backend.audio_edit.model_files import MANIFEST_NAME, inspect_snapshot
    receipt = {"schema_version": 1, "model_id": "test/model", "revision": "a" * 40,
               "files": [{"path": name, "size_bytes": 1, "sha256": "a" * 64}]}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(receipt))
    with pytest.raises(ValueError): inspect_snapshot(tmp_path, "test/model", verify_hashes=True)


def test_hand_copied_models_are_explicitly_revision_unverified(tmp_path):
    from backend.audio_edit.model_files import inspect_snapshot
    result = inspect_snapshot(tmp_path, "test/model")
    assert result["observed_revision"] is None and result["verification"] == "no_receipt"


def test_setup_and_requirements_use_one_upstream_commit():
    from backend.audio_edit.contracts import AUK_REVISION
    from scripts.setup_auk import AUK_REVISION as setup_revision
    assert setup_revision == AUK_REVISION
    requirement = (Path(__file__).resolve().parents[2] / "requirements-auk-worker.txt").read_text()
    assert "AuK.git@" + AUK_REVISION in requirement
    assert "transformers>=4.57,<4.58" in requirement


def test_setup_never_reuses_main_environment(monkeypatch, capsys):
    from scripts.setup_auk import ROOT, main
    monkeypatch.setenv("AUK_WORKER_ENV", str(ROOT / ".venv"))
    monkeypatch.setattr("sys.argv", ["setup_auk.py", "--check"])
    with pytest.raises(RuntimeError, match="must not reuse"): main()


def test_history_entry_resolves_exact_asset_without_latest_library_pagination(client):
    first = upload(client, name="first.wav")
    upload(client, name="second.wav")
    response = client.get('/api/audio/assets', params={'history_id': first['history_id']})
    assert response.status_code == 200, response.text
    assert [a['id'] for a in response.json()] == [first['id']]


def test_editor_rejects_non_audio_artifact_annotations_without_server_error(client):
    asset = upload(client)
    takes = client.get(f'/api/runs/{asset["run_id"]}/takes').json()
    raw = next(a for t in takes for a in t['artifacts'] if a['key'] == 'file.original')
    assert client.patch(f'/api/audio/assets/{raw["id"]}', json={'note': 'not an audio source'}).status_code == 422
    assert client.get(asset['url']).status_code == 200


def test_derived_cpu_run_inherits_source_project(client):
    project = client.post('/api/projects', json={'name': 'Audio project'}).json()
    imported = client.post('/api/audio/assets', data={'project_id': project['id']},
        files={'file': ('project.wav', wav_bytes(), 'audio/wav')})
    assert imported.status_code == 201, imported.text
    asset = imported.json()
    submitted = client.post('/api/audio/edits', json={'task': {
        'operation': 'gain', 'source_artifact_id': asset['id'], 'parameters': {'db': -3}}})
    assert submitted.status_code == 202, submitted.text
    run = wait_run(client, submitted.json()['id'])
    assert run['status'] == 'completed', run
    assert run['project_id'] == project['id']
    assert run['derivation']['parent_artifact_id'] == asset['id']


def test_encoder_preflight_requires_every_indexed_shard_and_processor(tmp_path):
    from backend.audio_edit.model_files import missing_model_files
    for name in ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json'):
        (tmp_path / name).write_text('{}')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
        'first': 'model-1.safetensors', 'second': 'model-2.safetensors'}}))
    (tmp_path / 'model-1.safetensors').write_bytes(b'fixture')
    assert missing_model_files(tmp_path, 'Qwen/Qwen2.5-Omni-3B') == ['model-2.safetensors']
    (tmp_path / 'model-2.safetensors').write_bytes(b'fixture')
    assert missing_model_files(tmp_path, 'Qwen/Qwen2.5-Omni-3B') == []
    (tmp_path / 'preprocessor_config.json').unlink()
    assert missing_model_files(tmp_path, 'Qwen/Qwen2.5-Omni-3B') == ['preprocessor_config.json']


def test_diagnostics_reports_missing_dedicated_environment_without_loading_models(client, monkeypatch, tmp_path):
    monkeypatch.setenv('AUK_WORKER_ENV', str(tmp_path / 'no-worker'))
    response = client.post('/api/audio/diagnostics', json={})
    assert response.status_code == 200
    assert response.json()['ready'] is False
    assert response.json()['cuda'] is None
    assert response.json()['issues']


def test_diagnostics_probes_the_actual_isolated_interpreter_without_auk(tmp_path):
    import sys
    from backend.audio_edit.diagnostics import inspect_python
    report = inspect_python(Path(sys.executable))
    assert report['executable'] == sys.executable
    assert report['packages']['soundfile'] == sf.__version__
