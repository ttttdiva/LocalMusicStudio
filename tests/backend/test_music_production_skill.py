"""CPU-only checks for the agent music-production helper."""
import io
import json
import wave

import pytest

from scripts.music_production import render


def manifest(tmp_path, body=None, out="preview"):
    (tmp_path / "lyrics.txt").write_text("[Verse]\noriginal example", encoding="utf-8")
    (tmp_path / "score.abc").write_text("X:1\nK:C\nC D E F|", encoding="utf-8")
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({"defaults": {"duration": 10}, "jobs": [{
        "name": "one", "out": out, "body": body or {"caption": "gentle pop", "seed": 42},
        "lyrics_file": "lyrics.txt", "score_file": "score.abc"
    }]}), encoding="utf-8")
    return path


def test_manifest_files_and_plan_only(tmp_path):
    path = manifest(tmp_path, {"caption": "gentle pop", "music": False})
    name, out, body = render.load_jobs(path)[0]
    assert name == "one" and out == tmp_path / "preview"
    assert body["lyrics"].startswith("[Verse]") and body["score"].startswith("X:")
    assert body["music"] is False and body["batch"] == 1
    assert not out.exists()


@pytest.mark.parametrize("out", ["../escape", ".", "/absolute"])
def test_output_bounds(tmp_path, out):
    with pytest.raises(ValueError):
        render.load_jobs(manifest(tmp_path, out=out))


def test_invalid_caption(tmp_path):
    with pytest.raises(ValueError):
        render.load_jobs(manifest(tmp_path, {"caption": ""}))


def test_uncertain_post_never_retried(tmp_path):
    name, out, body = render.load_jobs(manifest(tmp_path))[0]

    class Failing:
        calls = 0
        def create_session(self, body):
            self.calls += 1
            raise TimeoutError("uncertain")

    client = Failing()
    with pytest.raises(TimeoutError):
        render.render(client, name, out, body, 10)
    with pytest.raises(ValueError):
        render.render(client, name, out, body, 10)
    assert client.calls == 1 and (out / "request.json").exists()


def test_render_and_resume(tmp_path):
    name, out, body = render.load_jobs(manifest(tmp_path))[0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(3)
        f.setframerate(48000)
        f.writeframes(bytes(6 * 48))

    class Client:
        calls = 0
        def create_session(self, body):
            self.calls += 1
            return {"id": "a" * 32, "status": "running"}
        def events(self, sid, since):
            if not since:
                return {"status": "complete", "events": [
                    {"seq": 1, "event": "metadata", "metadata": {"bpm": 120}},
                    {"seq": 2, "event": "abc_final", "text": "K:C"}
                ]}
            return {"status": "complete", "events": []}
        def session(self, sid):
            return {"options": {"seed": 42}}
        def audio(self, sid, fmt):
            return buf.getvalue() if fmt == "wav" else b"fLaC"

    client = Client()
    first = render.render(client, name, out, body, 10)
    assert first["status"] == "complete" and first["audio"]["sample_rate"] == 48000
    assert render.render(client, name, out, body, 10) == first
    assert client.calls == 1
    with pytest.raises(ValueError):
        render.completed(out, {**body, "seed": 43})
