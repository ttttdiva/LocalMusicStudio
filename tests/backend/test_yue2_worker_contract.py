"""Adapter-only tests. Fake pipeline output does not validate model quality."""
from types import SimpleNamespace
import json
import sys
import numpy as np
import pytest
from backend.composition.contracts import YueTask, TranscribeTask, Melody, melody_abc
from backend.runtime_protocol import MessageType, make_message
from backend.workers.yue2_worker import YueWorker

@pytest.mark.parametrize('truncated',[False,True])
def test_worker_forwards_edited_score_and_interprets_stage_truncation(tmp_path,monkeypatch,truncated):
    for key,value in {'LMS_WORKER_ENGINE_ID':'yue2','LMS_WORKER_PROFILE_ID':'yue2.cuda','LMS_WORKER_ADAPTER_ID':'yue2.native',
                      'LMS_WORKER_STAGING_ROOT':str(tmp_path)}.items():monkeypatch.setenv(key,value)
    worker=YueWorker();calls=[];messages=[]
    def infer(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(audio=np.zeros((100,2)),sample_rate=48000,abc=kwargs['abc'],
            truncated={'abc':False,'semantic':truncated},config={},weights={},timing={},request_identity='unit-only')
    worker.engine=infer;worker.identity=lambda:{}
    worker.send=lambda kind,rid=None,**payload:messages.append((kind,payload))
    stage=tmp_path/'run';stage.mkdir()
    task=YueTask(caption='Pop',lyrics='[Verse]\nOne line',seed=11,cot='melody',use_melody=True,
                 melody=Melody(notes=[dict(id='edited',pitch=76,start=1.25,duration=.75)]))
    worker.execute(make_message(MessageType.EXECUTE,request_id='run',payload={'run_id':'run','stage_dir':str(stage),'task':task.model_dump()}))
    assert len(calls)==1
    assert calls[0]['abc']==melody_abc(task.melody)
    assert calls[0]['lyrics']==task.lyrics and calls[0]['seed']==11
    result=next(payload for kind,payload in messages if kind==MessageType.RESULT)
    assert result['effective_payload']['truncated'] is truncated
    assert any('トークン上限' in warning for warning in result['warnings']) is truncated
    assert result['effective_payload']['abc']==calls[0]['abc']


def test_sheetsage_retries_tail_grid_error_with_internal_silence(tmp_path, monkeypatch):
    for key, value in {
        'LMS_WORKER_ENGINE_ID': 'sheetsage2',
        'LMS_WORKER_PROFILE_ID': 'sheetsage2.cuda',
        'LMS_WORKER_ADAPTER_ID': 'sheetsage2.native',
        'LMS_WORKER_STAGING_ROOT': str(tmp_path),
    }.items():
        monkeypatch.setenv(key, value)

    worker = YueWorker()
    calls = []
    messages = []

    class FakeEngine:
        def transcribe(self, audio, *, sampling_rate, melody_only):
            calls.append((len(audio), sampling_rate, melody_only))
            if len(calls) == 1:
                raise ValueError(
                    "Ins: MIDI note pitch=79 at 1.977604-2.000000 "
                    "cannot be represented on the decoded subbeat grid"
                )
            return {"abc": "X:1\nQ:1/4=120\n", "midi": b"fake-midi"}

    fake_note = SimpleNamespace(pitch=60, start=0.0, end=1.0)
    fake_track = SimpleNamespace(name="Ins", notes=[fake_note])
    fake_midi = SimpleNamespace(instruments=[fake_track])
    monkeypatch.setitem(
        sys.modules,
        "pretty_midi",
        SimpleNamespace(PrettyMIDI=lambda _: fake_midi),
    )

    worker.engine = FakeEngine()
    worker.identity = lambda: {}
    worker.source = lambda payload, task, stage: (
        np.zeros((200, 2), dtype=np.float32),
        100,
        {"source": "unit"},
    )
    worker.send = lambda kind, rid=None, **payload: messages.append((kind, payload))

    stage = tmp_path / "run"
    stage.mkdir()
    task = TranscribeTask(
        source_artifact_id="managed",
        start_seconds=0,
        end_seconds=2,
    )
    worker.execute(
        make_message(
            MessageType.EXECUTE,
            request_id="run",
            payload={
                "run_id": "run",
                "stage_dir": str(stage),
                "task": task.model_dump(),
            },
        )
    )

    assert calls == [(200, 100, True), (300, 100, True)]
    result = next(payload for kind, payload in messages if kind == MessageType.RESULT)
    assert result["effective_payload"]["duration"] == 2
    assert result["effective_payload"]["transcription_padding_seconds"] == 1.0
    assert any("末尾に1秒の無音" in warning for warning in result["warnings"])

    report = json.loads((stage / "composition.json").read_text(encoding="utf-8"))
    assert report["transcription_padding_seconds"] == 1.0
    assert report["melody"]["notes"][0]["pitch"] == 60
