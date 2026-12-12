"""Score, reference and restart contracts; real model validation is recorded separately."""
import io
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError
from backend.app import create_app
from backend.config import AppSettings
from backend.composition.contracts import Melody, YueTask, Reference, melody_abc

def note(pitch=60, start=0, duration=1, id="n1", voice="Vocal"):
    return dict(id=id, pitch=pitch, start=start, duration=duration, voice=voice)

def test_score_retains_octaves_accidentals_rests_and_ties():
    value = Melody(notes=[note(61, 3, 2), note(60, 6, 1, "n2"), note(72, 0, .25, "n3", "Ins")])
    abc = melody_abc(value)
    assert "z12 ^C4- | ^C4 z4 =C4" in abc
    assert "=C'1" in abc
    assert "[V: Vocal]" in abc and "[V: Ins]" in abc

@pytest.mark.parametrize("notes", [
    [note(),note(start=.5,id="n2")], [note(start=.1)], [note(),note(start=3)], [note(duration=float('nan'))]
])
def test_invalid_piano_input_rejected(notes):
    with pytest.raises(ValidationError): Melody(notes=notes)

def test_reference_is_never_a_silent_attachment():
    base = dict(caption="Pop",lyrics="[Verse]\nNew morning",seed=7)
    reference = dict(source_artifact_id="managed", start_seconds=0, end_seconds=10)
    with pytest.raises(ValidationError): YueTask(**base,reference=reference)
    with pytest.raises(ValidationError): YueTask(**base,use_melody=True)
    with pytest.raises(ValidationError): YueTask(**base,melody=Melody(notes=[note()]),use_melody=True,cot="off")
    with pytest.raises(ValidationError): Reference(**{**reference,"end_seconds":301})

def test_draft_survives_server_recreation_and_rejects_invalid_range(tmp_path):
    settings=AppSettings(output_dir=tmp_path/'outputs',log_dir=tmp_path/'logs')
    app=create_app(settings=settings)
    with TestClient(app) as client:
        audio=io.BytesIO();sf.write(audio,np.zeros(48000),24000,format='WAV')
        uploaded=client.post('/api/audio/assets',files={'file':('reference.wav',audio.getvalue(),'audio/wav')})
        assert uploaded.status_code==201,uploaded.text
        source=uploaded.json()['id']
        payload=dict(caption='style',lyrics='[Verse]\nWords',seed=12,melody={'bpm':95,'notes':[note()]},
                     reference=dict(source_artifact_id=source,start_seconds=0,end_seconds=2),
                     editor=dict(caption='raw style', lyrics='[Verse]\nRaw words', caption_mode='structured', instrumental=True,
                                 structured=dict(globalMetadata='one', vocalDetails='two', arrangement='three')))
        saved=client.put('/api/composition/draft',json=payload)
        assert saved.status_code==200,saved.text
        invalid=client.post('/api/composition/transcribe',json=dict(source_artifact_id=source,start_seconds=0,end_seconds=3))
        assert invalid.status_code==422,invalid.text
        # An in-progress range can be saved with the other edits, even though
        # it cannot be sent to the transcription/generation endpoints.
        editing = {**payload, 'reference': {**payload['reference'], 'start_seconds': 2, 'end_seconds': 1}}
        assert client.put('/api/composition/draft', json=editing).status_code == 200
        assert client.put('/api/composition/draft', json=payload).json() == saved.json()
        # Even direct generic submission cannot claim an untranscribed reference.
        task={k: v for k, v in payload.items() if k != 'editor'}
        task.update(use_melody=True, reference={**payload['reference'], 'transcription_run_id': uploaded.json()['run_id']})
        invalid=client.post('/api/runs',json=dict(engine_id='yue2',task_type='yue2.generate',task=task))
        assert invalid.status_code==422,invalid.text
        project = client.post('/api/projects', json={'name': 'Synthetic project'}).json()['id']
        invalid = client.post(f'/api/composition/generate?project_id={project}', json=task)
        assert invalid.status_code == 422, invalid.text
        assert client.get(f'/api/projects/{project}/compositions').json() == []
    with TestClient(create_app(settings=settings)) as restarted:
        assert restarted.get('/api/composition/draft').json()==saved.json()
        assert restarted.get(f'/api/audio/assets/{source}').status_code==200
        assert restarted.get('/api/engines').status_code==200
