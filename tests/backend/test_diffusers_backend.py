from __future__ import annotations

import sys
import types

import numpy as np

from backend.diffusers_backend import DiffusersBackend


class _Generator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class _FakeTorch(types.SimpleNamespace):
    def __init__(self):
        super().__init__(Generator=_Generator)


class _FakePipeline:
    sampling_rate = 44_100

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return [np.zeros((1, 2, 8), dtype=np.float32)]


def test_diffusers_direct_call_contract_and_native_sampling_rate(monkeypatch) -> None:
    fake_torch = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pipe = _FakePipeline()
    output = DiffusersBackend(pipe, device="cuda:0", dtype="bfloat16").generate_sync(
        caption="caption", lyrics="[Verse]\nwords", duration=10, seed=123
    )
    assert output.sampling_rate == 44_100
    assert output.audio.shape == (1, 2, 8)
    call = pipe.calls[0]
    assert call["prompt"] == "caption"
    assert call["lyrics"] == "[Verse]\nwords"
    assert call["audio_duration"] == 10.0
    assert call["output"] == "audios"
    assert call["output_type"] == "pt"
    assert call["generator"].device == "cuda:0"
    assert call["generator"].seed == 123
