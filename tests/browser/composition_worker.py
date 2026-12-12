"""Synthetic inference for the browser acceptance test's real worker protocol."""
import sys
import time
from types import SimpleNamespace

from backend.workers.yue2_worker import YueWorker


class FixturePipeline:
    def __call__(self, *, style, abc, cancelled, **kwargs):
        import numpy as np

        if style == "Fixture error":
            raise ValueError("Fixture synthesis failed")
        if style == "Fixture cancellation":
            deadline = time.monotonic() + 10
            while not cancelled() and time.monotonic() < deadline:
                time.sleep(.02)
        rate = 8000
        tone = (.2 * np.sin(np.arange(rate) * 2 * np.pi * 220 / rate)).astype("float32")
        return SimpleNamespace(audio=np.column_stack((tone, tone)), sample_rate=rate, abc=abc,
                               truncated={}, config={}, weights={}, timing={}, request_identity="fixture")

    def transcribe(self, audio, *, sampling_rate, melody_only):
        return {"abc": "X:1\nQ:1/4=120\nK:C\nC G\n", "midi": b"fixture"}

    def close(self):
        pass


class FixtureWorker(YueWorker):
    def identity(self):
        model = self.installation.get("identity") or {}
        return {
            "worker_kind": self.engine_id,
            "protocol_version": 1,
            "runtime_package": "fixture",
            "runtime_version": "fixture-1",
            "model_id": model.get("model_id"),
            "model_pinned_revision": model.get("pinned_revision"),
            "model_observed_revision": model.get("pinned_revision"),
            "component_models": {
                role: {**item.get("identity", {}), "observed_revision": item.get("identity", {}).get("pinned_revision")}
                for role, item in self.components.items()
            },
        }

    def load(self, payload):
        # Load the numerical/audio DLLs on the protocol thread on Windows.
        import numpy  # noqa: F401
        import soundfile  # noqa: F401

        if self.engine_id == "sheetsage2":
            tracks = [
                SimpleNamespace(name="Vocal 1", notes=[SimpleNamespace(pitch=60, start=0.0, end=.5)]),
                SimpleNamespace(name="Vocal 2", notes=[SimpleNamespace(pitch=64, start=0.0, end=.5)]),
                SimpleNamespace(name="Ins", notes=[SimpleNamespace(pitch=67, start=.5, end=1.0)]),
            ]
            sys.modules["pretty_midi"] = SimpleNamespace(
                PrettyMIDI=lambda _: SimpleNamespace(instruments=tracks)
            )
        self.installation = dict(payload["installation"])
        self.components = dict(payload.get("components") or {})
        profile = payload["runtime_profile"]
        self.device, self.dtype = profile["device"], profile["dtype"]
        self.engine = FixturePipeline()
        self.loaded = True


if __name__ == "__main__":
    raise SystemExit(FixtureWorker().run())
