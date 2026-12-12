"""Explicit hardware fixtures for tests whose model implementations are fakes."""
import pytest


@pytest.fixture
def mock_gpu_probe(monkeypatch):
    # Opt-in only. GPU failure/availability tests keep their production probe
    # and rejection checks; fake-generation tests must not require nvidia-smi.
    monkeypatch.setattr('backend.resource_scheduler.NvidiaGPUProbe.probe', lambda self, index: {
        'index': index, 'name': 'Unit test GPU', 'total_vram_gb': 48, 'free_vram_gb': 40,
    })
