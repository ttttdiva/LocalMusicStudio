from __future__ import annotations

import asyncio
import json
import sys
import threading
import types

import pytest
from backend.model_manager import ModelManager
from backend.errors import CorruptModelError, IncompatibleDiffusersError, ModelLoadError, ModelReloadRequiredError
from backend.schemas import MemoryMode, ModelState


class _Pipeline:
    sampling_rate = 44_100


def test_model_manager_mock_lifecycle_no_reload_and_cleanup(tmp_path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    index = {
        "condition_encoder": [],
        "language_model": [],
        "rvq_depth_decoder": [],
        "scheduler": [],
        "tokenizer": [],
        "transformer": [],
        "vocoder": [],
    }
    (model_dir / "modular_model_index.json").write_text(json.dumps(index), encoding="utf-8")
    for component in index:
        component_dir = model_dir / component
        component_dir.mkdir()
        if component == "scheduler":
            (component_dir / "scheduler_config.json").write_text("{}", encoding="utf-8")
        elif component == "tokenizer":
            (component_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (component_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        else:
            (component_dir / "config.json").write_text("{}", encoding="utf-8")
            (component_dir / "weights.safetensors").write_bytes(b"mock")
    calls: list[str] = []

    def factory(model_ref):
        calls.append(model_ref)
        return _Pipeline()

    manager = ModelManager(model_path=model_dir, pipeline_factory=factory, memory_mode=MemoryMode.FULL)
    first = manager._load_sync(require_cuda=False, local_path=model_dir, memory_mode=MemoryMode.FULL)
    second = manager._load_sync(require_cuda=False)
    assert first["state"] == ModelState.READY.value
    assert second["state"] == ModelState.READY.value
    assert calls == [str(model_dir.resolve())]
    # The same effective configuration is idempotent; a different model
    # configuration must not silently replace a live pipeline.
    manager._load_sync(require_cuda=False, model_id=manager.model_id, local_path=model_dir, memory_mode=MemoryMode.FULL)
    with pytest.raises(ModelReloadRequiredError) as raised:
        manager._load_sync(require_cuda=False, model_id="another/model")
    assert raised.value.status_code == 409
    assert raised.value.details["action"] == "unload_then_load"
    assert calls == [str(model_dir.resolve())]

    collected = []
    monkeypatch.setattr("backend.model_manager.gc.collect", lambda: collected.append(True))
    status = manager.unload_sync()
    assert status["state"] == ModelState.DOWNLOADED.value
    assert manager.pipe is None
    assert manager.backend is None
    assert collected == [True]


def test_incomplete_local_directory_is_not_marked_downloaded(tmp_path) -> None:
    model_dir = tmp_path / "partial"
    model_dir.mkdir()
    manager = ModelManager(model_path=model_dir, pipeline_factory=lambda _: _Pipeline())
    assert manager.state is ModelState.NOT_DOWNLOADED


def test_modular_snapshot_missing_component_is_not_downloaded_and_load_fails(tmp_path) -> None:
    model_dir = tmp_path / "partial"
    model_dir.mkdir()
    (model_dir / "modular_model_index.json").write_text('{"condition_encoder": []}', encoding="utf-8")
    (model_dir / "condition_encoder").mkdir()
    manager = ModelManager(model_path=model_dir, pipeline_factory=lambda _: _Pipeline())
    assert manager.state is ModelState.NOT_DOWNLOADED
    try:
        manager._load_sync(require_cuda=False, local_path=model_dir)
    except Exception as exc:
        assert "incomplete" in str(exc).lower()
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("partial snapshot unexpectedly loaded")


def test_zero_byte_component_weight_is_incomplete(tmp_path) -> None:
    model_dir = tmp_path / "zero-weight"
    model_dir.mkdir()
    components = {
        "condition_encoder": [],
        "language_model": [],
        "rvq_depth_decoder": [],
        "scheduler": [],
        "tokenizer": [],
        "transformer": [],
        "vocoder": [],
    }
    (model_dir / "modular_model_index.json").write_text(json.dumps(components), encoding="utf-8")
    for component in components:
        directory = model_dir / component
        directory.mkdir()
        if component == "scheduler":
            (directory / "scheduler_config.json").write_text("{}", encoding="utf-8")
        elif component == "tokenizer":
            (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
        else:
            (directory / "config.json").write_text("{}", encoding="utf-8")
            (directory / "weights.safetensors").write_bytes(b"" if component == "transformer" else b"mock")
    assert "transformer/weights" in ModelManager.missing_local_components(model_dir)


def test_diffusion_component_index_requires_every_shard(tmp_path) -> None:
    model_dir = tmp_path / "partial-shards"
    model_dir.mkdir()
    import json

    components = {
        "condition_encoder": [],
        "language_model": [],
        "rvq_depth_decoder": [],
        "scheduler": [],
        "tokenizer": [],
        "transformer": [],
        "vocoder": [],
    }
    (model_dir / "modular_model_index.json").write_text(json.dumps(components), encoding="utf-8")
    for component in components:
        directory = model_dir / component
        directory.mkdir()
        if component == "scheduler":
            (directory / "scheduler_config.json").write_text("{}", encoding="utf-8")
        elif component == "tokenizer":
            (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
        else:
            (directory / "config.json").write_text("{}", encoding="utf-8")
            if component == "transformer":
                (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"a": "shard-1.safetensors", "b": "shard-2.safetensors"}}),
                    encoding="utf-8",
                )
                (directory / "shard-1.safetensors").write_bytes(b"mock")
            else:
                (directory / "weights.safetensors").write_bytes(b"mock")
    manager = ModelManager(model_path=model_dir, pipeline_factory=lambda _: _Pipeline())
    assert "transformer/weights" in manager.missing_local_components(model_dir)
    (model_dir / "transformer" / "shard-2.safetensors").write_bytes(b"mock")
    assert manager.local_model_complete(model_dir)
    (model_dir / "transformer" / "shard-2.safetensors").write_bytes(b"")
    assert "transformer/weights" in manager.missing_local_components(model_dir)
    (model_dir / "transformer" / "shard-2.safetensors").write_bytes(b"mock")
    assert manager.local_model_complete(model_dir)


def test_malformed_modular_index_is_incomplete(tmp_path) -> None:
    model_dir = tmp_path / "malformed"
    model_dir.mkdir()
    (model_dir / "modular_model_index.json").write_text("null", encoding="utf-8")
    assert ModelManager.missing_local_components(model_dir) == ["valid modular_model_index.json"]


def test_status_is_visible_during_blocking_load() -> None:
    started = threading.Event()
    release = threading.Event()

    def factory(_ref):
        started.set()
        assert release.wait(timeout=5)
        return _Pipeline()

    manager = ModelManager(model_path="missing", pipeline_factory=factory)
    result: list[dict] = []
    thread = threading.Thread(target=lambda: result.append(manager._load_sync(require_cuda=False)), daemon=True)
    thread.start()
    assert started.wait(timeout=2)
    assert manager.status()["state"] == ModelState.LOADING.value
    with pytest.raises(ModelLoadError):
        manager._load_sync(require_cuda=False)
    release.set()
    thread.join(timeout=5)
    assert result and result[0]["state"] == ModelState.READY.value


def test_status_is_visible_during_blocking_unload(monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()
    manager = ModelManager(model_path="missing", pipeline_factory=lambda _: _Pipeline())
    manager.pipe = _Pipeline()
    manager.backend = object()
    manager.state = ModelState.READY

    def blocking_collect():
        started.set()
        assert release.wait(timeout=5)
        return 0

    monkeypatch.setattr("backend.model_manager.gc.collect", blocking_collect)
    result: list[dict] = []
    thread = threading.Thread(target=lambda: result.append(manager.unload_sync()), daemon=True)
    thread.start()
    assert started.wait(timeout=2)
    assert manager.status()["state"] == ModelState.UNLOADING.value
    with pytest.raises(ModelLoadError):
        manager.unload_sync()
    release.set()
    thread.join(timeout=5)
    assert result and result[0]["state"] == ModelState.NOT_DOWNLOADED.value


def test_offload_modes_fail_loudly_when_diffusers_support_is_missing(monkeypatch) -> None:
    class Pipeline:
        def load_components(self, **kwargs):
            pass

    class ModularPipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return Pipeline()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ModularPipeline = ModularPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    manager = ModelManager(model_path="missing", memory_mode="cpu_offload")
    with pytest.raises(IncompatibleDiffusersError):
        manager._load_sync(require_cuda=False, memory_mode="cpu_offload")


def test_hub_load_pins_model_revision_for_pipeline_and_components(monkeypatch) -> None:
    from backend.config import MODEL_REVISION

    class Pipeline:
        sampling_rate = 44_100

        def __init__(self):
            self.load_kwargs = None
            for component in (
                "condition_encoder",
                "language_model",
                "rvq_depth_decoder",
                "scheduler",
                "tokenizer",
                "transformer",
                "vocoder",
            ):
                setattr(self, component, object())

        def load_components(self, **kwargs):
            self.load_kwargs = kwargs

        def to(self, _device):
            return self

    class ModularPipeline:
        calls = []
        pipe = Pipeline()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            cls.calls.append((args, kwargs))
            return cls.pipe

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ModularPipeline = ModularPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    # This tests revision forwarding through a fake pipeline, not local ML
    # package availability. Supply its dtype constants on CPU-only CI too.
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        bfloat16=object(), float16=object(), cuda=types.SimpleNamespace(is_available=lambda: False),
    ))
    manager = ModelManager(model_path="missing", memory_mode=MemoryMode.FULL)
    status = manager._load_sync(require_cuda=False, memory_mode=MemoryMode.FULL)
    assert ModularPipeline.calls[0][1]["revision"] == MODEL_REVISION
    assert ModularPipeline.pipe.load_kwargs["revision"] == MODEL_REVISION
    assert status["model_revision"] == MODEL_REVISION


def test_refresh_installation_identity_preserves_loaded_hub_observation() -> None:
    from backend.config import MODEL_REVISION

    manager = ModelManager(model_path="missing", model_source="hub")
    manager.pipe = _Pipeline()
    manager.model_observed_revision = MODEL_REVISION

    assert manager.refresh_installation_identity() == MODEL_REVISION
    assert manager.model_observed_revision == MODEL_REVISION


def test_failed_hub_target_load_clears_stale_observed_revision() -> None:
    from backend.config import MODEL_REVISION

    def failing_factory(_ref):
        raise RuntimeError("target load failed")

    manager = ModelManager(
        model_path="missing",
        model_source="hub",
        pipeline_factory=failing_factory,
    )
    manager.pipe = _Pipeline()
    manager.model_observed_revision = MODEL_REVISION
    manager.state = ModelState.READY
    manager.unload_sync()
    assert manager.model_observed_revision == MODEL_REVISION

    with pytest.raises(ModelLoadError):
        manager._load_sync(require_cuda=False)

    assert manager.state is ModelState.ERROR
    assert manager.model_observed_revision is None


def test_load_components_partial_return_never_publishes_ready(monkeypatch) -> None:
    moved: list[str] = []
    class Pipeline:
        sampling_rate = 44_100

        def __init__(self):
            # Deliberately omit vocoder; upstream may swallow its load error.
            for component in (
                "condition_encoder",
                "language_model",
                "rvq_depth_decoder",
                "scheduler",
                "tokenizer",
                "transformer",
            ):
                setattr(self, component, object())

        def load_components(self, **kwargs):
            return None

        def to(self, _device):
            moved.append(_device)
            return self

    class ModularPipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return Pipeline()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ModularPipeline = ModularPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16=object()))
    manager = ModelManager(model_path="missing", memory_mode=MemoryMode.FULL)
    with pytest.raises(CorruptModelError) as raised:
        manager._load_sync(require_cuda=False, memory_mode=MemoryMode.FULL)
    assert raised.value.details["missing_components"] == ["vocoder"]
    assert manager.state is ModelState.ERROR
    assert manager.pipe is None
    assert moved == ["cpu"]


def test_requested_memory_mode_is_preserved_separately_from_effective_mode() -> None:
    manager = ModelManager(model_path="missing", pipeline_factory=lambda _: _Pipeline(), memory_mode=MemoryMode.AUTO)
    status = manager._load_sync(require_cuda=False, memory_mode=MemoryMode.AGGRESSIVE)
    assert status["requested_memory_mode"] == MemoryMode.AGGRESSIVE.value
    assert manager.status()["requested_memory_mode"] == MemoryMode.AGGRESSIVE.value
    manager.unload_sync()
    assert manager.status()["requested_memory_mode"] == MemoryMode.AGGRESSIVE.value


def test_load_explicit_selected_device_is_used_for_preflight_offload_and_backend(monkeypatch) -> None:
    selected: list[str] = []

    class _Cuda:
        def is_available(self):
            return True

        def device_count(self):
            return 2

        def get_device_name(self, index):
            return f"GPU {index}"

        def get_device_properties(self, index):
            return types.SimpleNamespace(total_memory=24 * 1024**3)

        def mem_get_info(self, index):
            return (20 * 1024**3, 24 * 1024**3)

        def is_bf16_supported(self):
            return True

        def device(self, index):
            class _Context:
                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    return False

            return _Context()

    class _Torch:
        bfloat16 = object()
        float16 = object()
        version = types.SimpleNamespace(cuda="12.4")
        __version__ = "mock"
        cuda = _Cuda()

        @staticmethod
        def device(value):
            return types.SimpleNamespace(index=int(str(value).rsplit(":", 1)[-1]))

    class _ComponentsManager:
        def enable_auto_cpu_offload(self, *, device):
            selected.append(str(device))

    class _Pipeline:
        sampling_rate = 44_100

        def __init__(self):
            for component in (
                "condition_encoder",
                "language_model",
                "rvq_depth_decoder",
                "scheduler",
                "tokenizer",
                "transformer",
                "vocoder",
            ):
                setattr(self, component, object())

        def load_components(self, **kwargs):
            self.load_kwargs = kwargs

    class _ModularPipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return _Pipeline()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ModularPipeline = _ModularPipeline
    fake_diffusers.ComponentsManager = _ComponentsManager
    monkeypatch.setitem(sys.modules, "torch", _Torch())
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    manager = ModelManager(model_path="missing", memory_mode=MemoryMode.CPU_OFFLOAD)
    status = manager._load_sync(
        require_cuda=True,
        device="cuda:1",
        memory_mode=MemoryMode.CPU_OFFLOAD,
    )
    assert status["device"] == "cuda:1"
    assert manager.backend is not None and manager.backend.device == "cuda:1"
    assert selected == ["cuda:1"]


def test_load_and_second_generate_are_rejected_while_generation_is_active() -> None:
    started = threading.Event()
    release = threading.Event()

    class BlockingBackend:
        def generate_sync(self, **kwargs):
            started.set()
            release.wait(timeout=5)
            return None

        def status(self):
            return {"loaded": True}

    manager = ModelManager(model_path="missing")
    manager.pipe = object()
    manager.backend = BlockingBackend()
    manager.state = ModelState.READY
    thread = threading.Thread(
        target=lambda: manager.generate_sync(caption="c", lyrics="l", duration=10, seed=1),
        daemon=True,
    )
    thread.start()
    assert started.wait(timeout=2)
    with pytest.raises(ModelLoadError):
        manager._load_sync(require_cuda=False)
    with pytest.raises(ModelLoadError):
        manager.generate_sync(caption="c", lyrics="l", duration=10, seed=2)
    release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert manager.state is ModelState.READY


def test_cuda_preflight_probes_bf16_on_selected_device_without_positional_index(monkeypatch) -> None:
    calls: list[tuple[int, bool]] = []

    class _Device:
        def __init__(self, value: str):
            self.index = int(value.rsplit(":", 1)[-1]) if ":" in value else 0

    class _CudaDeviceContext:
        def __init__(self, cuda, index):
            self.cuda = cuda
            self.index = index
            self.previous = cuda.current

        def __enter__(self):
            self.cuda.current = self.index

        def __exit__(self, *_exc):
            self.cuda.current = self.previous

    class _Properties:
        total_memory = 24 * 1024**3

    class _Cuda:
        current = 0

        def is_available(self):
            return True

        def device_count(self):
            return 2

        def get_device_name(self, index):
            return f"Mock GPU {index}"

        def get_device_properties(self, index):
            return _Properties()

        def mem_get_info(self, index):
            return (20 * 1024**3, 24 * 1024**3)

        # Current Torch exposes only including_emulation positionally; selected
        # device must be supplied through context, not checker(index).
        def is_bf16_supported(self, including_emulation=True):
            calls.append((self.current, bool(including_emulation)))
            return self.current == 1

        def device(self, index):
            return _CudaDeviceContext(self, index)

    fake_torch = types.SimpleNamespace(
        __version__="mock",
        version=types.SimpleNamespace(cuda="12.4"),
        cuda=_Cuda(),
        device=_Device,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    preflight = ModelManager.cuda_preflight("cuda:1")
    assert preflight["gpu_name"] == "Mock GPU 1"
    assert preflight["bf16_available"] is True
    assert calls == [(1, True)]



def test_model_manager_singleton_reload_not_implicit() -> None:
    # The manager's `generate_sync` deliberately requires a loaded pipeline;
    # this protects against hidden per-job model reloads.
    manager = ModelManager(model_path="missing", pipeline_factory=lambda _: _Pipeline())
    try:
        manager.generate_sync(caption="c", lyrics="l", duration=10, seed=1)
    except Exception as exc:
        assert "not ready" in str(exc).lower()
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("generation unexpectedly reloaded an unloaded model")


def test_manager_rejects_cpu_device_and_out_of_range_cuda(monkeypatch) -> None:
    with pytest.raises(Exception):
        ModelManager(device="cpu")
    with pytest.raises(Exception):
        ModelManager(model_path="missing")._load_sync(require_cuda=False, device="cuda:999")


def test_unloaded_direct_manager_reports_pinned_model_revision() -> None:
    from backend.config import MODEL_REVISION

    manager = ModelManager(model_path="missing")
    assert manager.status()["model_revision"] == MODEL_REVISION


def test_unload_cleanup_error_is_not_success(monkeypatch) -> None:
    manager = ModelManager(model_path="missing", pipeline_factory=lambda _: _Pipeline())
    manager.pipe = _Pipeline()
    manager.backend = object()
    manager.state = ModelState.READY

    def fail_collect():
        raise RuntimeError("gc failed")

    monkeypatch.setattr("backend.model_manager.gc.collect", fail_collect)
    with pytest.raises(ModelLoadError):
        manager.unload_sync()
    assert manager.state is ModelState.ERROR
