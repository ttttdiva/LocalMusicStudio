"""Code-owned local YuE2 / SheetSage2 catalog entries."""
import os
from pathlib import Path
from ..config import repo_root
from ..composition.contracts import REVISIONS, YueTask, TranscribeTask
from ..engine_contracts import EngineDefinition, TaskDefinition, ModelInstallation, ModelIdentity, RuntimeProfile, RuntimeCapabilities
from ..engine_registry import EngineRegistration, TaskRegistration
from ..composition.runtime_paths import worker_environment
from .auk import _isolated_only

def models_root():
    default = repo_root() / "models"
    return Path(os.getenv("YUE2_MODELS_DIR", str(default)))

def build_yue_registrations():
    result = []
    for engine, label, model_name, component, task_id, task_model in (
        ("yue2", "YuE2 · 楽譜から作曲", "YuE2-3B", "YuE2-Vae", "yue2.generate", YueTask),
        ("sheetsage2", "SheetSage2 · 参照音楽の採譜", "SheetSage2", "MERT-v2-FullSong", "sheetsage2.transcribe", TranscribeTask),
    ):
        task = TaskDefinition(id=task_id, display_name=label)
        cap = RuntimeCapabilities(max_concurrency=1, streaming=False, interruptible=engine == "yue2", requires_explicit_load=True,
            device_families=["cuda"], output_media_types=["audio/wav", "application/json", "text/vnd.abc"])
        installations = tuple(ModelInstallation(id=f"{engine}.{role}", engine_id=engine, source="local",
            location=str(models_root() / name), identity=ModelIdentity(model_id=f"m-a-p/{name}", pinned_revision=REVISIONS[name]),
            is_default=role == "main") for role, name in (("main", model_name), ("component", component)))
        profile = RuntimeProfile(id=f"{engine}.cuda", engine_id=engine, adapter_id=f"{engine}.native", runtime_kind=engine,
            device_family="cuda", device="cuda:0", dtype="bfloat16" if engine == "yue2" else "float32",
            memory_mode="full", execution_mode="subprocess", environment=str(worker_environment(engine, repo_root())),
            resource_class="gpu", exclusive_device=True, is_default=True,
            capabilities={**cap.model_dump(), "supports_terminate": True, "multi_artifact": True, "tasks": [task_id]})
        result.append(EngineRegistration(definition=EngineDefinition(id=engine, display_name=label, tasks=[task]),
            installation=installations[0], installations=installations, runtime_profile=profile, capabilities=cap,
            task_model=task_model, tasks=(TaskRegistration(definition=task, task_model=task_model),),
            compatibility_mapper=_isolated_only, runtime_binder=_isolated_only,
            component_installation_ids={"vae" if engine == "yue2" else "backbone": f"{engine}.component"}))
    return result
