"""Lightweight MiniMax Music 3 snapshot validation (no torch import)."""

from __future__ import annotations

import json
from pathlib import Path

# Files expected in a completed Direct-Diffusers snapshot.  Used for strict
# checks (download script, environment diagnostics) in addition to the dynamic
# modular index validation below.
REQUIRED_FILES = (
    "LICENSE",
    "config.json",
    "modular_model_index.json",
    "condition_encoder/config.json",
    "condition_encoder/diffusion_pytorch_model.safetensors",
    "language_model/config.json",
    "language_model/generation_config.json",
    "language_model/model.safetensors.index.json",
    "language_model/model-00001-of-00004.safetensors",
    "language_model/model-00002-of-00004.safetensors",
    "language_model/model-00003-of-00004.safetensors",
    "language_model/model-00004-of-00004.safetensors",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "rvq_depth_decoder/config.json",
    "rvq_depth_decoder/diffusion_pytorch_model.safetensors",
    "scheduler/scheduler_config.json",
    "vocoder/config.json",
    "vocoder/diffusion_pytorch_model.safetensors",
)

REQUIRED_COMPONENTS = (
    "condition_encoder",
    "language_model",
    "rvq_depth_decoder",
    "scheduler",
    "tokenizer",
    "transformer",
    "vocoder",
)

ROOT_PATTERNS = ("LICENSE", "README.md", "config.json", "modular_model_index.json")
DIRECT_DIFFUSERS_PATTERNS = ROOT_PATTERNS + tuple(f"{directory}/**" for directory in REQUIRED_COMPONENTS)


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def missing_required_files(path: str | Path) -> list[str]:
    """Return missing or zero-byte entries from the pinned REQUIRED_FILES list."""

    root = Path(path).expanduser()
    return [relative for relative in REQUIRED_FILES if not _nonempty_file(root / relative)]


def invalid_json_files(path: str | Path) -> list[str]:
    """Return REQUIRED_FILES JSON paths that exist but cannot be parsed."""

    root = Path(path).expanduser()
    invalid: list[str] = []
    for relative in REQUIRED_FILES:
        if not relative.endswith(".json"):
            continue
        candidate = root / relative
        if not _nonempty_file(candidate):
            continue
        try:
            json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            invalid.append(relative)
    return invalid


def missing_snapshot_components(path: str | Path) -> list[str]:
    """Return missing MiniMax Music 3 snapshot artifacts for a local directory.

    ModularPipeline snapshots use ``modular_model_index.json`` rather than the
    classic Diffusers ``model_index.json``.  The model index names seven
    components; each component needs its config and a real payload (scheduler/
    tokenizer use their config/vocabulary payloads).
    """

    candidate = Path(path).expanduser()
    if not candidate.is_dir():
        return ["model directory"]
    index = candidate / "modular_model_index.json"
    try:
        index_valid_file = index.is_file() and index.stat().st_size > 0
    except OSError:
        index_valid_file = False
    if not index_valid_file:
        return ["modular_model_index.json"]
    try:
        index_data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ["valid modular_model_index.json"]
    if not isinstance(index_data, dict):
        return ["valid modular_model_index.json"]

    missing: list[str] = []
    for component in REQUIRED_COMPONENTS:
        component_dir = candidate / component
        if not component_dir.is_dir():
            missing.append(f"{component}/")
            continue
        try:
            files = {item.name for item in component_dir.iterdir() if item.is_file()}
        except OSError:
            missing.append(f"{component}/*")
            continue

        def nonempty(name: str) -> bool:
            try:
                candidate_file = (component_dir / name).resolve()
                candidate_file.relative_to(component_dir.resolve())
                return candidate_file.is_file() and candidate_file.stat().st_size > 0
            except ValueError:
                return False
            except OSError:
                return False

        if not files:
            missing.append(f"{component}/*")
            continue
        if component not in index_data:
            missing.append(f"index:{component}")
            continue
        if component == "scheduler":
            if not any(name in files and nonempty(name) for name in ("scheduler_config.json", "config.json")):
                missing.append(f"{component}/scheduler_config.json")
        elif component == "tokenizer":
            if "tokenizer_config.json" not in files or not nonempty("tokenizer_config.json"):
                missing.append(f"{component}/tokenizer_config.json")
            tokenizer_payloads = {"tokenizer.json", "vocab.json", "spiece.model"}
            if not any(name in files and nonempty(name) for name in tokenizer_payloads):
                missing.append(f"{component}/tokenizer.json")
        else:
            if "config.json" not in files or not nonempty("config.json"):
                missing.append(f"{component}/config.json")
            payload = any(
                name.endswith((".safetensors", ".bin", ".pt", ".pth")) and nonempty(name)
                for name in files
            )
            index_names = [name for name in files if name.endswith(".index.json")]
            if index_names:
                payload = False
                for index_name in index_names:
                    try:
                        index_payload = json.loads((component_dir / index_name).read_text(encoding="utf-8"))
                        shard_names = set((index_payload.get("weight_map") or {}).values())
                        if shard_names and all(nonempty(shard) for shard in shard_names):
                            payload = True
                            break
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                        continue
            if not payload:
                missing.append(f"{component}/weights")
    return missing


def snapshot_complete(path: str | Path) -> bool:
    """Return whether the local snapshot passes dynamic component validation."""

    return not missing_snapshot_components(path)


def snapshot_strict_complete(path: str | Path) -> bool:
    """Return whether the snapshot passes both dynamic and pinned-file checks."""

    root = Path(path).expanduser()
    return (
        snapshot_complete(root)
        and not missing_required_files(root)
        and not invalid_json_files(root)
    )


__all__ = [
    "REQUIRED_FILES",
    "REQUIRED_COMPONENTS",
    "missing_required_files",
    "invalid_json_files",
    "missing_snapshot_components",
    "snapshot_complete",
    "snapshot_strict_complete",
]
