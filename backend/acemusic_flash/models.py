"""Offline verification of the ACE Music v1 Flash BF16 model folder.

The manifest below was read from the Hugging Face tree API of
``ACE-Music/ACE-Music-V1-Flash`` at the pinned revision.  Large (LFS) files are
identified by SHA-256, small files by their git blob id, so verification needs
no network access and never downloads anything.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

MODEL_REVISION = "5d871e92f030e22ff9f2f8b1c61c78ffc7de6549"

# path -> (size in bytes, "sha256:<hex>" | "git:<blob sha1>")
MODEL_MANIFEST: dict[str, tuple[int, str]] = {
    'LICENSE': (14145, 'git:4ea9ab62f103705c740649634144bb37dbcfd033'),
    'LICENSE-APACHE-2.0.txt': (11358, 'git:d645695673349e3947e8e5ae42332d0ac3164cd7'),
    'README.md': (11837, 'git:75ef9158c0a537fa534787d4bf27b109991d3180'),
    'config.json': (912, 'git:080f0dcb0d425d9f684c0a64f17580e57b98c758'),
    'decoder/config.json': (144, 'git:b3663dca2e9ad1a70c56600c5ed70e7507fe1fb7'),
    'decoder/weights.safetensors': (724341928, 'sha256:e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77'),
    'dit/config.json': (2580, 'git:4c90aef41a8641daaf941dd71bc6654818bd0d93'),
    'dit/tokenizer/merges.txt': (3353259, 'git:a494e019ca1502219fd0128658b979e5f05ae8e8'),
    'dit/tokenizer/tokenizer.json': (12807982, 'sha256:5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'),
    'dit/tokenizer/tokenizer_config.json': (16709, 'git:fae3ce993e07c092ad024dde45e592379fde91bb'),
    'dit/tokenizer/vocab.json': (6722759, 'git:0aa0ce0658d60ac4a5d609f4eadb0e8e43514176'),
    'dit/weights.safetensors': (5875962576, 'sha256:338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9'),
    'drafter/config.json': (1433, 'git:c9eba0c5d4a2430cc8f1b3f53a4b82423e6f6122'),
    'drafter/model.safetensors': (3112621250, 'sha256:7e7eb20cabb49896bba6128b68b96dc05a51d9af68e14969dcb048421e135ed9'),
    'lm/chat_template.jinja': (7755, 'git:0ef09f214eaa6d9bca297988afc1454b5827b2c7'),
    'lm/config.json': (2671, 'git:4c53a47c4a3270b951241d7ad3791b70264e06bd'),
    'lm/loop/config.json': (105, 'git:d10d3adcb9294f326674211774561e873c45e861'),
    'lm/loop/weights.safetensors': (8397032, 'sha256:c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75'),
    'lm/model.safetensors': (3896914424, 'sha256:f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88'),
    'lm/preprocessor_config.json': (390, 'git:2ea84a437d448ff71b08df68fdd949d5cc4ebb64'),
    'lm/processor_config.json': (1192, 'git:4498e844510b82e4f7ae9cf8490b3058c34e96df'),
    'lm/tokenizer.json': (26084173, 'sha256:180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9'),
    'lm/tokenizer_config.json': (1167, 'git:7e83666efc127b1b3af6a980a0d775562238ebe7'),
}
# The DSpark drafter is optional on NVIDIA (the default vLLM launch runs the
# language model alone); everything else is required by the BF16 launch.
OPTIONAL_PREFIXES = ("drafter/", "LICENSE", "README.md")
MODEL_TOTAL_BYTES = sum(size for size, _ in MODEL_MANIFEST.values())


def _digest(path: Path, kind: str, size: int) -> str:
    if kind == "git":
        digest = hashlib.sha1(f"blob {size}\0".encode())
    else:
        digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_models(root: str | Path, *, hash_files: bool = False, hash_small: bool = True) -> dict[str, Any]:
    """Return a structured completeness report for one model folder.

    Sizes are always checked.  Small git-tracked files are hashed by default
    (cheap); LFS weights are hashed only when ``hash_files`` is true.
    """
    base = Path(root)
    missing: list[str] = []
    wrong_size: list[dict[str, Any]] = []
    wrong_hash: list[str] = []
    present_bytes = 0
    for relative, (size, identity) in MODEL_MANIFEST.items():
        path = base / relative
        if not path.is_file():
            missing.append(relative)
            continue
        actual = path.stat().st_size
        if actual != size:
            wrong_size.append({"path": relative, "expected": size, "actual": actual})
            continue
        present_bytes += size
        kind, expected = identity.split(":", 1)
        if (kind == "git" and hash_small) or (kind == "sha256" and hash_files):
            if _digest(path, kind, size) != expected:
                wrong_hash.append(relative)
    incomplete = base / ".cache" / "huggingface" / "download"
    in_progress = sorted(
        str(item.relative_to(base)) for item in incomplete.rglob("*.incomplete")
    ) if incomplete.is_dir() else []
    required_missing = [item for item in missing if not item.startswith(OPTIONAL_PREFIXES)]
    required_bad = [item for item in [*(entry["path"] for entry in wrong_size), *wrong_hash]
                    if not item.startswith(OPTIONAL_PREFIXES)]
    return {
        "models": str(base),
        "repository": "ACE-Music/ACE-Music-V1-Flash",
        "revision": MODEL_REVISION,
        "complete": not missing and not wrong_size and not wrong_hash,
        "loadable": not required_missing and not required_bad,
        "missing": missing,
        "wrong_size": wrong_size,
        "wrong_hash": wrong_hash,
        "weights_hashed": hash_files,
        "present_bytes": present_bytes,
        "expected_bytes": MODEL_TOTAL_BYTES,
        "downloads_in_progress": in_progress,
    }


__all__ = ["MODEL_REVISION", "MODEL_MANIFEST", "MODEL_TOTAL_BYTES", "verify_models"]
