"""Opt-in, pinned community encoders for external-audio Flash experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / ".runtime" / "acemusic-external"
TOKENIZER_REPO = "HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer"
TOKENIZER_REV = "d189e3634208cdcb0cee6cdfbb458543e5130f43"
LATENT_REPO = "HoppouAI/ACE-Music-v1-Flash-Latent-Encoder"
LATENT_REV = "d6ff8ebf313ae48f291c309cd18816bc4b58fd89"
INFERENCE_REPO = "ManyOtherFunctions/Yue2-WannabeTokenizer"
INFERENCE_REV = "093dc3d008601abc2c3ae51eceebf61329805a40"
TOKENIZER_WEIGHT = "flash-audiotok-v1.safetensors"
LATENT_WEIGHT = "flash-latent-translator-v1.safetensors"
VAE_REV = "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a"

INFERENCE_FILES = (
    "README.md", "pyproject.toml",
    "wannabe_tokenizer/__init__.py", "wannabe_tokenizer/audio.py",
    "wannabe_tokenizer/encoder.py", "wannabe_tokenizer/quantizer.py",
    "wannabe_tokenizer/renderer.py", "wannabe_tokenizer/models/__init__.py",
    "wannabe_tokenizer/models/pipeline.py", "wannabe_tokenizer/models/vae.py",
    "wannabe_tokenizer/models/yue2.py",
)
SPECS = {
    "inference": (INFERENCE_REPO, INFERENCE_REV, INFERENCE_FILES),
    "tokenizer": (TOKENIZER_REPO, TOKENIZER_REV,
                  (TOKENIZER_WEIGHT, "README.md", "LICENSE", "NOTICE")),
    "latent": (LATENT_REPO, LATENT_REV,
               (LATENT_WEIGHT, "flash_encode.py", "README.md", "LICENSE", "NOTICE")),
}
WEIGHT_DIGESTS = {
    TOKENIZER_WEIGHT: (1698037984, "7b5db1eab8f9ce013c2a2e3c4ca09b15a4a78aad938dd3b0ddd45ee960b8c113"),
    LATENT_WEIGHT: (171018520, "e18dd5370bfc92211ce5595ed59eeed1f9f2f31bc68db757bd21fff852060866"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_asset_group(group: str, *, hashes: bool = False) -> Path:
    repo, rev, names = SPECS[group]
    directory = ASSETS / group
    receipt = json.loads((directory / "lms-receipt.json").read_text(encoding="utf-8"))
    if receipt.get("repo") != repo or receipt.get("revision") != rev:
        raise ValueError(f"{group}: invalid revision receipt")
    for name in names:
        file = directory / name
        row = receipt["files"][name]
        if not file.is_file() or file.is_symlink() or file.stat().st_size != row["size"]:
            raise ValueError(f"{group}: missing or changed {name}")
        if name in WEIGHT_DIGESTS and (row["size"], row["sha256"]) != WEIGHT_DIGESTS[name]:
            raise ValueError(f"{group}: invalid weight digest {name}")
        if (hashes or not name.endswith(".safetensors")) and sha256(file) != row["sha256"]:
            raise ValueError(f"{group}: digest mismatch {name}")
    return directory


def verify_vae(directory: Path) -> Path:
    """Use the already managed YuE2 VAE; never download/execute arbitrary remote code."""
    directory = directory.resolve(strict=True)
    receipt = json.loads((directory / "lms-receipt.json").read_text(encoding="utf-8"))
    if (receipt.get("repository"), receipt.get("revision")) != ("m-a-p/YuE2-Vae", VAE_REV):
        raise ValueError("YuE2 VAE must match the existing pinned LocalMusicStudio asset")
    for name in ("config.json", "modeling_vae.py", "model.safetensors"):
        row = receipt["files"][name]
        path = directory / name
        if not path.is_file() or path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(f"YuE2 VAE integrity failure: {name}")
    return directory


def install(group: str) -> None:
    from huggingface_hub import hf_hub_download

    repo, rev, names = SPECS[group]
    directory = ASSETS / group
    try:
        verify_asset_group(group, hashes=True)
        print(f"{group}: already verified", flush=True)
        return
    except (OSError, ValueError, KeyError):
        pass
    directory.mkdir(parents=True, exist_ok=True)
    receipt = {"repo": repo, "revision": rev, "files": {}}
    for name in names:
        print(f"{group}: {name}", flush=True)
        path = Path(hf_hub_download(repo_id=repo, filename=name, revision=rev,
                                    local_dir=directory))
        row = {"size": path.stat().st_size, "sha256": sha256(path)}
        if name in WEIGHT_DIGESTS and (row["size"], row["sha256"]) != WEIGHT_DIGESTS[name]:
            raise ValueError(f"Published weight checksum mismatch: {name}")
        receipt["files"][name] = row
    tmp = directory / "lms-receipt.tmp.json"
    tmp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    tmp.replace(directory / "lms-receipt.json")
    verify_asset_group(group)
    print(f"{group}: ready", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "status"))
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    # Keep downloader cache and temporary files in the managed project.
    ASSETS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(ASSETS / "hf-cache"))
    groups = ("inference", "tokenizer") if args.reference_only else tuple(SPECS)
    missing = False
    for group in groups:
        if args.action == "install":
            install(group)
        else:
            try:
                verify_asset_group(group, hashes=args.verify_hashes)
                print(f"{group}: ready")
            except (OSError, ValueError, KeyError) as exc:
                missing = True
                print(f"{group}: not ready ({exc})")
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
