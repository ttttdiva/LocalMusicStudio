#!/usr/bin/env python3
"""Prepare/validate an isolated AuK environment without touching other workers.

Run this script with a Python 3.10–3.12 interpreter. PyTorch installation is
explicitly opt-in; an existing torch/torchaudio/torchvision build is never
silently replaced or downgraded. No model weights are downloaded here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
AUK_REVISION = "fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e"
DOCTOR = r'''
import importlib.metadata as m, json, sys
out = {"python": list(sys.version_info[:3]), "executable": sys.executable, "packages": {}}
for name in ("torch", "torchaudio", "torchvision", "auk", "transformers", "pydantic", "soundfile", "scipy"):
    try: out["packages"][name] = m.version(name)
    except m.PackageNotFoundError: pass
try:
    import torch, torchaudio, torchvision
    out["cuda"] = torch.cuda.is_available()
    out["cuda_runtime"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0) if out["cuda"] else None
except Exception as e: out["torch_error"] = str(e)
try:
    info = json.loads(m.distribution("auk").read_text("direct_url.json") or "{}")
    out["auk_revision"] = info.get("vcs_info", {}).get("commit_id")
except (m.PackageNotFoundError, ValueError): pass
print(json.dumps(out))
'''


def python_in(environment: Path) -> Path:
    candidates = (environment / "Scripts" / "python.exe", environment / "bin" / "python")
    return next((p for p in candidates if p.is_file()), candidates[0] if os.name == "nt" else candidates[1])


def inspect(python: Path) -> dict:
    proc = subprocess.run([str(python), "-c", DOCTOR], check=True, text=True, capture_output=True)
    # Import-time messages from third-party libraries must not break the report.
    return json.loads(proc.stdout.strip().splitlines()[-1])


def check_torch(report: dict):
    versions = report["packages"]
    for name, prefix in (("torch", "2.7."), ("torchaudio", "2.7."), ("torchvision", "0.22.")):
        if not versions.get(name, "").startswith(prefix):
            raise RuntimeError(f"{name} must be on {prefix}x in .venv-auk; found {versions.get(name, 'missing')}. Existing packages were not changed.")
    if report.get("torch_error"):
        raise RuntimeError("The torch family does not import together: " + report["torch_error"])
    if not report.get("cuda"):
        raise RuntimeError("CUDA is unavailable in the AuK interpreter. Check its PyTorch wheel, NVIDIA driver and GPU visibility.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Create the dedicated environment only; no pip/network operations")
    parser.add_argument("--check", action="store_true", help="Read-only local environment diagnostics")
    parser.add_argument("--torch-index-url", help="Explicit opt-in for a fresh environment, e.g. the matching official PyTorch CUDA wheel index")
    args = parser.parse_args()
    environment = Path(os.environ.get("AUK_WORKER_ENV", str(ROOT / ".venv-auk"))).expanduser().absolute()
    forbidden = {ROOT.resolve(), *( (ROOT / name).resolve() for name in (".venv", ".venv-minimax", ".venv-acestep", "venv") )}
    if environment.resolve() in forbidden:
        raise RuntimeError("AUK_WORKER_ENV must not reuse the API, MiniMax or ACE-Step environment")
    python = python_in(environment)
    if args.check:
        if not python.is_file():
            raise RuntimeError(f"Dedicated AuK interpreter is missing: {python}")
        report = inspect(python)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        check_torch(report)
        if report.get("auk_revision") != AUK_REVISION:
            raise RuntimeError("AuK source revision is not the pinned integration revision; run setup in its dedicated environment")
        return 0
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError("Run setup_auk.py with Python 3.10–3.12 (for example: py -3.12 scripts/setup_auk.py)")
    if not python.is_file():
        if environment.exists() and any(environment.iterdir()):
            raise RuntimeError("The target directory is not an empty directory or a valid AuK venv; it was not overwritten")
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
        python = python_in(environment)
    if args.prepare_only:
        print(f"Prepared {python}\nInstall the matching CUDA torch 2.7.x, torchaudio 2.7.x and torchvision 0.22.x, then rerun setup.")
        return 0
    report = inspect(python)
    if args.torch_index_url:
        if not re.fullmatch(r"https://download\.pytorch\.org/whl/(cu\d{3}|cpu)/?", args.torch_index_url):
            raise RuntimeError("Use an explicit official https://download.pytorch.org/whl/<build> index")
        if any(name in report["packages"] for name in ("torch", "torchaudio", "torchvision")):
            print("The environment already has PyTorch packages; keeping them unchanged.")
        else:
            subprocess.run([str(python), "-m", "pip", "install", "torch==2.7.1", "torchaudio==2.7.1", "torchvision==0.22.1",
                            "--index-url", args.torch_index_url], check=True)
            report = inspect(python)
    check_torch(report)
    constraints = environment / "lms-torch-constraints.txt"
    constraints.write_text("\n".join(f"{name}=={report['packages'][name]}" for name in ("torch", "torchaudio", "torchvision")) + "\n", encoding="utf-8")
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements-auk-worker.txt"), "-c", str(constraints)], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    after = inspect(python)
    check_torch(after)
    if after.get("auk_revision") != AUK_REVISION:
        raise RuntimeError("Installed AuK source does not match the pinned commit")
    if any(after["packages"][name] != report["packages"][name] for name in ("torch", "torchaudio", "torchvision")):
        raise RuntimeError("PyTorch package identity unexpectedly changed")
    print(json.dumps(after, indent=2, ensure_ascii=False))
    print("AuK worker ready. Download model snapshots with scripts/download_auk.py; API/other worker environments were not touched.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"AuK setup: {exc}", file=sys.stderr)
        raise SystemExit(1)
