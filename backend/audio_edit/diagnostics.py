"""Read-only probes of the deployment-owned AuK interpreter, never model load."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from .contracts import AUK_REVISION

WORKER_PROBE = r'''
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
    from auk.infer.infer_auk import AukInfer
except Exception as e: out["auk_error"] = str(e)
print(json.dumps(out))
'''


def inspect_python(python: Path) -> dict:
    process = subprocess.run(
        [str(python), "-c", WORKER_PROBE], capture_output=True, text=True,
        encoding="utf-8", timeout=30, check=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return json.loads(process.stdout.strip().splitlines()[-1])


def worker_diagnostics(environment: Path) -> dict:
    python = next((environment / p for p in ("Scripts/python.exe", "bin/python") if (environment / p).is_file()), None)
    if python is None:
        return {"ready": False, "cuda": None, "issues": ["AuK専用Pythonが未配置です。scripts/setup_auk.py で準備してください。"]}
    try:
        report = inspect_python(python)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        return {"ready": False, "cuda": None, "issues": [f"AuK環境の診断に失敗: {exc}"]}
    issues = []
    for name, prefix in (("torch", "2.7."), ("torchaudio", "2.7."), ("torchvision", "0.22."), ("transformers", "4.57.")):
        if not report["packages"].get(name, "").startswith(prefix):
            issues.append(f"{name}: {prefix}x が必要です (現在: {report['packages'].get(name, '未配置')})")
    for name in ("pydantic", "soundfile", "scipy"):
        if name not in report["packages"]:
            issues.append(f"{name} が未配置です")
    if report.get("auk_revision") != AUK_REVISION:
        issues.append("AuKソースが固定revisionと一致しません。セットアップを再実行してください。")
    issues.extend(report[key] for key in ("torch_error", "auk_error") if report.get(key))
    if not report.get("cuda"):
        issues.append("専用workerからCUDAを使用できません。CUDA対応PyTorchとドライバーを確認してください。")
    return {**report, "ready": not issues, "issues": issues}
