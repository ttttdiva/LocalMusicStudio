
"""Print a safe, non-mutating environment report for MiniMax Music 3.

This command never installs or upgrades PyTorch.  Use it before setup or
before loading the model to see whether the currently selected interpreter
can see a CUDA GPU and whether the configured model path exists.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import default_model_path
from backend.model_snapshot import snapshot_strict_complete

DEFAULT_MODEL_PATH = default_model_path()
EXPECTED_DIFFUSERS_COMMIT = "2da7040be1a2e5f2fcbc8b985083342a308f5a86"

def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

def _model_path() -> Path:
    return Path(os.environ.get("MINIMAX_MODEL_PATH", DEFAULT_MODEL_PATH)).expanduser()

def _torch_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_runtime": None,
        "gpu_count": 0,
        "gpus": [],
        "selected_device": os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
        "bf16_supported": False,
    }
    try:
        import torch  # type: ignore
    except Exception as exc:  # noqa: BLE001 - diagnostics must continue
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    report.update(
        installed=True,
        version=getattr(torch, "__version__", None),
        cuda_available=bool(torch.cuda.is_available()),
        cuda_runtime=getattr(getattr(torch, "version", None), "cuda", None),
    )
    if report["cuda_available"]:
        try:
            report["gpu_count"] = int(torch.cuda.device_count())
            for index in range(report["gpu_count"]):
                props = torch.cuda.get_device_properties(index)
                report["gpus"].append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "total_vram_bytes": int(getattr(props, "total_memory", 0)),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            report["bf16_supported"] = bool(
                getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            )
        except Exception as exc:  # noqa: BLE001
            report["gpu_error"] = f"{type(exc).__name__}: {exc}"
    return report

def _node_report() -> dict[str, Any]:
    result: dict[str, Any] = {"node": None, "npm": None}
    commands = (("node", "node"), ("npm", "npm"))
    if os.name == "nt":
        # npm is commonly installed as npm.cmd; subprocess does not resolve
        # PowerShell's npm.ps1 shim in every interpreter.
        commands = (("node", "node"), ("npm.cmd", "npm"), ("npm", "npm"))
    for command, key in commands:
        if result.get(key) is not None:
            continue
        try:
            completed = subprocess.run(
                [command, "--version"], capture_output=True, text=True, check=False
            )
        except OSError:
            continue
        if completed.returncode == 0:
            result[key] = completed.stdout.strip()
    return result

def build_report() -> dict[str, Any]:
    model = _model_path()
    try:
        free_disk = shutil.disk_usage(model.anchor or ROOT).free
    except OSError:
        free_disk = None
    packages = {
        name: _version(name)
        for name in (
            "torch",
            "diffusers",
            "transformers",
            "accelerate",
            "fastapi",
            "soundfile",
            "huggingface-hub",
        )
    }
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "repository": str(ROOT),
        "packages": packages,
        "torch": _torch_report(),
        "diffusers_expected_commit": EXPECTED_DIFFUSERS_COMMIT,
        "model": {
            "id": "MiniMaxAI/MiniMax-Music3",
            "path": str(model),
            "exists": model.is_dir(),
            "snapshot_complete": snapshot_strict_complete(model) if model.is_dir() else False,
            "hf_cache": os.environ.get("HF_HOME")
            or os.environ.get("HUGGINGFACE_HUB_CACHE"),
        },
        "free_disk_bytes": free_disk,
        "node": _node_report(),
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return non-zero when torch/CUDA/model path is not ready",
    )
    args = parser.parse_args()
    report = build_report()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("MiniMax Music 3 environment (read-only diagnostic)")
        print(f"  Python       : {report['python']} ({report['executable']})")
        print(f"  torch        : {report['packages']['torch'] or 'not installed'}")
        torch = report["torch"]
        print(
            "  CUDA         : "
            + ("available" if torch["cuda_available"] else "unavailable")
            + (f" ({torch['cuda_runtime']})" if torch["cuda_runtime"] else "")
        )
        for gpu in torch["gpus"]:
            gib = gpu["total_vram_bytes"] / (1024**3)
            print(f"  GPU {gpu['index']}        : {gpu['name']} ({gib:.1f} GiB)")
        print(f"  bf16         : {'yes' if torch['bf16_supported'] else 'no'}")
        print(f"  diffusers    : {report['packages']['diffusers'] or 'not installed'}")
        print(f"  model path   : {report['model']['path']}")
        print(f"  model exists : {'yes' if report['model']['exists'] else 'no'}")
        print(f"  snapshot ok  : {'yes' if report['model']['snapshot_complete'] else 'no'}")
        print(f"  node/npm     : {report['node']['node'] or 'not found'} / {report['node']['npm'] or 'not found'}")
        if not torch["installed"]:
            print("  ACTION       : install a compatible CUDA PyTorch wheel explicitly; setup will not choose one.")
        elif not torch["cuda_available"]:
            print("  ACTION       : this interpreter has no usable CUDA. CPU fallback is intentionally disabled.")
        if not report["model"]["exists"]:
            print("  ACTION       : download MiniMaxAI/MiniMax-Music3 or set MINIMAX_MODEL_PATH.")
    if not args.strict:
        return 0
    torch = report["torch"]
    ready = bool(
        torch["installed"]
        and torch["cuda_available"]
        and report["model"]["snapshot_complete"]
    )
    return 0 if ready else 2

if __name__ == "__main__":
    raise SystemExit(main())
