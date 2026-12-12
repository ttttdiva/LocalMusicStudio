#!/usr/bin/env python3
"""Install the official ACE Music v1 Flash runtime and verify its model folder.

The official ``acemusic`` Windows program (pinned release, SHA-256 checked) is
placed in ``.runtime/acemusic/bin``.  ``acemusic setup`` then prepares the
official uv-managed Python 3.13 + CUDA/vLLM environment inside
``.runtime/acemusic/runtime`` (``ACEMUSIC_RUNTIME_DIR``).  Settings and service
state stay in ``.runtime/acemusic/config`` (``XDG_CONFIG_HOME``).  No global
PATH, profile or user configuration is changed and no model is downloaded by
this script; ``--verify-models`` only reads the existing model folder.

    .venv\\Scripts\\python.exe scripts\\setup_acemusic.py            # install / repair
    .venv\\Scripts\\python.exe scripts\\setup_acemusic.py --verify-models [--sha256]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.acemusic_flash import paths as flash  # noqa: E402
from backend.acemusic_flash.models import verify_models  # noqa: E402

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install_program(runtime: flash.RuntimePaths) -> Path:
    runtime.downloads_dir.mkdir(parents=True, exist_ok=True)
    archive = runtime.downloads_dir / f"{flash.RUNTIME_TAG}-{flash.RUNTIME_ARCHIVE}"
    if not archive.is_file() or _sha256(archive) != flash.RUNTIME_ARCHIVE_SHA256:
        partial = archive.with_suffix(".part")
        print(f"Downloading {flash.RUNTIME_ARCHIVE_URL}", flush=True)
        with urllib.request.urlopen(flash.RUNTIME_ARCHIVE_URL, timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        observed = _sha256(partial)
        if observed != flash.RUNTIME_ARCHIVE_SHA256:
            partial.unlink(missing_ok=True)
            raise SystemExit(f"Archive checksum mismatch: {observed}")
        partial.replace(archive)
    with zipfile.ZipFile(archive) as bundle:
        members = [item for item in bundle.infolist() if Path(item.filename).name.lower() == "acemusic.exe"]
        if len(members) != 1:
            raise SystemExit(f"Unexpected archive layout: {[item.filename for item in bundle.infolist()]}")
        runtime.bin_dir.mkdir(parents=True, exist_ok=True)
        staged = runtime.bin_dir / "acemusic.exe.new"
        with bundle.open(members[0]) as source, staged.open("wb") as target:
            shutil.copyfileobj(source, target)
    staged.replace(runtime.executable)
    version = subprocess.run([str(runtime.executable), "--version"], capture_output=True, text=True,
                             timeout=60, creationflags=NO_WINDOW, env=flash.service_environment(runtime))
    text = (version.stdout or version.stderr).strip()
    if version.returncode != 0 or flash.RUNTIME_VERSION not in text:
        raise SystemExit(f"Installed program did not report {flash.RUNTIME_VERSION}: {text}")
    print(f"Installed {runtime.executable} ({text})", flush=True)
    return archive


def prepare_environment(runtime: flash.RuntimePaths) -> dict:
    runtime.logs_dir.mkdir(parents=True, exist_ok=True)
    runtime.config_home.mkdir(parents=True, exist_ok=True)
    log = runtime.logs_dir / "setup.log"
    print(f"Running official 'acemusic setup' (log: {log}); the first run downloads Python and CUDA wheels.", flush=True)
    with log.open("ab") as handle:
        result = subprocess.run([str(runtime.executable), "setup", "--json"], stdout=subprocess.PIPE,
                                stderr=handle, creationflags=NO_WINDOW, env=flash.service_environment(runtime))
    output = result.stdout.decode("utf-8", "replace").strip()
    if result.returncode != 0:
        raise SystemExit(f"acemusic setup failed ({result.returncode}); see {log}\n{output}")
    try:
        payload = json.loads(output.splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise SystemExit(f"acemusic setup returned unexpected output: {output}") from exc
    if not payload.get("ready"):
        raise SystemExit(f"acemusic setup did not report ready: {payload}")
    print(f"Runtime ready: {payload.get('python')}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-models", action="store_true", help="only verify the model folder")
    parser.add_argument("--sha256", action="store_true", help="also hash every large file against the Hub listing")
    parser.add_argument("--models", type=Path, default=None, help="model folder (default: ACEMUSIC_FLASH_MODELS_DIR or the code-owned path)")
    args = parser.parse_args(argv)
    models = args.models or flash.models_dir()
    if args.verify_models:
        report = verify_models(models, hash_files=args.sha256)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["complete"] else 1
    if os.name != "nt":
        raise SystemExit("This installer targets the official Windows x64 release; follow docs/INSTALL.md upstream elsewhere.")
    runtime = flash.runtime_paths()
    archive = install_program(runtime)
    setup = prepare_environment(runtime)
    receipt = {
        "program_version": flash.RUNTIME_VERSION,
        "archive": archive.name,
        "archive_sha256": flash.RUNTIME_ARCHIVE_SHA256,
        "python": setup.get("python"),
        "runtime_dir": str(runtime.runtime_dir),
        "config_home": str(runtime.config_home),
    }
    runtime.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
