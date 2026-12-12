#!/usr/bin/env python3
"""Start, inspect or stop the 74-managed official ACE Music service.

Use this when you want the official ACE Music web page without generating
from 74.  It uses the same isolated runtime (``.runtime/acemusic``), the same
BF16 model folder and the same song library as 74, so the models are never
loaded twice: when 74 later renders with Flash it reuses this service, and
74's Unload stops it.

    .venv\\Scripts\\python.exe scripts\\acemusic_service.py status
    .venv\\Scripts\\python.exe scripts\\acemusic_service.py start [--open]
    .venv\\Scripts\\python.exe scripts\\acemusic_service.py stop

``start`` launches the official ``acemusic service start`` (detached, no
console window) and returns when the models are ready.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.acemusic_flash import paths as flash  # noqa: E402
from backend.acemusic_flash.service import (  # noqa: E402
    AceMusicClient,
    AceMusicServiceError,
    ServiceController,
    prefetch_weights,
)

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def status() -> dict:
    controller = ServiceController()
    handle = controller.discover()
    if handle is None:
        return {"running": False, "models": str(controller.models), "songs": str(controller.songs)}
    client = AceMusicClient(handle.url)
    info = client.info()
    return {"running": True, "url": handle.url, "pid": handle.pid, "readiness": info.get("readiness"),
            "busy": info.get("busy"), "lm_backend": info.get("lm_backend"),
            "flash_precision": info.get("flash_precision"), "version": client.identity().get("version")}


def start(open_page: bool) -> int:
    controller = ServiceController()
    existing = controller.discover()
    if existing is None:
        runtime = flash.runtime_paths()
        if not runtime.executable.is_file():
            raise SystemExit("Run scripts/setup_acemusic.py first.")
        controller.songs.mkdir(parents=True, exist_ok=True)
        args = [str(runtime.executable), "service", "start", "--models", str(controller.models),
                "--out", str(controller.songs), "--json", "--quiet"]
        if controller.port is not None:
            args += ["--port", str(controller.port)]
        if os.getenv("ACEMUSIC_FLASH_PREFETCH", "1") != "0":
            # Same sequential weight read as 74 uses before a cold start (HDD).
            prefetch_weights(controller.models, progress=lambda message, _data: print(message, file=sys.stderr))
        result = subprocess.run(args, env=flash.service_environment(runtime), capture_output=True, text=True,
                                creationflags=NO_WINDOW)
        if result.returncode != 0:
            # The official client gives up on slow HTTP replies while the
            # detached service keeps warming; follow the service instead.
            handle = controller.discover()
            if handle is None:
                raise SystemExit(f"acemusic service start failed: {result.stderr.strip() or result.stdout.strip()}")
            print(f"acemusic service start returned early ({result.stderr.strip()[:200]}); waiting for readiness",
                  file=sys.stderr)
            controller.wait_ready(handle.url, timeout=1800,
                                  progress=lambda message, _data: print(message, file=sys.stderr))
    state = status()
    print(json.dumps(state, indent=2))
    if open_page and state.get("url"):
        webbrowser.open(state["url"])
    return 0


def stop() -> int:
    result = ServiceController().stop(timeout=60, include_discovered=True)
    print(json.dumps(result, indent=2))
    return 0 if result.get("stopped") or result.get("url") is None else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "start", "stop"))
    parser.add_argument("--open", action="store_true", help="open the official page after start")
    args = parser.parse_args(argv)
    try:
        if args.action == "status":
            print(json.dumps(status(), indent=2))
            return 0
        if args.action == "start":
            return start(args.open)
        return stop()
    except AceMusicServiceError as exc:
        print(json.dumps({"error": str(exc), "code": exc.code, "details": exc.details}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
