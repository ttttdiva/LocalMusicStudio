"""Optional external-audio workflows for ACE Music v1 Flash.

Use the repository's ordinary Python environment for this launcher. Models and
third-party source are explicitly installed in the managed optional directory.
The two GPU stages use existing managed interpreters and run serially.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.acemusic_flash import paths as flash
from backend.acemusic_flash.models import verify_models
from backend.acemusic_flash.service import ServiceController, prefetch_weights
from backend.composition.runtime_paths import worker_environment
from backend.config import AppSettings
from backend.engines.yue2 import models_root
from backend.opus_export import OpusExportError, export_opus

from flash_external_assets import ASSETS, verify_asset_group


def python_at(directory: Path) -> Path:
    p = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not p.is_file():
        raise RuntimeError(f"Missing managed interpreter: {p}")
    return p


def flash_python() -> Path:
    receipt = json.loads(flash.runtime_paths().receipt.read_text(encoding="utf-8"))
    python = Path(receipt["python"]).resolve(strict=True)
    if receipt.get("program_version") != flash.RUNTIME_VERSION:
        raise RuntimeError("Official Flash runtime version mismatch")
    if not python.is_relative_to(flash.runtime_paths().runtime_dir.resolve()):
        raise RuntimeError("Official runtime Python is outside its managed directory")
    return python


def gpu_guard():
    # The built-in scheduler's leases are process-local; this standalone CLI
    # cannot acquire them. Fail closed while the normal app/service is running.
    settings = AppSettings.from_sources()
    ports = {settings.port, *range(flash.DEFAULT_PORT_RANGE[0], flash.DEFAULT_PORT_RANGE[1] + 1)}
    controller = ServiceController()
    if controller.announced() or controller.discover():
        raise RuntimeError("Unload/stop the official ACE Music service first")
    if os.name == "nt":
        # Windows may time out on an unbound loopback port instead of
        # returning ECONNREFUSED within a short connect deadline.
        rows = subprocess.run(["netstat", "-ano", "-p", "tcp"], check=True,
                              capture_output=True, text=True, timeout=10).stdout
        listening = set()
        for row in rows.splitlines():
            cols = row.split()
            if len(cols) >= 5 and cols[0] == "TCP" and cols[3] == "LISTENING":
                listening.add(int(cols[1].rsplit(":", 1)[1]))
        if not listening:
            raise RuntimeError("Could not verify the Windows TCP listener table")
        occupied = ports & listening
        if occupied:
            raise RuntimeError(f"Stop the normal app/service first (occupied ports: {sorted(occupied)})")
    else:
        host = settings.host
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1" if host == "0.0.0.0" else "::1"
        for port in ports:
            try:
                with socket.create_connection((host if port == settings.port else "127.0.0.1", port), timeout=3):
                    raise RuntimeError(f"Stop the normal app/service first (occupied port: {port})")
            except ConnectionRefusedError:
                pass
            except OSError as exc:
                raise RuntimeError(f"Could not verify listener on port {port}") from exc
    result = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], check=True, capture_output=True,
        text=True, timeout=5,
    )
    free_mib = int(result.stdout.strip().splitlines()[0])
    if free_mib < 22528:
        raise RuntimeError(f"External Flash GPU run needs 22 GiB free; found {free_mib} MiB")


@contextmanager
def operation_lock():
    ASSETS.mkdir(parents=True, exist_ok=True)
    lock = ASSETS / "operation.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Another external operation may be active: {lock}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def child_env(work: Path, *, official=False):
    env = flash.service_environment() if official else dict(os.environ)
    temp = work / "tmp"
    temp.mkdir(exist_ok=True)
    env.update({key: str(temp) for key in ("TEMP", "TMP", "TMPDIR")})
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="0")
    return env


def execute(python, script, args, work, *, official=False):
    subprocess.run([str(python), "-B", str(Path(__file__).with_name(script)), *map(str, args)],
                   cwd=ROOT, env=child_env(work, official=official), check=True)


def safe_out(value: Path) -> Path:
    root = (ROOT / "outputs").resolve()
    path = value.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Use a new output directory beneath the repository outputs/ folder")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("install", "status"):
        command = subs.add_parser(action)
        command.add_argument("--reference-only", action="store_true")
        if action == "status":
            command.add_argument("--verify-hashes", action="store_true")
    for action in ("prepare", "generate", "render"):
        command = subs.add_parser(action)
        command.add_argument("--out", required=True, type=Path)
        if action == "render":
            command.add_argument("--prepared", required=True, type=Path,
                                 help="existing prepared directory; never modified")
        else:
            command.add_argument("--mode", choices=("reference", "continue"), required=True)
            command.add_argument("--audio", required=True, type=Path)
            command.add_argument("--seconds", type=float,
                                 help="reference length (default 40s), or retained prefix duration (default whole source)")
            command.add_argument("--gain-db", type=float, default=0,
                                 help="attenuation for latent encoding only; original PCM is unchanged")
        if action != "prepare":
            command.add_argument("--duration", required=True, type=float, help="total output seconds, including prefix")
            command.add_argument("--caption", required=True)
            command.add_argument("--lyrics-file", type=Path)
            command.add_argument("--score", type=Path)
            command.add_argument("--seed", type=int)
            command.add_argument("--bpm", type=float)
            command.add_argument("--keyscale")
            command.add_argument("--timesignature")
    args = parser.parse_args()
    yue_python = python_at(worker_environment("yue2", ROOT))
    if args.action in ("install", "status"):
        flags = [args.action] + (["--reference-only"] if args.reference_only else [])
        if getattr(args, "verify_hashes", False):
            flags.append("--verify-hashes")
        if args.action == "install":
            with operation_lock():
                subprocess.run([str(yue_python), "-B", str(Path(__file__).with_name("flash_external_assets.py")), *flags],
                               cwd=ROOT, check=True)
        else:
            subprocess.run([str(yue_python), "-B", str(Path(__file__).with_name("flash_external_assets.py")), *flags],
                           cwd=ROOT, check=True)
        return

    out = safe_out(args.out)
    prepared = args.prepared.resolve(strict=True) if args.action == "render" else out / "prepared"
    if args.action == "render":
        args.mode = json.loads((prepared / "prepared.json").read_text(encoding="utf-8"))["mode"]
    else:
        source = args.audio.resolve(strict=True)
    if args.action != "prepare":
        import math
        if not math.isfinite(args.duration) or not 5 <= args.duration <= 600:
            raise ValueError("duration must be 5..600 seconds")
        if args.mode == "continue" and args.score:
            raise ValueError("use reference mode for a score-conditioned cover")
        if args.score:
            args.score = args.score.resolve(strict=True)
        if args.lyrics_file:
            args.lyrics_file = args.lyrics_file.resolve(strict=True)
        official_python = flash_python()
        if not verify_models(flash.models_dir(), hash_small=True)["loadable"]:
            raise RuntimeError("Official Flash model installation is incomplete")
    with operation_lock():
        gpu_guard()
        if args.action != "render":
            for group in ("inference", "tokenizer", "latent") if args.mode == "continue" else ("inference", "tokenizer"):
                verify_asset_group(group)
        out.mkdir(parents=True, exist_ok=False)
        try:
            if args.action != "render":
                prepare_args = ["--audio", source, "--out", prepared, "--mode", args.mode,
                                "--vae", models_root() / "YuE2-Vae", "--gain-db", args.gain_db]
                if args.seconds is not None:
                    prepare_args += ["--seconds", args.seconds]
                execute(yue_python, "flash_external_prepare.py", prepare_args, out)
            if args.action != "prepare":
                gpu_guard()
                if os.getenv("ACEMUSIC_FLASH_PREFETCH", "1") != "0":
                    print("Prefetching official Flash weights into OS cache", flush=True)
                    print(prefetch_weights(flash.models_dir()), flush=True)
                gpu_guard()
                render_args = [
                    "--prepared", prepared, "--out", out / "generated",
                    "--models", flash.models_dir(), "--backend", "pytorch",
                    "--lm-backend", "vllm", "--bits", "16", "--staged",
                    "--gpu-memory-utilization", "0.55", "--kv-cache-memory-bytes", "4294967296",
                    "--caption", args.caption, "--duration", args.duration,
                ]
                for name in ("lyrics_file", "score", "seed", "bpm", "keyscale", "timesignature"):
                    value = getattr(args, name)
                    if value is not None:
                        render_args += ["--" + name.replace("_", "-"), value]
                execute(official_python, "flash_external_render.py", render_args, out, official=True)
                for wav in (out / "generated").glob("*.wav"):
                    try:
                        print(f"Opus: {export_opus(wav)}")
                    except OpusExportError as exc:
                        print(f"Opus export warning: {exc}", file=sys.stderr)
        finally:
            # Child process is joined. Preserve all partial diagnostics but
            # remove only our own scratch folder if empty.
            temp = out / "tmp"
            if temp.exists() and not any(temp.iterdir()):
                temp.rmdir()


if __name__ == "__main__":
    main()
