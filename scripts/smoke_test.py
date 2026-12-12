#!/usr/bin/env python3
"""Run a real 10-second MiniMax Music 3 API/model smoke test.

The server must already be running (``start.bat``/``start.sh``).  This is
deliberately an integration test: it loads the configured model, submits a
preview through FastAPI, downloads the produced WAV, reads the file header,
and verifies that the durable history record can be reused without changing
caption, lyrics, seed, or hashes.  No mock pipeline is used.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = os.environ.get("MINIMAX_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parents[1] / "models" / "MiniMax-Music3")
PREVIEW_DURATION_SECONDS = 10.0
MEMORY_MODE_ALIASES = {
    # Older UI/API labels that the backend still accepts as input aliases.
    "full_gpu": "full",
    "aggressive_low_vram": "aggressive",
}
CANONICAL_MEMORY_MODES = {"auto", "full", "cpu_offload", "aggressive"}


class SmokeFailure(RuntimeError):
    pass


def request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 60,
) -> Any:
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SmokeFailure(f"{method} {path} returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SmokeFailure(
            f"Cannot reach {base_url}. Start the API first ({exc.reason})."
        ) from exc


def request_bytes(base_url: str, path: str, *, timeout: float) -> bytes:
    request = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        raise SmokeFailure(f"GET {path} failed: {exc}") from exc


def verify_worker_runtime(
    base_url: str,
    profile_id: str,
    *,
    timeout: float = 30.0,
    require_loaded: bool = True,
) -> dict[str, Any]:
    """Verify the real worker identity/lifecycle behind a compatibility run.

    The control plane intentionally does not import CUDA libraries.  When a
    production worker profile is requested, this check therefore uses the
    worker's own runtime status as the source of truth for protocol identity,
    child PID, lifecycle state, and CUDA diagnostics.  A missing diagnostic is
    never treated as ``True`` (nor is a fake CUDA value supplied).
    """

    status_payload = request_json(
        base_url,
        "GET",
        f"/api/runtime/profiles/{profile_id}/status",
        timeout=timeout,
    )
    if not isinstance(status_payload, dict):
        raise SmokeFailure(f"worker status is not an object: {status_payload}")
    if status_payload.get("available") is not True:
        detail = status_payload.get("status") or status_payload
        raise SmokeFailure(
            f"worker profile {profile_id!r} is unavailable; "
            f"the worker must be started in its configured runtime ({detail})"
        )
    status = status_payload.get("status")
    if not isinstance(status, dict):
        raise SmokeFailure(f"worker status payload is missing status: {status_payload}")
    state = str(status.get("state") or "")
    loaded_states = {"ready_loaded", "executing", "busy", "cancelling"}
    ready_states = loaded_states | {"ready", "ready_unloaded", "loading", "unloading"}
    if state not in (loaded_states if require_loaded else ready_states):
        raise SmokeFailure(
            f"worker profile {profile_id!r} is not ready: state={state!r}; "
            "inspect /api/runtime/profiles/<id>/logs for the child error"
        )

    pid = status.get("pid") or status.get("last_pid")
    if not isinstance(pid, int) or pid <= 0:
        raise SmokeFailure(f"worker status has no child PID: {status}")
    if pid == os.getpid():
        raise SmokeFailure("worker status PID is the smoke process; isolation is not active")
    protocol_version = status.get("protocol_version")
    if protocol_version != 1:
        raise SmokeFailure(
            f"worker protocol mismatch: expected version 1, got {protocol_version!r}"
        )
    identity = status.get("runtime_identity")
    if not isinstance(identity, dict):
        raise SmokeFailure(f"worker status has no runtime identity: {status}")
    worker_kind = identity.get("worker_kind") or identity.get("worker")
    if not worker_kind:
        raise SmokeFailure(f"worker status has no worker kind identity: {identity}")
    python_executable = identity.get("python_executable") or status.get("python_executable")
    if not isinstance(python_executable, str) or not python_executable:
        raise SmokeFailure(f"worker status has no Python executable identity: {identity}")

    # ``cuda_available`` may be reported at the top level by a production
    # worker or nested in its GPU diagnostic payload.  ``False`` is an
    # actionable blocker; ``None`` is also a failure here because this check is
    # explicitly asking the worker (not the ML-light control plane) for proof.
    gpu = status.get("gpu")
    gpu = gpu if isinstance(gpu, dict) else {}
    cuda_available = status.get("cuda_available")
    if cuda_available is None:
        cuda_available = gpu.get("cuda_available")
    if cuda_available is None:
        cuda_available = identity.get("preflight_cuda_available")
    if cuda_available is not True:
        raise SmokeFailure(
            "worker did not report CUDA available; this smoke test never fakes "
            f"CUDA (diagnostics={gpu or status})"
        )
    return status


def wait_for_model(
    base_url: str, model_path: str, memory_mode: str, timeout: float
) -> dict[str, Any]:
    """Load the model in ``memory_mode`` and verify the live request mode.

    A READY pipeline cannot be reconfigured in place.  If another mode is
    already loaded, return an actionable message instead of submitting a job
    that the queue will reject later.
    """

    status = request_json(base_url, "GET", "/api/model/status")
    state = status.get("state") if isinstance(status, dict) else None
    if state != "ready":
        print(f"[smoke] model state={state!r}; loading {model_path} ({memory_mode})")
        status = request_json(
            base_url,
            "POST",
            "/api/model/load",
            payload={"local_path": model_path, "memory_mode": memory_mode, "device": "cuda"},
            timeout=max(60.0, timeout),
        )
        # A successful load returns READY directly. If a backend reports a
        # transitional state, poll until it settles so a stale response cannot
        # make the generation request race model initialization.
        started = time.monotonic()
        while isinstance(status, dict) and status.get("state") in {
            "downloading",
            "loading",
            "unloading",
        }:
            if time.monotonic() - started > timeout:
                raise SmokeFailure(f"model did not become ready within {timeout:g}s: {status}")
            time.sleep(2)
            status = request_json(base_url, "GET", "/api/model/status")
    if not isinstance(status, dict) or status.get("state") != "ready":
        raise SmokeFailure(f"model is not ready: {status}")
    requested = status.get("requested_memory_mode")
    if requested is None:
        raise SmokeFailure(
            "model status does not expose requested_memory_mode; unload/restart the API "
            "with the current backend before running this smoke test"
        )
    try:
        requested = normalize_memory_mode(requested)
    except SmokeFailure as exc:
        raise SmokeFailure(
            f"model status has invalid requested_memory_mode={requested!r}: {exc}; "
            "unload/restart the API before retrying"
        ) from exc
    if requested != memory_mode:
        raise SmokeFailure(
            "model is already ready with requested_memory_mode="
            f"{requested!r}, but this smoke test requested {memory_mode!r}; "
            "unload the model (POST /api/model/unload) or restart the API, "
            "then rerun with the desired --memory-mode"
        )
    return status


def wait_for_job(base_url: str, job_id: str, timeout: float) -> dict[str, Any]:
    terminal = {"completed", "failed", "cancelled"}
    started = time.monotonic()
    while True:
        job = request_json(base_url, "GET", f"/api/jobs/{job_id}")
        state = job.get("status") if isinstance(job, dict) else None
        print(f"[smoke] job {job_id}: {state}")
        if state in terminal:
            if state != "completed":
                raise SmokeFailure(f"generation ended as {state}: {job}")
            return job
        if time.monotonic() - started > timeout:
            raise SmokeFailure(f"generation did not finish within {timeout:g}s")
        time.sleep(2)


def assert_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise SmokeFailure(f"{label} mismatch: expected {expected!r}, got {actual!r}")


def normalize_memory_mode(value: Any) -> str:
    """Return the canonical wire value for a persisted memory mode."""

    raw = str(value or "auto")
    canonical = MEMORY_MODE_ALIASES.get(raw, raw)
    if canonical not in CANONICAL_MEMORY_MODES:
        raise SmokeFailure(f"history has unsupported memory_mode: {value!r}")
    return canonical


def build_history_reuse_payload(
    history: dict[str, Any], source: dict[str, Any], *, fallback_duration: float
) -> tuple[dict[str, Any], str]:
    """Build a replay request from the persisted history contract.

    History metadata is currently flat, while older/API clients may expose a
    nested ``request`` object. Prefer the persisted effective values (top
    level), then fall back to the nested request. The instrumental flag was
    not persisted by early backends; this smoke request is intentionally
    instrumental, so a missing legacy field safely defaults to ``True``.
    """

    def persisted(name: str, default: Any = None) -> Any:
        value = history.get(name)
        if value is not None:
            return value
        return source.get(name, default)

    caption_value = persisted("caption")
    lyrics_value = persisted("lyrics")
    seed_value = persisted("seed")
    duration_value = persisted("requested_duration")
    if duration_value is None:
        duration_value = source.get("duration", fallback_duration)
    job_type = str(persisted("type", "preview"))
    if job_type not in {"full", "preview"}:
        raise SmokeFailure(f"history has unsupported type: {job_type!r}")
    # ``memory_mode`` is the effective mode selected by the loader (for
    # example ``full`` after auto-selection).  Replay the user's original
    # request when the newer metadata field is available, otherwise fall back
    # to the effective mode for older history records.
    requested_memory_mode = persisted("requested_memory_mode")
    if requested_memory_mode is None:
        requested_memory_mode = persisted("memory_mode", "auto")
    memory_mode = normalize_memory_mode(requested_memory_mode)
    instrumental_value = persisted("instrumental")
    if instrumental_value is None:
        instrumental_value = True
    if not isinstance(instrumental_value, bool):
        raise SmokeFailure(f"history has non-boolean instrumental flag: {instrumental_value!r}")
    payload = {
        "caption": caption_value,
        "lyrics": lyrics_value,
        "duration": duration_value,
        "seed": seed_value,
        "memory_mode": memory_mode,
        "instrumental": instrumental_value,
        "type": job_type,
    }
    endpoint = "/api/jobs/preview" if job_type == "preview" else "/api/jobs"
    return payload, endpoint


def run(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    # ``run`` is also imported by a few local harnesses that construct a
    # Namespace from the pre-W4 CLI; keep the new worker check additive.
    worker_profile_id = getattr(args, "worker_profile", None)
    health = request_json(base_url, "GET", "/api/health")
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise SmokeFailure(f"health check failed: {health}")
    system = request_json(base_url, "GET", "/api/system")
    cuda_available = system.get("cuda_available") if isinstance(system, dict) else None
    if cuda_available is False:
        raise SmokeFailure(
            "the API reports CUDA unavailable; official MiniMax Music 3 inference is CUDA-only"
        )
    if cuda_available is None:
        # The production control plane is deliberately ML-light and may defer
        # CUDA diagnostics to an isolated worker.  Do not treat an unknown
        # value as success; verify_worker_runtime below obtains an explicit
        # diagnostic whenever --worker-profile is supplied.
        print("[smoke] control plane deferred CUDA diagnostics to the runtime worker")
    print(f"[smoke] API healthy; backend={system.get('backend') if isinstance(system, dict) else None}")

    model = wait_for_model(base_url, args.model_path, args.memory_mode, args.timeout)
    print(
        f"[smoke] model ready: {model.get('model_id')} "
        f"(effective={model.get('memory_mode')}, requested={model.get('requested_memory_mode')})"
    )

    worker_before: dict[str, Any] | None = None
    if worker_profile_id:
        worker_before = verify_worker_runtime(
            base_url,
            worker_profile_id,
            timeout=min(args.timeout, 120.0),
            require_loaded=True,
        )
        print(
            f"[smoke] worker ready: profile={worker_profile_id} "
            f"pid={worker_before.get('pid') or worker_before.get('last_pid')} "
            f"kind={(worker_before.get('runtime_identity') or {}).get('worker_kind') or (worker_before.get('runtime_identity') or {}).get('worker')}"
        )

    caption = "A short bright acoustic pop preview with piano, guitar, and a clear uplifting chorus."
    lyrics = "[Intro]\n(instrumental)\n\n[Outro]\n(instrumental)"
    seed = args.seed
    create = request_json(
        base_url,
        "POST",
        "/api/jobs/preview",
        payload={
            "caption": caption,
            "lyrics": lyrics,
            # Preview requests are intentionally fixed at ten seconds.  Keep
            # this literal independent from the CLI value so a future schema
            # change cannot accidentally send an invalid preview duration.
            "duration": PREVIEW_DURATION_SECONDS,
            "seed": seed,
            "memory_mode": args.memory_mode,
            "instrumental": True,
            "type": "preview",
        },
        timeout=60,
    )
    job_id = create.get("id") if isinstance(create, dict) else None
    if not job_id:
        raise SmokeFailure(f"API did not return a job id: {create}")
    job = wait_for_job(base_url, str(job_id), args.timeout)
    history_id = job.get("history_id")
    if not history_id:
        raise SmokeFailure(f"completed job has no history_id: {job}")

    history = request_json(base_url, "GET", f"/api/history/{history_id}")
    if not isinstance(history, dict):
        raise SmokeFailure(f"history response is not an object: {history}")
    request_record = history.get("request") or {}
    # Implementations may expose request fields at the top level (the current
    # backend does) or under request; support both while requiring equality.
    source = request_record if isinstance(request_record, dict) and request_record else history
    assert_equal("history caption", source.get("caption"), caption)
    assert_equal("history lyrics", source.get("lyrics"), lyrics)
    assert_equal("history seed", source.get("seed"), seed)
    if history.get("requested_duration") is None:
        raise SmokeFailure(f"history has no requested_duration: {history}")
    assert_equal(
        "history requested_duration",
        float(history["requested_duration"]),
        PREVIEW_DURATION_SECONDS,
    )
    assert_equal("history type", history.get("type"), "preview")
    if history.get("caption_sha256") and history.get("lyrics_sha256"):
        import hashlib

        assert_equal("caption_sha256", history["caption_sha256"], hashlib.sha256(caption.encode()).hexdigest())
        assert_equal("lyrics_sha256", history["lyrics_sha256"], hashlib.sha256(lyrics.encode()).hexdigest())

    audio = request_bytes(base_url, f"/api/history/{history_id}/audio", timeout=60)
    if not audio:
        raise SmokeFailure("history audio endpoint returned an empty response")
    try:
        with wave.open(io.BytesIO(audio), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frames = handle.getnframes()
            actual_duration = frames / sample_rate if sample_rate else 0.0
    except wave.Error as exc:
        raise SmokeFailure(f"history audio is not a readable WAV: {exc}") from exc
    assert_equal("audio channels", channels, 2)
    # MiniMax compatibility output is required to be stereo PCM16.  The
    # standard-library ``wave`` reader is the source of truth for the actual
    # file; metadata claims below are checked against it rather than trusted.
    assert_equal("audio sample width", sample_width, 2)
    if sample_rate <= 0 or frames <= 0:
        raise SmokeFailure(f"invalid WAV dimensions: sample_rate={sample_rate}, frames={frames}")
    metadata = history.get("audio") or history
    if metadata.get("sample_rate") is not None:
        assert_equal("metadata sample_rate", int(metadata["sample_rate"]), sample_rate)
    if metadata.get("channels") is not None:
        assert_equal("metadata channels", int(metadata["channels"]), channels)
    if metadata.get("bit_depth") is not None:
        assert_equal("metadata bit_depth", int(metadata["bit_depth"]), sample_width * 8)
    if metadata.get("frames") is not None:
        assert_equal("metadata frames", int(metadata["frames"]), frames)
    if metadata.get("actual_duration") is not None:
        recorded_duration = float(metadata["actual_duration"])
        if abs(recorded_duration - actual_duration) > max(0.02, 1.0 / sample_rate):
            raise SmokeFailure(
                f"metadata actual_duration mismatch: metadata={recorded_duration}, WAV={actual_duration}"
            )
    print(f"[smoke] WAV OK: {channels}ch/{sample_rate}Hz, {actual_duration:.2f}s")

    # History reuse check: fetch the saved request and prove it can be sent
    # back verbatim. --repeat optionally performs a second real generation.
    reusable, reuse_endpoint = build_history_reuse_payload(
        history, source, fallback_duration=PREVIEW_DURATION_SECONDS
    )
    if reusable["caption"] != caption or reusable["lyrics"] != lyrics or reusable["seed"] != seed:
        raise SmokeFailure(f"history reuse payload changed: {reusable}")
    assert_equal("history reuse duration", float(reusable["duration"]), PREVIEW_DURATION_SECONDS)
    assert_equal("history reuse memory_mode", reusable["memory_mode"], args.memory_mode)
    if reusable["instrumental"] is not True:
        raise SmokeFailure(f"history reuse lost instrumental=True: {reusable}")
    print(
        "[smoke] history reuse payload preserved caption/lyrics/seed/"
        f"instrumental/memory_mode/type ({reusable['memory_mode']}/{reusable['type']})"
    )
    if args.repeat and not worker_profile_id:
        repeat = request_json(base_url, "POST", reuse_endpoint, payload=reusable, timeout=60)
        repeat_job = wait_for_job(base_url, repeat["id"], args.timeout)
        if repeat_job.get("status") != "completed":
            raise SmokeFailure(f"history reuse generation failed: {repeat_job}")
        repeat_history_id = repeat_job.get("history_id")
        if not repeat_history_id:
            raise SmokeFailure(f"repeated job has no history_id: {repeat_job}")
        repeat_history = request_json(base_url, "GET", f"/api/history/{repeat_history_id}")
        if not isinstance(repeat_history, dict):
            raise SmokeFailure(f"repeated history response is not an object: {repeat_history}")
        if repeat_history.get("requested_duration") is None:
            raise SmokeFailure(f"repeated history has no requested_duration: {repeat_history}")
        assert_equal(
            "repeated history requested_duration",
            float(repeat_history["requested_duration"]),
            PREVIEW_DURATION_SECONDS,
        )
        assert_equal("repeated history type", repeat_history.get("type"), "preview")
        print("[smoke] repeated preview completed with the saved request")

    if worker_profile_id:
        before_pid = (
            worker_before.get("pid") or worker_before.get("last_pid")
            if worker_before
            else None
        )
        unloaded = request_json(
            base_url,
            "POST",
            "/api/model/unload",
            timeout=min(args.timeout, 120.0),
        )
        if not isinstance(unloaded, dict) or unloaded.get("state") not in {
            "downloaded",
            "not_downloaded",
        }:
            raise SmokeFailure(f"worker unload did not return a legacy unloaded state: {unloaded}")
        worker_unloaded = verify_worker_runtime(
            base_url,
            worker_profile_id,
            timeout=min(args.timeout, 120.0),
            require_loaded=False,
        )
        if worker_unloaded.get("state") != "ready_unloaded":
            raise SmokeFailure(
                f"worker unload did not reach READY_UNLOADED: {worker_unloaded}"
            )
        unloaded_pid = worker_unloaded.get("pid") or worker_unloaded.get("last_pid")
        if before_pid is not None and unloaded_pid != before_pid:
            raise SmokeFailure(
                "worker PID changed during unload; expected the same reusable process "
                f"(before={before_pid}, unloaded={unloaded_pid})"
            )
        reloaded = request_json(
            base_url,
            "POST",
            "/api/model/load",
            payload={
                "local_path": args.model_path,
                "memory_mode": args.memory_mode,
                "device": "cuda",
            },
            timeout=max(60.0, args.timeout),
        )
        if not isinstance(reloaded, dict) or reloaded.get("state") != "ready":
            raise SmokeFailure(f"worker reload did not return READY: {reloaded}")
        worker_reloaded = verify_worker_runtime(
            base_url,
            worker_profile_id,
            timeout=min(args.timeout, 120.0),
            require_loaded=True,
        )
        reloaded_pid = worker_reloaded.get("pid") or worker_reloaded.get("last_pid")
        if before_pid is not None and reloaded_pid != before_pid:
            raise SmokeFailure(
                "worker PID changed across unload/reload; expected the same reusable "
                f"process (before={before_pid}, reloaded={reloaded_pid})"
            )
        # The worker-profile smoke always performs a second real preview after
        # the unload/reload cycle.  Reuse the persisted request so caption,
        # lyrics, instrumental flag, seed, and requested memory remain exact.
        repeat = request_json(
            base_url,
            "POST",
            reuse_endpoint,
            payload=reusable,
            timeout=60,
        )
        repeat_job = wait_for_job(base_url, repeat["id"], args.timeout)
        if repeat_job.get("status") != "completed":
            raise SmokeFailure(f"second preview after reload failed: {repeat_job}")
        repeat_history_id = repeat_job.get("history_id")
        if not repeat_history_id:
            raise SmokeFailure(f"second preview has no history_id: {repeat_job}")
        repeat_history = request_json(
            base_url,
            "GET",
            f"/api/history/{repeat_history_id}",
        )
        repeat_audio = request_bytes(
            base_url,
            f"/api/history/{repeat_history_id}/audio",
            timeout=60,
        )
        try:
            with wave.open(io.BytesIO(repeat_audio), "rb") as handle:
                repeat_channels = handle.getnchannels()
                repeat_width = handle.getsampwidth()
                repeat_rate = handle.getframerate()
                repeat_frames = handle.getnframes()
        except wave.Error as exc:
            raise SmokeFailure(f"second history audio is not a readable WAV: {exc}") from exc
        assert_equal("second audio channels", repeat_channels, 2)
        assert_equal("second audio sample width", repeat_width, 2)
        if not isinstance(repeat_history, dict):
            raise SmokeFailure(f"second history response is not an object: {repeat_history}")
        assert_equal("second history caption", repeat_history.get("caption"), caption)
        assert_equal("second history lyrics", repeat_history.get("lyrics"), lyrics)
        assert_equal("second history seed", repeat_history.get("seed"), seed)
        assert_equal("second history type", repeat_history.get("type"), "preview")
        if repeat_history.get("frames") is not None:
            assert_equal("second metadata frames", int(repeat_history["frames"]), repeat_frames)
        if repeat_history.get("sample_rate") is not None:
            assert_equal("second metadata sample_rate", int(repeat_history["sample_rate"]), repeat_rate)
        second_sha = __import__("hashlib").sha256(repeat_audio).hexdigest()
        print(
            f"[smoke] unload/reload reuse OK: state={worker_reloaded.get('state')} "
            f"pid={reloaded_pid}, second WAV SHA-256={second_sha}, "
            f"{repeat_channels}ch/{repeat_rate}Hz/{repeat_frames} frames"
        )
    print("SMOKE PASS: real CUDA model/API generation, stereo WAV, sample rate, metadata, and history reuse")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model-path", default=os.environ.get("MINIMAX_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--duration",
        type=float,
        default=PREVIEW_DURATION_SECONDS,
        help="preview request duration (fixed at exactly 10 seconds for this smoke test)",
    )
    parser.add_argument(
        "--memory-mode",
        choices=("auto", "full", "cpu_offload", "aggressive"),
        default="auto",
        help="requested model memory mode; unload/restart if another mode is already ready",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=1800.0, help="model/generation timeout in seconds")
    parser.add_argument("--repeat", action="store_true", help="run a second real preview from saved history")
    parser.add_argument(
        "--worker-profile",
        default=os.environ.get("MINIMAX_WORKER_PROFILE"),
        help=(
            "optional runtime profile id to verify the real isolated worker "
            "identity/PID/lifecycle and worker-owned CUDA diagnostics; "
            "the child must already be loaded by the model journey"
        ),
    )
    args = parser.parse_args()
    if args.duration != PREVIEW_DURATION_SECONDS:
        parser.error("--duration is fixed at exactly 10 seconds for the preview smoke test")
    try:
        return run(args)
    except SmokeFailure as exc:
        print(f"SMOKE FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
