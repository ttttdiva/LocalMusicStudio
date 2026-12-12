"""Loopback HTTP client and lifecycle control for the official acemusic service.

The service is the official Rust program (``acemusic serve``); it owns the
model processes, queue and song library.  This module only:

* finds a service announced in 74's isolated config dir (``service.json``)
  and verifies it with ``GET /api/identity``;
* starts ``acemusic serve`` hidden (no console window), with stdout/stderr in
  a log file, inside a Windows Job Object that kills the service tree if the
  owning 74 worker dies without a graceful shutdown;
* waits for ``readiness`` and stops it with the documented
  ``POST /api/shutdown`` (falling back to terminating only the owned tree).
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import paths as flash

NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
NEW_GROUP = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class AceMusicServiceError(RuntimeError):
    """Structured failure talking to or managing the official service."""

    def __init__(self, message: str, *, code: str = "acemusic_service_error", status: int | None = None,
                 details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.details = dict(details or {})


def ensure_loopback(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or not parsed.port:
        raise AceMusicServiceError("The ACE Music service address must be a loopback http://host:port URL.",
                                   code="acemusic_address_rejected", details={"url": url})
    return f"http://{'127.0.0.1' if parsed.hostname == 'localhost' else parsed.hostname}:{parsed.port}"


class AceMusicClient:
    """Minimal JSON client for the documented HTTP API (no proxies)."""

    def __init__(self, base_url: str, *, timeout: float = 15.0) -> None:
        self.base_url = ensure_loopback(base_url)
        self.timeout = timeout

    def _open(self, method: str, path: str, body: Any = None, *, timeout: float | None = None,
              headers: dict[str, str] | None = None) -> tuple[int, bytes, str]:
        data = None
        all_headers = dict(headers or {})
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            all_headers.setdefault("Content-Type", "application/json")
        elif method == "POST":
            data = b"{}"
            all_headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers=all_headers)
        try:
            with _NO_PROXY.open(request, timeout=timeout or self.timeout) as reply:
                return reply.status, reply.read(), reply.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            message = raw.decode("utf-8", "replace")
            try:
                message = str(json.loads(raw).get("error") or message)
            except (ValueError, AttributeError):
                pass
            code = {400: "acemusic_bad_request", 404: "acemusic_not_found", 409: "acemusic_conflict",
                    502: "acemusic_model_process_failed", 503: "acemusic_not_ready"}.get(exc.code, "acemusic_http_error")
            raise AceMusicServiceError(f"ACE Music service {exc.code}: {message}", code=code, status=exc.code,
                                       details={"path": path, "status": exc.code}) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
            raise AceMusicServiceError(f"ACE Music service is unreachable: {exc}", code="acemusic_unreachable",
                                       details={"url": self.base_url, "path": path}) from exc

    def get_json(self, path: str, *, timeout: float | None = None) -> Any:
        _, raw, _ = self._open("GET", path, timeout=timeout)
        return json.loads(raw)

    def post_json(self, path: str, body: Any = None, *, timeout: float | None = None) -> Any:
        _, raw, _ = self._open("POST", path, body, timeout=timeout)
        return json.loads(raw) if raw.strip() else {}

    def get_bytes(self, path: str, *, timeout: float | None = None) -> tuple[bytes, str]:
        _, raw, content_type = self._open("GET", path, timeout=timeout)
        return raw, content_type

    # Documented endpoints -------------------------------------------------
    def identity(self) -> dict[str, Any]:
        return self.get_json("/api/identity", timeout=3)

    def is_acemusic(self) -> bool:
        try:
            return self.identity().get("service") == "acemusic"
        except (AceMusicServiceError, ValueError):
            return False

    def info(self) -> dict[str, Any]:
        return self.get_json("/api/info")

    def startup(self) -> dict[str, Any]:
        return self.get_json("/api/startup")

    def service_config(self) -> dict[str, Any]:
        return self.get_json("/api/service/config")

    def launch(self) -> dict[str, Any]:
        return self.get_json("/api/launch")

    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.post_json("/api/sessions", body, timeout=60)

    def session(self, session_id: str) -> dict[str, Any]:
        return self.get_json(f"/api/sessions/{_sid(session_id)}")

    def events(self, session_id: str, since: int) -> dict[str, Any]:
        return self.get_json(f"/api/sessions/{_sid(session_id)}/events?since={int(since)}")

    def stop(self, session_id: str) -> dict[str, Any]:
        return self.post_json(f"/api/sessions/{_sid(session_id)}/stop")

    def retake(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return self.post_json(f"/api/sessions/{_sid(session_id)}/retake", body, timeout=60)

    def audio(self, session_id: str, fmt: str = "wav") -> bytes:
        if fmt not in {"wav", "flac", "mp3"}:
            raise ValueError("unsupported audio format")
        raw, _ = self.get_bytes(f"/api/sessions/{_sid(session_id)}/{fmt}", timeout=300)
        return raw

    def pcm(self, session_id: str, start: int, end: int) -> bytes:
        query = urllib.parse.urlencode({"start": int(start), "end": int(end)})
        raw, _ = self.get_bytes(f"/api/sessions/{_sid(session_id)}/pcm?{query}", timeout=60)
        return raw

    def score(self, session_id: str) -> dict[str, Any]:
        return self.post_json(f"/api/sessions/{_sid(session_id)}/score", timeout=60)

    def shutdown(self) -> dict[str, Any]:
        return self.post_json("/api/shutdown", timeout=10)


def _sid(value: str) -> str:
    from .contracts import SESSION_ID_PATTERN

    if not isinstance(value, str) or not SESSION_ID_PATTERN.fullmatch(value):
        raise AceMusicServiceError("Invalid ACE Music song id.", code="acemusic_bad_request")
    return value


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class _JobObject:
    """Kill-on-close Windows Job Object owning the spawned service tree."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        handle = self._kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        self.handle = handle

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("a", "b", "c", "d", "e", "f")]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = EXTENDED()
        # KILL_ON_JOB_CLOSE | BREAKAWAY_OK (the service nests its own job).
        info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0800
        if not self._kernel32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            self.close()
            raise OSError(error, "SetInformationJobObject failed")

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        if not self._kernel32.AssignProcessToJobObject(self.handle, int(process._handle)):  # type: ignore[attr-defined]
            raise OSError(self._ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def terminate(self) -> None:
        if self.handle:
            self._kernel32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self._kernel32.CloseHandle(self.handle)
            self.handle = None


@dataclass
class ServiceHandle:
    url: str
    owned: bool
    pid: int | None


class ServiceController:
    """Start, adopt, observe and stop the one 74-managed acemusic service."""

    def __init__(self, *, runtime: flash.RuntimePaths | None = None, models: Path | None = None,
                 songs: Path | None = None, port: int | None = None) -> None:
        self.runtime = runtime or flash.runtime_paths()
        self.models = Path(models or flash.models_dir())
        self.songs = Path(songs or flash.songs_dir())
        self.port = port if port is not None else flash.configured_port()
        self.process: subprocess.Popen[bytes] | None = None
        self.job: _JobObject | None = None
        self.handle: ServiceHandle | None = None
        self._log_handle = None
        self._lock = threading.RLock()

    # Discovery -----------------------------------------------------------
    def announced(self) -> tuple[str, int] | None:
        try:
            state = json.loads(self.runtime.service_state.read_text(encoding="utf-8"))
            pid = int(state["pid"])
            url = ensure_loopback(str(state["url"]))
        except (OSError, ValueError, KeyError, TypeError, AceMusicServiceError):
            return None
        return (url, pid) if _pid_alive(pid) else None

    def discover(self) -> ServiceHandle | None:
        candidates: list[tuple[str, int | None]] = []
        announced = self.announced()
        if announced:
            candidates.append(announced)
        if self.port is not None:
            candidates.append((flash_url(self.port), None))
        for url, pid in candidates:
            if AceMusicClient(url).is_acemusic():
                return ServiceHandle(url=url, owned=False, pid=pid)
        return None

    def verify_configuration(self, client: AceMusicClient) -> dict[str, Any]:
        """Refuse to reuse a service whose models/out differ from 74's."""
        try:
            config = client.service_config()
        except AceMusicServiceError:
            return {}
        options = config.get("options") if isinstance(config.get("options"), dict) else config
        mismatches = {}
        for key, expected in (("models", self.models), ("out", self.songs)):
            observed = options.get(key) if isinstance(options, dict) else None
            if observed and _norm(observed) != _norm(expected):
                mismatches[key] = {"expected": str(expected), "observed": observed}
        if mismatches:
            raise AceMusicServiceError(
                "A running ACE Music service uses different folders; stop it before 74 starts its own.",
                code="acemusic_service_mismatch", details=mismatches)
        return config

    # Lifecycle -----------------------------------------------------------
    def command(self) -> list[str]:
        args = [str(self.runtime.executable), "serve", "--models", str(self.models), "--out", str(self.songs)]
        if self.port is not None:
            args += ["--port", str(self.port)]
        return args

    def ensure_started(self, *, timeout: float = 1800.0,
                       progress: Callable[[str, dict[str, Any]], None] | None = None) -> ServiceHandle:
        with self._lock:
            if self.handle and AceMusicClient(self.handle.url).is_acemusic():
                return self.handle
            existing = self.discover()
            if existing:
                self.verify_configuration(AceMusicClient(existing.url))
                self.handle = existing
                self.wait_ready(existing.url, timeout=timeout, progress=progress)
                return existing
            if not self.runtime.executable.is_file():
                raise AceMusicServiceError(
                    "The official acemusic program is not installed; run scripts/setup_acemusic.py.",
                    code="acemusic_runtime_missing", details={"executable": str(self.runtime.executable)})
            from .models import verify_models

            report = verify_models(self.models, hash_small=False)
            if not report["loadable"]:
                raise AceMusicServiceError(
                    "The ACE Music v1 Flash BF16 model folder is incomplete.",
                    code="acemusic_models_incomplete",
                    details={key: report[key] for key in ("models", "missing", "wrong_size", "downloads_in_progress")})
            self.songs.mkdir(parents=True, exist_ok=True)
            self.runtime.logs_dir.mkdir(parents=True, exist_ok=True)
            if os.getenv("ACEMUSIC_FLASH_PREFETCH", "1") != "0":
                prefetch_weights(self.models, progress=progress)
            log_path = self._rotate_logs()
            self._log_handle = log_path.open("ab")
            env = flash.service_environment(self.runtime)
            try:
                process = subprocess.Popen(
                    self.command(), cwd=str(self.runtime.root), env=env, stdin=subprocess.DEVNULL,
                    stdout=self._log_handle, stderr=subprocess.STDOUT, close_fds=True,
                    creationflags=NO_WINDOW | NEW_GROUP)
            except OSError as exc:
                self._close_log()
                raise AceMusicServiceError(f"Could not start acemusic: {exc}", code="acemusic_start_failed") from exc
            self.process = process
            if os.name == "nt":
                try:
                    self.job = _JobObject()
                    self.job.assign(process)
                except OSError:
                    # Lifecycle still works through /api/shutdown; the job is
                    # only the crash-safety net.
                    if self.job:
                        self.job.close()
                    self.job = None
            url = self._wait_announced(process, timeout=min(timeout, 180.0), log_path=log_path)
            self.handle = ServiceHandle(url=url, owned=True, pid=process.pid)
            self.wait_ready(url, timeout=timeout, progress=progress)
            return self.handle

    def _rotate_logs(self) -> Path:
        logs = sorted(self.runtime.logs_dir.glob("serve-*.log"))
        for old in logs[:-2]:
            try:
                old.unlink()
            except OSError:
                pass
        return self.runtime.logs_dir / f"serve-{time.strftime('%Y%m%d-%H%M%S')}.log"

    def _wait_announced(self, process: subprocess.Popen[bytes], *, timeout: float, log_path: Path) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise AceMusicServiceError(
                    f"acemusic serve exited with code {process.returncode} before listening.",
                    code="acemusic_start_failed", details={"log": str(log_path), "log_tail": log_tail(log_path)})
            announced = self.announced()
            if announced and announced[1] == process.pid and AceMusicClient(announced[0]).is_acemusic():
                return announced[0]
            if self.port is not None and AceMusicClient(flash_url(self.port)).is_acemusic():
                return flash_url(self.port)
            time.sleep(0.5)
        self.stop(timeout=10)
        raise AceMusicServiceError("acemusic serve did not start listening in time.", code="acemusic_start_timeout",
                                   details={"log": str(log_path), "log_tail": log_tail(log_path)})

    def wait_ready(self, url: str, *, timeout: float = 1800.0,
                   progress: Callable[[str, dict[str, Any]], None] | None = None) -> dict[str, Any]:
        client = AceMusicClient(url)
        started = time.monotonic()
        deadline = started + timeout
        last = None
        last_report = 0.0
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise AceMusicServiceError("acemusic serve exited while loading the models.",
                                           code="acemusic_load_failed", details={"returncode": self.process.returncode})
            try:
                info = client.info()
            except AceMusicServiceError:
                time.sleep(1.0)
                continue
            readiness = info.get("readiness")
            if readiness == "ready":
                return info
            if readiness == "failed":
                details: dict[str, Any] = {}
                try:
                    startup = client.startup()
                    details["models"] = [m for m in startup.get("models", []) if m.get("status") == "failed"]
                except AceMusicServiceError:
                    pass
                raise AceMusicServiceError("ACE Music models failed to load; see the service log.",
                                           code="acemusic_load_failed", details=details)
            if readiness == "cold":
                try:
                    client.post_json("/api/model/wake")
                except AceMusicServiceError:
                    pass
            now = time.monotonic()
            if progress is not None and (readiness != last or now - last_report >= 5.0):
                last_report = now
                data: dict[str, Any] = {"phase": "loading", "readiness": readiness,
                                        "waited_seconds": round(now - started, 1)}
                try:
                    startup = client.startup()
                    data["models"] = [{key: item.get(key) for key in ("name", "status", "seconds")}
                                      for item in startup.get("models", [])]
                    data["service_seconds"] = startup.get("seconds")
                except AceMusicServiceError:
                    pass
                loading = ", ".join(f"{m['name']} {m['status']}" for m in data.get("models", []) if m.get("name"))
                progress(f"ACE Music service {readiness} · {now - started:.0f}s" + (f" · {loading}" if loading else ""), data)
            last = readiness
            time.sleep(1.0)
        raise AceMusicServiceError("ACE Music models did not become ready in time.", code="acemusic_load_timeout",
                                   details={"timeout_seconds": timeout})

    def stop(self, *, timeout: float = 60.0, include_discovered: bool = False) -> dict[str, Any]:
        """Graceful documented shutdown; frees GPU memory of the service.

        Only the service this controller started or adopted is stopped,
        unless ``include_discovered`` explicitly asks to stop the service
        announced in 74's own runtime folder (the CLI ``stop`` command).
        """
        with self._lock:
            handle = self.handle or (self.discover() if include_discovered else None)
            result: dict[str, Any] = {"stopped": False, "url": handle.url if handle else None}
            if handle is not None:
                client = AceMusicClient(handle.url)
                try:
                    client.shutdown()
                    result["shutdown_requested"] = True
                except AceMusicServiceError as exc:
                    result["shutdown_error"] = str(exc)
                port = urllib.parse.urlparse(handle.url).port or 0
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    exited = self.process is None or self.process.poll() is not None
                    if exited and not _port_open(port):
                        break
                    if self.process is None and handle.pid and not _pid_alive(handle.pid) and not _port_open(port):
                        break
                    time.sleep(0.5)
                result["stopped"] = not _port_open(port)
            if self.process is not None and self.process.poll() is None:
                # Graceful shutdown timed out: end only the tree 74 started.
                if self.job is not None:
                    self.job.terminate()
                else:
                    self.process.kill()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
                result["terminated"] = True
                result["stopped"] = True
            if self.job is not None:
                self.job.close()
                self.job = None
            self.process = None
            self.handle = None
            self._close_log()
            return result

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None


PREFETCH_FILES = ("lm/model.safetensors", "dit/weights.safetensors", "decoder/weights.safetensors")


def prefetch_weights(models: Path, *, progress: Callable[[str, dict[str, Any]], None] | None = None,
                     files: tuple[str, ...] = PREFETCH_FILES, block: int = 64 * 1024 * 1024) -> dict[str, Any]:
    """Read the weights once, sequentially, into the OS file cache.

    The official loaders memory-map the safetensors files; on a hard disk the
    resulting random page faults ran at ~20 MB/s (LM load 504 s measured),
    while one sequential pass runs at ~150 MB/s and the mapped loads are then
    served from memory.  On an SSD or with warm caches this takes seconds.
    """
    started = time.monotonic()
    total = 0
    last = 0.0
    sizes = {name: (models / name).stat().st_size for name in files if (models / name).is_file()}
    expected = sum(sizes.values())
    for name, size in sizes.items():
        with (models / name).open("rb", buffering=0) as handle:
            while True:
                chunk = handle.read(block)
                if not chunk:
                    break
                total += len(chunk)
                now = time.monotonic()
                if progress is not None and now - last >= 5.0:
                    last = now
                    progress(f"Reading ACE Music weights into memory · {total / 1e9:.1f}/{expected / 1e9:.1f} GB",
                             {"phase": "prefetch", "bytes": total, "expected_bytes": expected,
                              "fraction": round(total / expected, 4) if expected else None})
    seconds = time.monotonic() - started
    return {"bytes": total, "seconds": round(seconds, 2),
            "mb_per_second": round(total / 1e6 / seconds, 1) if seconds > 0 else None}


def flash_url(port: int) -> str:
    return f"http://127.0.0.1:{int(port)}"


def _norm(value: Any) -> str:
    return os.path.normcase(os.path.normpath(str(value)))


def log_tail(path: Path, lines: int = 25) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


__all__ = ["AceMusicClient", "AceMusicServiceError", "ServiceController", "ServiceHandle", "ensure_loopback",
           "flash_url", "log_tail"]
