"""Bounded lifecycle supervisor for one process-isolated runtime profile."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .engine_contracts import RuntimeProfile
from .runtime_protocol import (
    MessageType,
    ProtocolEOFError,
    ProtocolError,
    ProtocolIdentityError,
    ProtocolMessage,
    ProtocolMalformedError,
    ProtocolTimeoutError,
    PROTOCOL_VERSION,
    decode_message,
    encode_message,
    make_message,
    new_request_id,
    validate_identity,
)


class WorkerSupervisorError(ProtocolError):
    code = "runtime_worker_error"


class WorkerUnavailableError(WorkerSupervisorError):
    code = "runtime_worker_unavailable"


class WorkerCrashError(WorkerSupervisorError):
    code = "runtime_worker_crashed"


class WorkerCancelError(WorkerSupervisorError):
    code = "runtime_worker_cancel_failed"


class WorkerBusyError(WorkerSupervisorError):
    code = "runtime_worker_busy"


@dataclass(slots=True)
class WorkerStatus:
    profile_id: str
    engine_id: str
    state: str = "stopped"
    pid: int | None = None
    last_pid: int | None = None
    started_at: str | None = None
    ready_at: str | None = None
    last_error: dict[str, Any] | None = None
    restart_count: int = 0
    active_run_id: str | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    instance_id: str | None = None
    protocol_version: int | None = None
    python_version: str | None = None
    python_executable: str | None = None
    runtime_identity: dict[str, Any] = field(default_factory=dict)
    exit_code: int | None = None
    crash_code: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "engine_id": self.engine_id,
            "state": self.state,
            "pid": self.pid,
            "last_pid": self.last_pid,
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "last_error": self.last_error,
            "restart_count": self.restart_count,
            "active_run_id": self.active_run_id,
            "capabilities": dict(self.capabilities),
            "instance_id": self.instance_id,
            "protocol_version": self.protocol_version,
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "runtime_identity": dict(self.runtime_identity),
            "exit_code": self.exit_code,
            "crash_code": self.crash_code,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkerSupervisor:
    """Own one long-lived child process and a strict JSON-lines handshake.

    A supervisor has at most one in-flight protocol request.  This is
    intentional: runtime profiles declare their own concurrency and the
    resource scheduler serializes generation on a physical device by default.
    Every wait is bounded and EOF/crash is converted to a structured error.
    """

    def __init__(
        self,
        profile: RuntimeProfile | Mapping[str, Any],
        *,
        worker_command: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        startup_timeout: float = 10.0,
        request_timeout: float = 300.0,
        shutdown_timeout: float = 5.0,
        max_restarts: int = 1,
        auto_restart: bool = False,
        worker_module: str = "backend.workers.reference_worker",
        staging_root: str | Path | None = None,
    ) -> None:
        self.profile = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
        self.engine_id = self.profile.engine_id
        self.profile_id = self.profile.id
        self.startup_timeout = max(0.1, float(startup_timeout))
        self.request_timeout = max(0.1, float(request_timeout))
        self.shutdown_timeout = max(0.1, float(shutdown_timeout))
        self.max_restarts = max(0, int(max_restarts))
        self.auto_restart = bool(auto_restart)
        self.cwd = str(Path(cwd).expanduser().resolve()) if cwd is not None else None
        self.base_env = dict(env or {})
        self.worker_module = worker_module
        self.worker_command = list(worker_command) if worker_command is not None else None
        self.staging_root = Path(staging_root).expanduser().resolve() if staging_root is not None else None

        self._process: subprocess.Popen[bytes] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._messages: queue.Queue[ProtocolMessage | ProtocolError | None] = queue.Queue()
        self._backlog: deque[ProtocolMessage] = deque()
        self._send_lock = threading.Lock()
        self._request_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._stderr: deque[str] = deque(maxlen=500)
        self._closed = False
        self._status = WorkerStatus(profile_id=self.profile_id, engine_id=self.engine_id)
        self._generation = 0

    @property
    def status(self) -> WorkerStatus:
        with self._state_lock:
            process = self._process
            if process is not None and process.poll() is not None and self._status.state not in {"stopped", "crashed", "unavailable"}:
                self._status.state = "crashed"
                self._status.exit_code = process.returncode
                self._status.crash_code = WorkerCrashError.code
                self._status.last_error = {
                    "code": WorkerCrashError.code,
                    "message": "runtime worker exited unexpectedly",
                    "details": {"pid": process.pid, "returncode": process.returncode},
                }
            value = self._status
            return WorkerStatus(**value.as_dict())

    def status_dict(self) -> dict[str, Any]:
        return self.status.as_dict()

    @property
    def logs(self) -> list[str]:
        with self._state_lock:
            return list(self._stderr)

    @property
    def process(self) -> subprocess.Popen[bytes] | None:
        return self._process

    def _command(self) -> list[str]:
        if self.worker_command is not None:
            if not self.worker_command:
                raise WorkerUnavailableError("worker command is empty")
            return list(self.worker_command)
        executable = self.profile.python_executable
        if executable is None and self.profile.environment:
            environment_root = Path(self.profile.environment).expanduser().resolve()
            candidates = (
                environment_root / "Scripts" / "python.exe",
                environment_root / "bin" / "python",
            )
            executable_path = next((item for item in candidates if item.is_file()), None)
            if executable_path is None:
                raise WorkerUnavailableError(
                    "runtime profile environment has no Python executable",
                    details={"environment": str(environment_root)},
                )
            executable = str(executable_path)
        executable = executable or sys.executable
        return [str(executable), "-m", self.worker_module]

    def _set_state(self, state: str, *, error: ProtocolError | None = None) -> None:
        with self._state_lock:
            self._status.state = state
            if error is not None:
                if state == "crashed":
                    self._status.crash_code = getattr(error, "code", "runtime_worker_error")
                self._status.last_error = {
                    "code": getattr(error, "code", "runtime_worker_error"),
                    "message": str(error),
                    "details": dict(getattr(error, "details", {}) or {}),
                }

    def _reader_stdout(self, process: subprocess.Popen[bytes]) -> None:
        stream = process.stdout
        if stream is None:
            self._messages.put(ProtocolEOFError("worker stdout is unavailable"))
            return
        try:
            for line in iter(stream.readline, b""):
                if not line:
                    break
                try:
                    self._messages.put(decode_message(line))
                except ProtocolError as exc:
                    self._messages.put(exc)
                    # Keep consuming until EOF; the request loop can now
                    # report a malformed message instead of hanging.
        finally:
            returncode = process.poll()
            if returncode not in (None, 0):
                self._messages.put(
                    WorkerCrashError(
                        "runtime worker exited unexpectedly",
                        details={"pid": process.pid, "returncode": returncode},
                    )
                )
            else:
                self._messages.put(ProtocolEOFError("runtime worker stdout closed"))

    def _reader_stderr(self, process: subprocess.Popen[bytes]) -> None:
        stream = process.stderr
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                if not raw:
                    break
                try:
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                except Exception:
                    line = repr(raw)
                with self._state_lock:
                    self._stderr.append(line)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _spawn(self) -> None:
        if self._closed:
            raise WorkerUnavailableError("runtime worker supervisor is closed")
        command = self._command()
        env = os.environ.copy()
        env.update(self.base_env)
        env["PYTHONUNBUFFERED"] = "1"
        # Identity is injected by the supervisor, never inferred from a
        # worker's arbitrary command-line arguments.  A custom worker may
        # still override it explicitly for negative identity tests.
        env.setdefault("LMS_WORKER_ENGINE_ID", self.engine_id)
        env.setdefault("LMS_WORKER_PROFILE_ID", self.profile_id)
        env.setdefault("LMS_WORKER_ADAPTER_ID", self.profile.adapter_id)
        # A profile may name an environment, but never an arbitrary shell
        # command.  Environment selection is performed by callers via the
        # explicit python executable/working directory fields.
        try:
            process = subprocess.Popen(
                command,
                cwd=self.cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=(os.name != "nt"),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            raise WorkerUnavailableError(
                "runtime worker process could not be started",
                details={"command": command, "error": str(exc)},
            ) from exc
        self._process = process
        # Drop EOF/protocol diagnostics from a prior process generation.  A
        # stale sentinel must never make a freshly spawned worker look dead.
        while True:
            try:
                self._messages.get_nowait()
            except queue.Empty:
                break
        self._backlog.clear()
        self._generation += 1
        with self._state_lock:
            self._status.instance_id = str(uuid.uuid4())
            self._status.pid = process.pid
            self._status.last_pid = process.pid
            self._status.started_at = _now()
            self._status.ready_at = None
            self._status.active_run_id = None
            self._status.state = "starting"
            self._status.protocol_version = None
            self._status.python_version = None
            self._status.python_executable = None
            self._status.runtime_identity = {}
            self._status.exit_code = None
            self._status.crash_code = None
        self._stdout_thread = threading.Thread(target=self._reader_stdout, args=(process,), daemon=True, name=f"runtime-{self.profile_id}-stdout")
        self._stderr_thread = threading.Thread(target=self._reader_stderr, args=(process,), daemon=True, name=f"runtime-{self.profile_id}-stderr")
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _send(self, message: ProtocolMessage) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise WorkerUnavailableError("runtime worker is not running")
        raw = encode_message(message)
        with self._send_lock:
            try:
                process.stdin.write(raw)
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise WorkerCrashError("runtime worker stdin closed", details={"pid": process.pid}) from exc

    def _next_message(self, timeout: float) -> ProtocolMessage:
        if self._backlog:
            return self._backlog.popleft()
        try:
            item = self._messages.get(timeout=max(0.001, timeout))
        except queue.Empty as exc:
            raise ProtocolTimeoutError("timed out waiting for runtime worker message", details={"timeout_seconds": timeout}) from exc
        if isinstance(item, ProtocolMessage):
            return item
        if isinstance(item, ProtocolError):
            if isinstance(item, ProtocolEOFError):
                process = self._process
                returncode = process.poll() if process is not None else None
                if process is not None and returncode is None:
                    try:
                        process.wait(timeout=0.05)
                    except subprocess.TimeoutExpired:
                        pass
                    returncode = process.poll()
                if returncode not in (None, 0):
                    raise WorkerCrashError(
                        "runtime worker exited unexpectedly",
                        details={"pid": process.pid if process is not None else None, "returncode": returncode},
                    )
            raise item
        raise ProtocolEOFError("runtime worker message channel closed")

    def _wait_for(
        self,
        request_id: str | None,
        expected: set[MessageType],
        *,
        timeout: float,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> ProtocolMessage:
        deadline = time.monotonic() + max(0.001, timeout)
        deferred: list[ProtocolMessage] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProtocolTimeoutError(
                    "timed out waiting for runtime worker response",
                    details={"request_id": request_id, "expected": sorted(item.value for item in expected)},
                )
            message = self._next_message(remaining)
            if message.type is MessageType.PROGRESS:
                if request_id is None or message.request_id in (None, request_id):
                    if progress_callback is not None:
                        try:
                            progress_callback(dict(message.payload))
                        except Exception:
                            # Progress observers are diagnostic/UI hooks; a
                            # callback failure must not strand the worker in
                            # ``busy`` or turn a valid artifact into a crash.
                            pass
                    continue
            if request_id is not None and message.request_id not in (request_id, None):
                # Keep unrelated replies aside while waiting for this
                # request.  Re-adding immediately would cause an infinite
                # loop when a concurrent cancel acknowledgement is the only
                # buffered message.
                deferred.append(message)
                continue
            if message.type is MessageType.ERROR:
                payload = dict(message.payload)
                # A well-formed ERROR is a response to the request that was
                # sent, not a protocol/channel failure.  Keep the worker's
                # machine code and diagnostic fields (ACE-Step in particular
                # reports status/stage/device/memory_mode) available to the
                # caller while retaining the original payload shape for
                # compatibility.  The instance ``code`` override is
                # intentional: ``WorkerSupervisorError`` is the generic
                # transport wrapper, whereas the child code is the useful
                # durable error classification.
                worker_details = payload.get("details")
                details: dict[str, Any] = {"request_id": request_id, **payload}
                if isinstance(worker_details, Mapping):
                    details.update(dict(worker_details))
                error = WorkerSupervisorError(
                    str(payload.get("message") or "runtime worker reported an error"),
                    details=details,
                )
                child_code = payload.get("code")
                if isinstance(child_code, str) and child_code.strip():
                    error.code = child_code
                raise error
            if message.type not in expected:
                raise ProtocolMalformedError(
                    "runtime worker returned an unexpected message",
                    details={"request_id": request_id, "message_type": message.type.value, "expected": sorted(item.value for item in expected)},
                )
            self._backlog.extendleft(reversed(deferred))
            return message

    def start(self) -> dict[str, Any]:
        with self._request_lock:
            if self.status.state == "ready":
                return self.status_dict()
            if self._process is not None and self._process.poll() is None:
                # A process that has not completed handshake is not reusable.
                self._terminate_process()
            self._spawn()
            request_id = new_request_id("hello")
            try:
                hello = self._wait_for(request_id=None, expected={MessageType.HELLO}, timeout=self.startup_timeout)
                validate_identity(
                    hello.payload,
                    engine_id=self.engine_id,
                    profile_id=self.profile_id,
                    adapter_id=self.profile.adapter_id,
                )
                if hello.payload.get("protocol_version") != PROTOCOL_VERSION:
                    raise ProtocolMalformedError(
                        "runtime worker protocol version is missing or unsupported",
                        details={"observed": hello.payload.get("protocol_version"), "supported": PROTOCOL_VERSION},
                    )
                with self._state_lock:
                    self._status.protocol_version = int(hello.payload.get("protocol_version"))
                    self._status.python_version = (
                        str(hello.payload.get("python_version"))
                        if hello.payload.get("python_version") is not None
                        else None
                    )
                    if hello.payload.get("python_executable") is not None:
                        self._status.python_executable = str(hello.payload["python_executable"])
                    identity = hello.payload.get("runtime_identity")
                    if not isinstance(identity, dict):
                        identity = {}
                    if hello.payload.get("worker_kind") is not None:
                        identity = {**identity, "worker_kind": hello.payload.get("worker_kind")}
                    identity["adapter_id"] = hello.payload.get("adapter_id")
                    if hello.payload.get("python_executable") is not None:
                        identity["python_executable"] = hello.payload.get("python_executable")
                    self._status.runtime_identity = dict(identity)
                self._send(make_message(MessageType.HELLO_ACK, request_id=hello.request_id or request_id, payload={"protocol_version": 1}))
                ready = self._wait_for(request_id=hello.request_id or request_id, expected={MessageType.READY}, timeout=self.startup_timeout)
                validate_identity(
                    ready.payload,
                    engine_id=self.engine_id,
                    profile_id=self.profile_id,
                    adapter_id=self.profile.adapter_id,
                )
                capabilities = ready.payload.get("capabilities") or hello.payload.get("capabilities") or {}
                if not isinstance(capabilities, dict):
                    raise ProtocolMalformedError(
                        "runtime worker capabilities must be an object",
                        details={"type": type(capabilities).__name__},
                    )
                with self._state_lock:
                    self._status.state = "ready"
                    self._status.ready_at = _now()
                    self._status.last_error = None
                    self._status.capabilities = dict(capabilities)
                    if ready.payload.get("protocol_version") is not None:
                        self._status.protocol_version = int(ready.payload["protocol_version"])
                    if ready.payload.get("python_version") is not None:
                        self._status.python_version = str(ready.payload["python_version"])
                    if ready.payload.get("python_executable") is not None:
                        self._status.python_executable = str(ready.payload["python_executable"])
                    ready_identity = ready.payload.get("runtime_identity")
                    if isinstance(ready_identity, dict) and ready_identity:
                        self._status.runtime_identity = dict(ready_identity)
                    if ready.payload.get("adapter_id") is not None:
                        self._status.runtime_identity["adapter_id"] = ready.payload.get("adapter_id")
                    if ready.payload.get("python_executable") is not None:
                        self._status.runtime_identity["python_executable"] = ready.payload.get("python_executable")
                return self.status_dict()
            except ProtocolError as exc:
                self._set_state("crashed" if isinstance(exc, (ProtocolEOFError, WorkerCrashError)) else "unavailable", error=exc)
                self._terminate_process()
                raise

    def _ensure_ready(self) -> None:
        if self.status.state != "ready":
            self.start()

    def load(
        self,
        payload: Mapping[str, Any] | None = None,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self._request_lock:
            self._ensure_ready()
            request_id = new_request_id("load")
            self._set_state("loading")
            try:
                self._send(make_message(MessageType.LOAD, request_id=request_id, payload=payload))
                # Long model loads (e.g. an external service warming up) may
                # report PROGRESS for the load request; forward it when the
                # caller is a queued Run so the user sees why it waits.
                response = self._wait_for(
                    request_id,
                    {MessageType.LOADED},
                    timeout=self.request_timeout,
                    progress_callback=progress_callback,
                )
                self._set_state("ready")
                loaded_identity = response.payload.get("runtime_identity")
                if isinstance(loaded_identity, dict):
                    with self._state_lock:
                        # HELLO/READY identity is retained and enriched with
                        # the model/runtime observations produced at load;
                        # control-plane fields (PID/profile/adapter) remain
                        # authoritative and are never replaced by payload
                        # claims.
                        self._status.runtime_identity = {
                            **self._status.runtime_identity,
                            **loaded_identity,
                        }
                        self._status.runtime_identity["adapter_id"] = self.profile.adapter_id
                return dict(response.payload)
            except ProtocolError as exc:
                # A validated child ERROR is request-scoped.  The child has
                # remained alive and can service a subsequent request, so do
                # not poison the resident worker or terminate its process.
                # Timeouts, malformed replies, EOF, and process crashes are
                # channel failures and retain their previous unavailable /
                # crashed classification.
                if isinstance(exc, WorkerSupervisorError) and not isinstance(
                    exc, (WorkerCrashError, WorkerUnavailableError, WorkerCancelError)
                ):
                    observed_state = self.status.state
                    if observed_state in {"ready", "loading"}:
                        failure_state = "ready"
                    elif observed_state in {"crashed", "unavailable"}:
                        # A child ERROR racing with EOF/process exit is not
                        # request-scoped anymore; preserve the channel's
                        # authoritative failure state.
                        failure_state = observed_state
                    else:
                        failure_state = "unavailable"
                else:
                    failure_state = (
                        "crashed"
                        if isinstance(exc, (ProtocolEOFError, WorkerCrashError))
                        else "unavailable"
                    )
                self._set_state(failure_state, error=exc)
                if isinstance(exc, (ProtocolTimeoutError, ProtocolMalformedError, ProtocolEOFError)):
                    self._terminate_process()
                raise

    def unload(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._request_lock:
            self._ensure_ready()
            request_id = new_request_id("unload")
            try:
                self._send(make_message(MessageType.UNLOAD, request_id=request_id, payload=payload))
                response = self._wait_for(request_id, {MessageType.UNLOADED}, timeout=self.request_timeout)
                self._set_state("ready")
                return dict(response.payload)
            except ProtocolError as exc:
                self._set_state("crashed" if isinstance(exc, (ProtocolEOFError, WorkerCrashError)) else "unavailable", error=exc)
                if isinstance(exc, (ProtocolTimeoutError, ProtocolMalformedError, ProtocolEOFError)):
                    self._terminate_process()
                raise

    def execute(
        self,
        run_id: str,
        payload: Mapping[str, Any],
        *,
        stage_dir: str | Path,
        config: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        input_descriptors: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        with self._request_lock:
            self._ensure_ready()
            stage = Path(stage_dir).expanduser().resolve()
            if self.staging_root is not None:
                try:
                    stage.relative_to(self.staging_root)
                except ValueError as exc:
                    raise WorkerSupervisorError("worker stage path is outside staging root") from exc
            stage.mkdir(parents=True, exist_ok=True)
            request_id = str(run_id)
            # Keep command-level fields closed-world while allowing each
            # engine to define an opaque nested task/config object.  The
            # reference worker (and future adapters) read ``task``; callers
            # of this method retain their existing flat Python API.
            data = {
                "run_id": str(run_id),
                "stage_dir": str(stage),
                "task": dict(payload),
            }
            if config:
                data["config"] = dict(config)
            # Inputs are always server-created descriptors.  Keep this field
            # separate from the opaque engine task so workers can enforce the
            # path/hash boundary without exposing storage paths to callers.
            descriptors = inputs if inputs is not None else input_descriptors
            if descriptors is not None:
                if isinstance(descriptors, Mapping):
                    data["inputs"] = dict(descriptors)
                else:
                    data["inputs"] = [dict(item) for item in descriptors]
            with self._state_lock:
                self._status.state = "busy"
                self._status.active_run_id = run_id
            try:
                self._send(make_message(MessageType.EXECUTE, request_id=request_id, payload=data))
                response = self._wait_for(request_id, {MessageType.RESULT, MessageType.CANCELLED}, timeout=timeout or self.request_timeout, progress_callback=progress_callback)
                self._set_state("ready")
                with self._state_lock:
                    self._status.active_run_id = None
                return dict(response.payload)
            except ProtocolError as exc:
                if isinstance(exc, (ProtocolEOFError, WorkerCrashError)):
                    failure_state = "crashed"
                elif isinstance(exc, WorkerSupervisorError):
                    # An ERROR reply is request-scoped; unless the channel
                    # itself failed, keep a healthy resident worker ready for
                    # subsequent requests.
                    failure_state = "ready"
                else:
                    failure_state = "unavailable"
                self._set_state(failure_state, error=exc)
                with self._state_lock:
                    self._status.active_run_id = None
                if isinstance(exc, (ProtocolTimeoutError, ProtocolMalformedError, ProtocolEOFError)):
                    self._terminate_process()
                # A request-scoped ERROR reply means the child is still alive
                # and ready (for example an invalid ACE task or an unsupported
                # cover range).  Restart only after an actual channel/process
                # failure; otherwise a bad request needlessly reloads a
                # multi-gigabyte model and obscures the actionable error.
                if (
                    failure_state == "crashed"
                    and self.auto_restart
                    and self._status.restart_count < self.max_restarts
                ):
                    self.restart()
                raise

    def cancel(self, run_id: str, *, force: bool = False, timeout: float | None = None) -> dict[str, Any]:
        # Cancellation must be able to run concurrently with ``execute``;
        # waiting for the supervisor request lock here would serialize until
        # the child has already finished.  The send lock is sufficient for
        # framing, while the execute waiter consumes the corresponding
        # CANCELLED response on its own request id.
        process = self._process
        if process is None or process.poll() is not None:
            raise WorkerCancelError("runtime worker is not running")
        active = self.status.active_run_id
        if active is None or str(active) != str(run_id):
            raise WorkerCancelError("requested run is not active", details={"run_id": run_id, "active_run_id": active})
        capabilities = self.status.capabilities
        if force and not bool(capabilities.get("supports_terminate", False)):
            raise WorkerCancelError(
                "runtime worker does not advertise safe termination",
                details={"run_id": run_id, "supports_terminate": False},
            )
        request_id = new_request_id("cancel")
        try:
            self._send(make_message(MessageType.CANCEL, request_id=request_id, payload={"run_id": run_id, "force": bool(force)}))
        except ProtocolError:
            if not force:
                raise
        if force:
            # A force request is an explicit opt-in to terminate when the
            # cooperative acknowledgement cannot be observed.  Do not kill
            # immediately; give the child a short grace window first.
            grace = max(0.05, min(float(timeout or self.shutdown_timeout), 1.0))
            time.sleep(grace)
            if self.status.active_run_id == run_id and process.poll() is None:
                self._terminate_process()
                with self._state_lock:
                    self._status.active_run_id = None
                self._set_state("crashed", error=WorkerCrashError("worker terminated for cancellation"))
                return {"cancelled": True, "terminated": True, "run_id": run_id}
        return {"cancelled": True, "accepted": True, "run_id": run_id, "cooperative": True}

    def restart(self) -> dict[str, Any]:
        with self._request_lock:
            with self._state_lock:
                if self._status.restart_count >= self.max_restarts:
                    raise WorkerUnavailableError("runtime worker restart limit reached", details={"max_restarts": self.max_restarts})
                self._status.restart_count += 1
            self._terminate_process()
            return self.start()

    def _terminate_process(self) -> None:
        process = self._process
        if process is None:
            return
        process_pid = process.pid
        self._process = None
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=self.shutdown_timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=self.shutdown_timeout)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=0.5)
        self._stdout_thread = None
        self._stderr_thread = None
        with self._state_lock:
            self._status.last_pid = process_pid
            self._status.exit_code = process.returncode
            self._status.pid = None

    def stop(self) -> dict[str, Any]:
        with self._request_lock:
            process = self._process
            if process is None:
                self._set_state("stopped")
                return self.status_dict()
            try:
                if process.poll() is None and self.status.state in {"ready", "busy", "loading"}:
                    request_id = new_request_id("shutdown")
                    try:
                        self._send(make_message(MessageType.SHUTDOWN, request_id=request_id, payload={}))
                        self._wait_for(request_id, {MessageType.SHUTDOWN_ACK}, timeout=self.shutdown_timeout)
                    except ProtocolError:
                        pass
            finally:
                self._terminate_process()
                with self._state_lock:
                    self._status.state = "stopped"
                    self._status.pid = None
                    self._status.active_run_id = None
            return self.status_dict()

    shutdown = stop

    # Explicit names make lifecycle use self-documenting without changing the
    # compact start/stop API used by the control plane.
    start_worker = start
    stop_worker = stop
    status_snapshot = status_dict

    def close(self) -> None:
        self._closed = True
        self.stop()


__all__ = [
    "WorkerSupervisorError",
    "WorkerUnavailableError",
    "WorkerCrashError",
    "WorkerCancelError",
    "WorkerBusyError",
    "WorkerStatus",
    "WorkerSupervisor",
]
