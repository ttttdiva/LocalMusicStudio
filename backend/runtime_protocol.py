"""Versioned JSON-lines protocol used by process-isolated runtime workers.

The control plane is deliberately independent of any engine implementation.
Workers write *only* protocol messages to stdout; diagnostic output belongs on
stderr and is captured by :mod:`worker_supervisor`.  Every message carries a
version and request id so malformed input, EOF, and stale replies can be
reported as structured failures instead of leaving a request blocked forever.
"""

from __future__ import annotations

import json
import secrets
from enum import Enum
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, ValidationError, field_validator, model_validator

from .errors import BackendError


PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 4 * 1024 * 1024


class ProtocolError(BackendError):
    """A protocol or worker lifecycle failure with a stable machine code."""

    code = "runtime_protocol_error"

    status_code = 503

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)


class ProtocolEOFError(ProtocolError):
    code = "runtime_worker_eof"


class ProtocolTimeoutError(ProtocolError):
    code = "runtime_protocol_timeout"


class ProtocolIdentityError(ProtocolError):
    code = "runtime_identity_mismatch"


class ProtocolMalformedError(ProtocolError):
    code = "runtime_protocol_malformed"


class MessageType(str, Enum):
    HELLO = "hello"
    HELLO_ACK = "hello_ack"
    READY = "ready"
    LOAD = "load"
    LOADED = "loaded"
    UNLOAD = "unload"
    UNLOADED = "unloaded"
    EXECUTE = "execute"
    PROGRESS = "progress"
    RESULT = "result"
    ERROR = "error"
    CANCEL = "cancel"
    CANCELLED = "cancelled"
    SHUTDOWN = "shutdown"
    SHUTDOWN_ACK = "shutdown_ack"
    ACK = "ack"


# Stable aliases for callers that prefer the longer protocol-oriented names.
RuntimeMessageType = MessageType


class _Payload(BaseModel):
    """Base for per-message payloads; command fields are closed-world."""

    model_config = ConfigDict(extra="forbid")


class HelloPayload(_Payload):
    engine_id: StrictStr
    profile_id: StrictStr
    adapter_id: StrictStr
    protocol_version: StrictInt = Field(default=PROTOCOL_VERSION, ge=1)
    worker_kind: StrictStr | None = None
    python_version: StrictStr | None = None
    python_executable: StrictStr | None = None
    runtime_identity: dict[str, Any] = Field(default_factory=dict)
    capabilities: dict[str, Any] = Field(default_factory=dict)


class ReadyPayload(_Payload):
    ok: StrictBool | None = None
    engine_id: StrictStr | None = None
    profile_id: StrictStr | None = None
    adapter_id: StrictStr | None = None
    protocol_version: StrictInt | None = Field(default=None, ge=1)
    python_version: StrictStr | None = None
    python_executable: StrictStr | None = None
    runtime_identity: dict[str, Any] = Field(default_factory=dict)
    capabilities: dict[str, Any] = Field(default_factory=dict)


class HelloAckPayload(_Payload):
    protocol_version: StrictInt = Field(default=PROTOCOL_VERSION, ge=1)


class LoadPayload(_Payload):
    engine_id: StrictStr | None = None
    runtime_profile: dict[str, Any] | None = None
    installation: dict[str, Any] | None = None
    # Server-resolved immutable model-adapter binding.  The adapter snapshot
    # is intentionally a typed nested object rather than an arbitrary command
    # or path field; workers must revalidate its managed digest/base identity
    # before loading it.  ``adapter`` remains an additive alias for older
    # embedders, but new control-plane calls use ``adapter_snapshot``.
    adapter_snapshot: dict[str, Any] | None = None
    adapter: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    components: dict[str, Any] | None = None
    component_installations: dict[str, Any] | None = None

    @model_validator(mode="after")
    def normalize_adapter_snapshot(self) -> "LoadPayload":
        if self.adapter_snapshot is None and self.adapter is not None:
            self.adapter_snapshot = dict(self.adapter)
        elif self.adapter_snapshot is not None and self.adapter is not None:
            if self.adapter_snapshot != self.adapter:
                raise ValueError("adapter and adapter_snapshot must match when both are supplied")
        return self


class LoadedPayload(_Payload):
    loaded: StrictBool = True
    pid: StrictInt | None = None
    engine_id: StrictStr | None = None
    profile_id: StrictStr | None = None
    runtime_identity: dict[str, Any] = Field(default_factory=dict)


class UnloadPayload(_Payload):
    reason: StrictStr | None = None
    config: dict[str, Any] | None = None


class UnloadedPayload(_Payload):
    loaded: StrictBool = False
    pid: StrictInt | None = None


class ExecutePayload(_Payload):
    run_id: StrictStr
    stage_dir: StrictStr
    # Engine-specific task/config fields intentionally remain opaque nested
    # dictionaries.  Unknown command-level fields are rejected.
    task: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    # Input descriptors are created by the control plane after it has copied
    # committed Artifact bytes into the private run staging directory.  They
    # deliberately contain only relative paths plus integrity metadata; an
    # engine worker must never receive a caller-controlled absolute path.
    inputs: dict[str, Any] | list[dict[str, Any]] = Field(default_factory=dict)
    # Transitional spelling accepted for embedders that used the more
    # explicit name while the W5 contract was being finalized.  Workers read
    # ``inputs`` first and fall back to this alias.
    input_descriptors: dict[str, Any] | list[dict[str, Any]] | None = None


class ProgressPayload(_Payload):
    run_id: StrictStr
    step: StrictInt | None = Field(default=None, ge=0)
    steps: StrictInt | None = Field(default=None, ge=1)
    fraction: float | None = Field(default=None, ge=0, le=1)
    message: StrictStr | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class ResultPayload(_Payload):
    run_id: StrictStr
    manifest: dict[str, Any]
    effective_compute: dict[str, Any] = Field(default_factory=dict)
    # Additive generic execution fields.  Legacy workers omit these and the
    # control plane supplies conservative fallbacks.
    effective_payload: dict[str, Any] = Field(default_factory=dict)
    warnings: list[Any] = Field(default_factory=list)


class ErrorPayload(_Payload):
    code: StrictStr
    message: StrictStr
    run_id: StrictStr | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CancelPayload(_Payload):
    run_id: StrictStr
    force: StrictBool = False


class CancelledPayload(_Payload):
    run_id: StrictStr
    cancelled: StrictBool = True
    accepted: StrictBool | None = None
    cooperative: StrictBool | None = None
    terminated: StrictBool | None = None


class ShutdownPayload(_Payload):
    reason: StrictStr | None = None
    config: dict[str, Any] | None = None


class ShutdownAckPayload(_Payload):
    shutdown: StrictBool = True


class AckPayload(_Payload):
    acknowledged: StrictBool = True


_PAYLOAD_MODELS: dict[MessageType, type[_Payload]] = {
    MessageType.HELLO: HelloPayload,
    MessageType.HELLO_ACK: HelloAckPayload,
    MessageType.READY: ReadyPayload,
    MessageType.LOAD: LoadPayload,
    MessageType.LOADED: LoadedPayload,
    MessageType.UNLOAD: UnloadPayload,
    MessageType.UNLOADED: UnloadedPayload,
    MessageType.EXECUTE: ExecutePayload,
    MessageType.PROGRESS: ProgressPayload,
    MessageType.RESULT: ResultPayload,
    MessageType.ERROR: ErrorPayload,
    MessageType.CANCEL: CancelPayload,
    MessageType.CANCELLED: CancelledPayload,
    MessageType.SHUTDOWN: ShutdownPayload,
    MessageType.SHUTDOWN_ACK: ShutdownAckPayload,
    MessageType.ACK: AckPayload,
}


class ProtocolMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=PROTOCOL_VERSION, ge=1)
    type: MessageType
    request_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("request_id must be a non-empty string or null")
        return value

    @model_validator(mode="after")
    def validate_typed_payload(self) -> "ProtocolMessage":
        payload_model = _PAYLOAD_MODELS.get(self.type)
        if payload_model is None:
            raise ValueError(f"unsupported runtime protocol message type: {self.type}")
        try:
            validated = payload_model.model_validate(self.payload)
        except ValidationError:
            # Keep pydantic's details for callers that use model_validate
            # directly; encode/decode convert this to ProtocolMalformedError.
            raise
        self.payload = validated.model_dump(mode="json", exclude_none=True)
        return self


RuntimeProtocolMessage = ProtocolMessage


def new_request_id(prefix: str = "req") -> str:
    """Generate an opaque request id safe to put in logs and filenames."""

    return f"{prefix}-{secrets.token_hex(12)}"


def make_message(
    message_type: MessageType | str,
    *,
    request_id: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> ProtocolMessage:
    try:
        kind = MessageType(message_type)
    except (TypeError, ValueError) as exc:
        raise ProtocolMalformedError(
            "unknown runtime protocol message type",
            details={"type": str(message_type)},
        ) from exc
    try:
        return ProtocolMessage(
            version=PROTOCOL_VERSION,
            type=kind,
            request_id=request_id,
            payload=dict(payload or {}),
        )
    except ProtocolError:
        raise
    except (ValidationError, TypeError, ValueError) as exc:
        raise ProtocolMalformedError(
            "runtime protocol message has an invalid payload",
            details={"type": kind.value},
        ) from exc


def encode_message(message: ProtocolMessage | Mapping[str, Any]) -> bytes:
    """Encode one protocol message as exactly one UTF-8 JSON line."""

    try:
        value = (
            message
            if isinstance(message, ProtocolMessage)
            else ProtocolMessage.model_validate(message)
        )
        if value.version != PROTOCOL_VERSION:
            raise ProtocolMalformedError(
                "unsupported runtime protocol version",
                details={"version": value.version, "supported": PROTOCOL_VERSION},
            )
        raw = json.dumps(
            value.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except ProtocolError:
        raise
    except Exception as exc:  # pydantic/json errors become stable protocol errors
        raise ProtocolMalformedError("runtime protocol message is not encodable") from exc
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolMalformedError(
            "runtime protocol message exceeds size limit",
            details={"size_bytes": len(raw), "max_bytes": MAX_MESSAGE_BYTES},
        )
    return raw + b"\n"


def decode_message(raw: bytes | str) -> ProtocolMessage:
    """Decode and validate one complete JSON line."""

    if isinstance(raw, bytes):
        if len(raw) > MAX_MESSAGE_BYTES + 1:
            raise ProtocolMalformedError(
                "runtime protocol message exceeds size limit",
                details={"size_bytes": len(raw), "max_bytes": MAX_MESSAGE_BYTES},
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolMalformedError("runtime protocol message is not UTF-8") from exc
    elif isinstance(raw, str):
        if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES + 1:
            raise ProtocolMalformedError("runtime protocol message exceeds size limit")
        text = raw
    else:
        raise ProtocolMalformedError("runtime protocol input must be bytes or text")
    text = text.strip()
    if not text:
        raise ProtocolMalformedError("runtime protocol message is empty")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolMalformedError(
            "runtime protocol message is not valid JSON",
            details={"line": text[:256]},
        ) from exc
    if not isinstance(value, dict):
        raise ProtocolMalformedError("runtime protocol message must be a JSON object")
    try:
        message = ProtocolMessage.model_validate(value)
    except Exception as exc:
        raise ProtocolMalformedError(
            "runtime protocol message has an invalid shape"
        ) from exc
    if message.version != PROTOCOL_VERSION:
        raise ProtocolMalformedError(
            "unsupported runtime protocol version",
            details={"version": message.version, "supported": PROTOCOL_VERSION},
        )
    return message


def validate_identity(
    payload: Mapping[str, Any],
    *,
    engine_id: str,
    profile_id: str,
    adapter_id: str | None = None,
) -> None:
    """Ensure a worker handshake identifies the selected runtime binding."""

    observed_engine = payload.get("engine_id")
    observed_profile = payload.get("profile_id")
    observed_adapter = payload.get("adapter_id")
    if (
        observed_engine != engine_id
        or observed_profile != profile_id
        or (adapter_id is not None and observed_adapter != adapter_id)
    ):
        raise ProtocolIdentityError(
            "runtime worker identity does not match the selected profile",
            details={
                "expected_engine_id": engine_id,
                "expected_profile_id": profile_id,
                "expected_adapter_id": adapter_id,
                "observed_engine_id": observed_engine,
                "observed_profile_id": observed_profile,
                "observed_adapter_id": observed_adapter,
            },
        )


__all__ = [
    "PROTOCOL_VERSION",
    "MAX_MESSAGE_BYTES",
    "ProtocolError",
    "ProtocolEOFError",
    "ProtocolTimeoutError",
    "ProtocolIdentityError",
    "ProtocolMalformedError",
    "MessageType",
    "RuntimeMessageType",
    "HelloPayload",
    "ReadyPayload",
    "HelloAckPayload",
    "LoadPayload",
    "LoadedPayload",
    "UnloadPayload",
    "UnloadedPayload",
    "ExecutePayload",
    "ProgressPayload",
    "ResultPayload",
    "ErrorPayload",
    "CancelPayload",
    "CancelledPayload",
    "ShutdownPayload",
    "ShutdownAckPayload",
    "AckPayload",
    "ProtocolMessage",
    "RuntimeProtocolMessage",
    "new_request_id",
    "make_message",
    "encode_message",
    "decode_message",
    "validate_identity",
]
