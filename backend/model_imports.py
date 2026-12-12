"""Secure handoff/import of ACE-Step PEFT-LoRA adapter directories.

The control plane accepts *one* very small, data-only handoff format.  An
adapter directory is read only from the server-owned ``model_import_roots``
``inbox`` area and is copied into a content-addressed managed directory before
it is registered in the domain store.  No worker command, model path, Python
module, or serialized Torch object is accepted by this module.

This module deliberately does not import PEFT, Torch, safetensors, or any
other ML dependency.  ``adapter_model.safetensors`` is treated as opaque bytes
and ``adapter_config.json`` is parsed only to verify ``peft_type == LORA``.
Filesystem paths found in that JSON (for example ``base_model_name_or_path``)
are never used.
"""

from __future__ import annotations

import errno
import hashlib
import inspect
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from .errors import BackendError, InvalidRequestError


IMPORT_SCHEMA_VERSION = 1
"""Version of the canonical adapter manifest."""

ACE_ENGINE_ID = "ace-step-1.5"
"""Only ACE-Step is allowed to consume imported PEFT-LoRA assets."""

ACE_XL_INSTALLATION_ID = f"{ACE_ENGINE_ID}.xl-sft"
"""Default ACE-Step base installation for imported adapters."""

DEFAULT_MODEL_IMPORT_ROOT = Path("data") / "model-import-inbox"
DEFAULT_MODEL_IMPORT_ROOTS = (DEFAULT_MODEL_IMPORT_ROOT,)
DEFAULT_MODEL_IMPORTS_ENV_VAR = "LOCALMUSICSTUDIO_MODEL_IMPORT_ROOTS"
MODEL_IMPORT_ROOTS_ENV_VAR = DEFAULT_MODEL_IMPORTS_ENV_VAR

REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors")
IGNORED_FILES = frozenset({"training_state.pt"})
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".pt",
        ".pth",
        ".bin",
        ".py",
        ".pyc",
        ".sh",
        ".bat",
        ".cmd",
        ".ps1",
        ".dll",
        ".so",
        ".dylib",
        ".exe",
    }
)

# Limits are intentionally conservative.  They are constructor arguments so a
# deployment can tighten them and tests can exercise bounded-file behaviour
# without allocating a multi-gigabyte fixture.
DEFAULT_MAX_CONFIG_BYTES = 1 * 1024 * 1024
DEFAULT_MAX_ADAPTER_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = DEFAULT_MAX_ADAPTER_BYTES + DEFAULT_MAX_CONFIG_BYTES
DEFAULT_MAX_JSON_DEPTH = 32
DEFAULT_MAX_JSON_ITEMS = 4096
DEFAULT_MAX_JSON_STRING_BYTES = 256 * 1024
DEFAULT_HASH_CHUNK_BYTES = 1024 * 1024


class ModelImportError(BackendError):
    """Safe, structured failure raised by :class:`ModelImportService`."""

    code = "model_import_failed"
    status_code = 422
    default_message = "The model adapter could not be imported."


class ModelImportRejected(ModelImportError):
    """The handoff did not satisfy the allowlisted import contract."""

    code = "model_import_rejected"


class ModelImportTooLarge(ModelImportRejected):
    code = "model_import_too_large"


class ModelImportDigestMismatch(ModelImportRejected):
    code = "model_import_digest_mismatch"


class ModelImportRegistrationError(ModelImportError):
    code = "model_import_registration_failed"
    status_code = 500


# Friendly aliases used by callers that prefer a more explicit name.
AdapterImportError = ModelImportError
AdapterImportRejected = ModelImportRejected
ModelAdapterImportError = ModelImportError


@dataclass(frozen=True, slots=True)
class ImportLimits:
    """Hard limits applied before bytes are parsed or copied."""

    max_config_bytes: int = DEFAULT_MAX_CONFIG_BYTES
    max_adapter_bytes: int = DEFAULT_MAX_ADAPTER_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    max_json_depth: int = DEFAULT_MAX_JSON_DEPTH
    max_json_items: int = DEFAULT_MAX_JSON_ITEMS
    max_json_string_bytes: int = DEFAULT_MAX_JSON_STRING_BYTES
    hash_chunk_bytes: int = DEFAULT_HASH_CHUNK_BYTES

    def __post_init__(self) -> None:
        for name in (
            "max_config_bytes",
            "max_adapter_bytes",
            "max_total_bytes",
            "max_json_depth",
            "max_json_items",
            "max_json_string_bytes",
            "hash_chunk_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_total_bytes < self.max_config_bytes:
            raise ValueError("max_total_bytes must include max_config_bytes")


@dataclass(frozen=True, slots=True)
class ImportedAdapter:
    """Safe public result returned after a successful import.

    ``managed_relpath`` is relative to the service's managed root.  The
    source path and absolute managed path are intentionally not exposed.
    """

    schema_version: int
    asset_id: str
    installation_id: str
    base_installation_id: str
    engine_id: str
    model_id: str
    format: str
    content_sha256: str
    manifest_sha256: str
    size_bytes: int
    managed_relpath: str
    files: tuple[dict[str, Any], ...]
    adapter_model_sha256: str | None = None
    pinned_revision: str | None = None
    observed_revision: str | None = None
    license: str | None = None
    origin: dict[str, Any] = field(default_factory=lambda: {"status": "unknown", "locator": None})
    license_provenance: dict[str, Any] = field(default_factory=lambda: {"status": "unknown", "spdx_id": None, "name": None, "url": None})

    @property
    def digest(self) -> str:
        """Compatibility alias for callers that call the manifest digest ``digest``."""

        return self.manifest_sha256

    def to_dict(self) -> dict[str, Any]:
        # Build a fresh JSON-shaped mapping.  Never add source_locator or
        # arbitrary store fields here: this is safe to return from an API.
        return {
            "schema_version": self.schema_version,
            "asset_id": self.asset_id,
            "installation_id": self.installation_id,
            "base_installation_id": self.base_installation_id,
            "engine_id": self.engine_id,
            "model_id": self.model_id,
            "format": self.format,
            "content_sha256": self.content_sha256,
            "manifest_sha256": self.manifest_sha256,
            "digest": self.manifest_sha256,
            "adapter_model_sha256": self.adapter_model_sha256,
            "size_bytes": self.size_bytes,
            "managed_relpath": self.managed_relpath,
            "files": [dict(item) for item in self.files],
            "manifest": {"schema_version": self.schema_version, "files": [dict(item) for item in self.files]},
            "pinned_revision": self.pinned_revision,
            "observed_revision": self.observed_revision,
            "license": self.license,
            "origin": dict(self.origin),
            "license_provenance": dict(self.license_provenance),
        }


# A few callers use ``ModelImportResult`` as the return type name.
ModelImportResult = ImportedAdapter
ImportResult = ImportedAdapter


def _safe_digest(value: Any, *, field_name: str = "sha256") -> str:
    if not isinstance(value, str):
        raise ModelImportRejected(f"{field_name} must be a SHA-256 hex digest")
    digest = value.strip().lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ModelImportRejected(f"{field_name} must be a SHA-256 hex digest")
    return digest


def _safe_identifier(value: Any, *, field_name: str, allow_dots: bool = True) -> str:
    if not isinstance(value, str):
        raise ModelImportRejected(f"{field_name} must be a non-empty identifier")
    value = value.strip()
    if not value or len(value) > 512 or "\x00" in value:
        raise ModelImportRejected(f"{field_name} is invalid")
    # IDs become SQLite/domain identifiers, never paths or commands.  Reject
    # separators and shell/control characters while retaining dotted ACE IDs,
    # UUIDs, and Hugging Face-style model IDs when explicitly supplied.
    if any(char in value for char in ("/", "\\", "\r", "\n", "\t")):
        if field_name == "model_id":
            # Model IDs may contain one slash (e.g. ACE-Step/foo), but still
            # cannot be a filesystem path.
            if value.count("/") != 1 or value.startswith("/") or value.endswith("/"):
                raise ModelImportRejected(f"{field_name} is invalid")
        else:
            raise ModelImportRejected(f"{field_name} is invalid")
    if not allow_dots and "." in value:
        raise ModelImportRejected(f"{field_name} is invalid")
    return value


def _is_reparse_point(path: Path, st: os.stat_result | None = None) -> bool:
    """Return whether ``path`` is a symlink/junction/reparse point.

    ``Path.is_symlink`` catches ordinary POSIX/Windows symlinks.  On Windows,
    junctions and mount points are represented by the reparse-point attribute
    and may report as ordinary directories, so inspect ``st_file_attributes``
    as well.  The attribute check is harmless on POSIX where it is absent.
    """

    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        if st is None:
            st = path.lstat()
    except OSError:
        return True
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _lstat_no_reparse(path: Path, *, what: str) -> os.stat_result:
    try:
        result = path.lstat()
    except (OSError, ValueError) as exc:
        raise ModelImportRejected(f"{what} is not accessible") from exc
    if _is_reparse_point(path, result):
        raise ModelImportRejected(f"{what} must not contain a symlink or reparse point")
    return result


def _absolute_path(value: str | os.PathLike[str], *, what: str) -> Path:
    try:
        path = Path(value).expanduser()
    except (TypeError, ValueError) as exc:
        raise ModelImportRejected(f"{what} is invalid") from exc
    if not path.is_absolute():
        # Relative source paths are ambiguous at an API boundary.  The
        # configured roots themselves may be relative (they resolve against
        # the repository), but a submitted handoff must be absolute.
        raise ModelImportRejected(f"{what} must be an absolute local path")
    return path


def _validate_root(root: Path) -> Path:
    """Resolve and validate one server-owned import root."""

    try:
        root = root.expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        raw_root = root
        # Check the configured spelling before resolving it; otherwise a
        # symlinked root would be silently replaced by its target and accepted
        # as server-owned.
        current = Path(raw_root.anchor) if raw_root.anchor else Path()
        for part in raw_root.parts[1:] if raw_root.anchor else raw_root.parts:
            current = current / part
            if current.exists() or current.is_symlink():
                _lstat_no_reparse(current, what="model import root")
        root = raw_root.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelImportRejected("model import root is invalid") from exc
    # Do not silently follow a configured symlink/junction.  A root can be
    # created by the service, but its existing ancestors are checked first.
    current = root.anchor and Path(root.anchor) or Path()
    for part in root.parts[1:] if root.anchor else root.parts:
        current = current / part
        if current.exists():
            _lstat_no_reparse(current, what="model import root")
    try:
        root.mkdir(parents=True, exist_ok=True)
        _lstat_no_reparse(root, what="model import root")
    except OSError as exc:
        raise ModelImportRejected("model import root is unavailable") from exc
    return root


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _validate_source(source_value: str | os.PathLike[str], roots: Sequence[Path]) -> tuple[Path, Path]:
    source = _absolute_path(source_value, what="adapter source")
    # Check lexical path components before resolve: resolving first would
    # make a symlink appear safely contained and hide the exact violation.
    # Walking the submitted path itself (rather than deriving a relative path
    # from string components) also handles Windows 8.3 aliases/case-folding.
    current = Path(source.anchor) if source.anchor else Path()
    for part in source.parts[1:] if source.anchor else source.parts:
        current = current / part
        if current.exists() or current.is_symlink():
            _lstat_no_reparse(current, what="adapter source")
    for root in roots:
        # Deployments may configure either a parent root (with a conventional
        # ``inbox`` child) or the inbox directory itself.  Both remain
        # server-owned allowlists; no arbitrary sibling such as ``managed``
        # is accepted when the configured root is a parent.
        inbox_candidates = [root / "inbox"]
        if root.name.lower() in {"inbox", "model-import-inbox", "model_import_inbox"}:
            inbox_candidates.insert(0, root)
        for inbox in inbox_candidates:
            # ``inbox`` is service-owned.  Create it only after checking root;
            # an existing junction/symlink must never be followed.
            if inbox.exists():
                _lstat_no_reparse(inbox, what="model import inbox")
            else:
                try:
                    inbox.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise ModelImportRejected("model import inbox is unavailable") from exc
                _lstat_no_reparse(inbox, what="model import inbox")
            try:
                resolved_inbox = inbox.resolve(strict=True)
                resolved_source = source.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ModelImportRejected("adapter source is missing") from exc
            if not _path_is_within(resolved_source, resolved_inbox) or resolved_source == resolved_inbox:
                continue
            try:
                source_stat = resolved_source.stat()
            except OSError as exc:
                raise ModelImportRejected("adapter source is not accessible") from exc
            if not stat.S_ISDIR(source_stat.st_mode):
                raise ModelImportRejected("adapter source must be a directory")
            # Re-check the submitted path itself after resolution to close the
            # common source-swap race before enumerating files.
            _lstat_no_reparse(source, what="adapter source")
            return resolved_source, root
    raise ModelImportRejected("adapter source is outside the import inbox")


def _read_bounded(
    path: Path,
    maximum: int,
    *,
    what: str,
    chunk_size: int,
    retain: bool = True,
) -> tuple[bytes | None, str, int]:
    """Read and hash one regular file without ever exceeding ``maximum``."""

    try:
        initial = _lstat_no_reparse(path, what=what)
    except ModelImportError:
        raise
    if not stat.S_ISREG(initial.st_mode):
        raise ModelImportRejected(f"{what} must be a regular file")
    if int(initial.st_size) > maximum:
        raise ModelImportTooLarge(f"{what} exceeds the configured size limit")
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    try:
        # O_NOFOLLOW is available on POSIX.  It is intentionally best-effort
        # on Windows, where the lstat/fstat checks below cover reparse swaps.
        flags = os.O_RDONLY
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(path), flags | nofollow)
        with os.fdopen(fd, "rb", closefd=True) as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > maximum:
                    raise ModelImportTooLarge(f"{what} exceeds the configured size limit")
                digest.update(chunk)
                if retain:
                    chunks.append(chunk)
            final = os.fstat(handle.fileno())
    except ModelImportError:
        raise
    except (OSError, ValueError) as exc:
        raise ModelImportRejected(f"{what} could not be read") from exc
    if _is_reparse_point(path) or not stat.S_ISREG(final.st_mode):
        raise ModelImportRejected(f"{what} changed while it was read")
    if int(final.st_size) != total or int(initial.st_size) != total:
        raise ModelImportRejected(f"{what} changed while it was read")
    return (b"".join(chunks) if retain else None), digest.hexdigest(), total


def _copy_file_chunked(
    source: Path,
    destination: Path,
    *,
    maximum: int,
    chunk_size: int,
) -> tuple[str, int]:
    """Copy one opaque file with bounded memory and a streaming hash."""

    try:
        initial = _lstat_no_reparse(source, what="adapter source file")
    except ModelImportError:
        raise
    if not stat.S_ISREG(initial.st_mode):
        raise ModelImportRejected("adapter source file must be regular")
    if int(initial.st_size) > maximum:
        raise ModelImportTooLarge("adapter source file exceeds the configured size limit")
    digest = hashlib.sha256()
    total = 0
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(source), flags)
        with os.fdopen(fd, "rb", closefd=True) as handle, destination.open("wb") as output:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > maximum:
                    raise ModelImportTooLarge("adapter source file exceeds the configured size limit")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            try:
                os.fsync(output.fileno())
            except OSError:
                pass
            final = os.fstat(handle.fileno())
    except ModelImportError:
        raise
    except OSError as exc:
        raise ModelImportRejected("adapter source file could not be copied") from exc
    if _is_reparse_point(source) or not stat.S_ISREG(final.st_mode) or int(final.st_size) != total:
        raise ModelImportRejected("adapter source file changed while it was copied")
    if int(initial.st_size) != total:
        raise ModelImportRejected("adapter source file changed while it was copied")
    return digest.hexdigest(), total


def _hash_file(path: Path, *, chunk_size: int, maximum: int | None = None) -> tuple[str, int]:
    """Hash a managed file in chunks and optionally enforce a limit."""

    try:
        initial = _lstat_no_reparse(path, what="managed adapter file")
    except ModelImportError:
        raise
    if not stat.S_ISREG(initial.st_mode):
        raise ModelImportRejected("managed adapter file must be regular")
    if maximum is not None and int(initial.st_size) > maximum:
        raise ModelImportTooLarge("managed adapter file exceeds the configured size limit")
    digest = hashlib.sha256()
    total = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if maximum is not None and total > maximum:
                    raise ModelImportTooLarge("managed adapter file exceeds the configured size limit")
                digest.update(chunk)
            final = os.fstat(handle.fileno())
    except ModelImportError:
        raise
    except OSError as exc:
        raise ModelImportRejected("managed adapter file could not be read") from exc
    if _is_reparse_point(path) or not stat.S_ISREG(final.st_mode) or int(final.st_size) != total:
        raise ModelImportRejected("managed adapter file changed while it was read")
    return digest.hexdigest(), total


def _directory_content_digest(
    directory: Path,
    relative_paths: Sequence[str],
    *,
    chunk_size: int,
    maximum: int,
) -> str:
    """Compute the ACE worker's deterministic directory content digest.

    The worker treats a managed adapter directory as opaque bytes prefixed by
    each sorted relative filename (``path + NUL + bytes``).  Keeping that
    digest separate from the canonical manifest digest lets the runtime verify
    content while ``observed_revision`` remains the manifest identity.
    """

    digest = hashlib.sha256()
    for relative in sorted(relative_paths):
        path = directory / relative
        _lstat_no_reparse(path, what="adapter file")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            with path.open("rb") as handle:
                total = 0
                while True:
                    chunk = handle.read(chunk_size)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > maximum:
                        raise ModelImportTooLarge("adapter file exceeds the configured size limit")
                    digest.update(chunk)
        except ModelImportError:
            raise
        except OSError as exc:
            raise ModelImportRejected("adapter file could not be read") from exc
    return digest.hexdigest()


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value}")


def _json_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _validate_json_bounds(value: Any, *, limits: ImportLimits, depth: int = 0, items: list[int] | None = None) -> None:
    if items is None:
        items = [0]
    if depth > limits.max_json_depth:
        raise ModelImportRejected("adapter config JSON is too deeply nested")
    if isinstance(value, str):
        if len(value.encode("utf-8")) > limits.max_json_string_bytes:
            raise ModelImportRejected("adapter config JSON contains an oversized string")
        return
    if isinstance(value, Mapping):
        items[0] += len(value)
        if items[0] > limits.max_json_items:
            raise ModelImportRejected("adapter config JSON contains too many items")
        for key, child in value.items():
            if not isinstance(key, str):
                raise ModelImportRejected("adapter config JSON keys must be strings")
            _validate_json_bounds(child, limits=limits, depth=depth + 1, items=items)
        return
    if isinstance(value, list):
        items[0] += len(value)
        if items[0] > limits.max_json_items:
            raise ModelImportRejected("adapter config JSON contains too many items")
        for child in value:
            _validate_json_bounds(child, limits=limits, depth=depth + 1, items=items)


def _parse_adapter_config(payload: bytes, *, limits: ImportLimits) -> dict[str, Any]:
    if len(payload) > limits.max_config_bytes:
        raise ModelImportTooLarge("adapter_config.json exceeds the configured size limit")
    try:
        text = payload.decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=_json_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ModelImportRejected("adapter_config.json is malformed JSON") from exc
    if not isinstance(value, dict):
        raise ModelImportRejected("adapter_config.json must contain an object")
    try:
        _validate_json_bounds(value, limits=limits)
    except RecursionError as exc:
        raise ModelImportRejected("adapter config JSON is too deeply nested") from exc
    peft_type = value.get("peft_type")
    if not isinstance(peft_type, str) or peft_type.strip().upper() != "LORA":
        raise ModelImportRejected("adapter_config.json must declare peft_type=LORA")
    return value


def _canonical_manifest(files: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], bytes, str]:
    normalized: list[dict[str, Any]] = []
    for item in files:
        path = str(item.get("path") or "").replace("\\", "/")
        # Paths in this manifest are generated by the allowlist, but validate
        # again so callers cannot accidentally feed an unsafe record.
        pp = PurePosixPath(path)
        if not path or pp.is_absolute() or any(part in {"", ".", ".."} for part in pp.parts):
            raise ModelImportRejected("manifest path is invalid")
        if ":" in path or "\x00" in path:
            raise ModelImportRejected("manifest path is invalid")
        size = item.get("size_bytes", item.get("size"))
        try:
            size_int = int(size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelImportRejected("manifest file size is invalid") from exc
        if size_int < 0:
            raise ModelImportRejected("manifest file size is invalid")
        normalized.append({"path": pp.as_posix(), "size_bytes": size_int, "sha256": _safe_digest(item.get("sha256"))})
    normalized.sort(key=lambda item: item["path"])
    manifest: dict[str, Any] = {"schema_version": IMPORT_SCHEMA_VERSION, "files": normalized}
    encoded = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return manifest, encoded, hashlib.sha256(encoded).hexdigest()


def _safe_relative(value: str) -> str:
    value = str(value).replace("\\", "/")
    candidate = PurePosixPath(value)
    if not value or candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise ModelImportRejected("managed adapter path is invalid")
    if ":" in value or "\x00" in value:
        raise ModelImportRejected("managed adapter path is invalid")
    return candidate.as_posix()


def _validate_producer_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep optional producer provenance bounded and path/command-free."""

    def walk(item: Any, depth: int = 0) -> Any:
        if depth > 8:
            raise ModelImportRejected("producer metadata is too deeply nested")
        if isinstance(item, Path) or isinstance(item, os.PathLike):
            raise ModelImportRejected("producer metadata may not contain filesystem paths")
        if isinstance(item, Mapping):
            output: dict[str, Any] = {}
            for key, child in item.items():
                name = str(key)
                lowered = name.lower()
                if lowered in {"path", "source_path", "filesystem_path", "worker", "command", "executable"} or lowered.endswith("_path"):
                    raise ModelImportRejected("producer metadata may not contain paths or commands")
                output[name] = walk(child, depth + 1)
            return output
        if isinstance(item, (list, tuple)):
            return [walk(child, depth + 1) for child in item]
        if isinstance(item, (str, int, float, bool)) or item is None:
            return item
        raise ModelImportRejected("producer metadata must be JSON serializable")

    sanitized = walk(value)
    try:
        encoded = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModelImportRejected("producer metadata must be JSON serializable") from exc
    if len(encoded) > 64 * 1024:
        raise ModelImportRejected("producer metadata is too large")
    return sanitized


def _bounded_provenance_text(value: Any, *, field_name: str, maximum: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > maximum:
        raise ModelImportRejected(f"{field_name} must be a bounded non-empty string")
    if any(ord(char) < 32 for char in value):
        raise ModelImportRejected(f"{field_name} contains control characters")
    return value.strip()


def _normalize_origin(
    origin: Mapping[str, Any] | str | None,
    *,
    origin_status: str | None = None,
    origin_locator: str | None = None,
) -> dict[str, Any]:
    """Normalize explicit operator-declared origin without retaining source_path."""

    values: dict[str, Any] = {}
    if isinstance(origin, Mapping):
        values.update(_validate_producer_metadata(dict(origin)))
    elif isinstance(origin, str):
        values["locator"] = origin
    elif origin is not None:
        raise ModelImportRejected("origin metadata must be an object or string")
    if origin_locator is not None:
        values["locator"] = origin_locator
    status = origin_status or values.get("status")
    locator = values.get("locator") or values.get("id") or values.get("name")
    if status is None:
        status = "declared" if locator else "unknown"
    status = _bounded_provenance_text(str(status), field_name="origin.status", maximum=32).lower()
    if status not in {"declared", "unknown"}:
        raise ModelImportRejected("origin.status must be declared or unknown")
    if status == "unknown":
        return {"status": "unknown", "locator": None}
    locator_text = _bounded_provenance_text(locator, field_name="origin.locator")
    # Local source paths are not origin provenance.  URLs and repository/name
    # identifiers are allowed, but drive/UNC/absolute path spellings are not.
    if locator_text.startswith(("/", "\\")) or (len(locator_text) >= 2 and locator_text[1] == ":"):
        raise ModelImportRejected("origin.locator must not be a local filesystem path")
    return {"status": "declared", "locator": locator_text}


def _normalize_license(
    license_value: Mapping[str, Any] | str | None,
    *,
    license_status: str | None = None,
    license_spdx_id: str | None = None,
    license_name: str | None = None,
    license_url: str | None = None,
) -> dict[str, Any]:
    """Normalize explicit license provenance; never infer it from adapter config."""

    values: dict[str, Any] = {}
    if isinstance(license_value, Mapping):
        values.update(_validate_producer_metadata(dict(license_value)))
    elif isinstance(license_value, str):
        values["name"] = license_value
    elif license_value is not None:
        raise ModelImportRejected("license metadata must be an object or string")
    if license_spdx_id is not None:
        values["spdx_id"] = license_spdx_id
    if license_name is not None:
        values["name"] = license_name
    if license_url is not None:
        values["url"] = license_url
    status = license_status or values.get("status")
    has_declared = any(values.get(key) not in (None, "") for key in ("spdx_id", "name", "url"))
    if status is None:
        status = "declared" if has_declared else "unknown"
    status = _bounded_provenance_text(str(status), field_name="license.status", maximum=32).lower()
    if status not in {"declared", "unknown"}:
        raise ModelImportRejected("license.status must be declared or unknown")
    if status == "unknown":
        return {"status": "unknown", "spdx_id": None, "name": None, "url": None}
    result: dict[str, Any] = {"status": "declared", "spdx_id": None, "name": None, "url": None}
    if values.get("spdx_id") is not None:
        result["spdx_id"] = _bounded_provenance_text(values["spdx_id"], field_name="license.spdx_id", maximum=128)
    if values.get("name") is not None:
        result["name"] = _bounded_provenance_text(values["name"], field_name="license.name")
    if values.get("url") is not None:
        url = _bounded_provenance_text(values["url"], field_name="license.url")
        if not url.startswith(("https://", "http://")):
            raise ModelImportRejected("license.url must be an http(s) URL")
        result["url"] = url
    if result["spdx_id"] is None and result["name"] is None and result["url"] is None:
        raise ModelImportRejected("declared license requires spdx_id, name, or url")
    return result


class ModelImportService:
    """Validate, copy, and register one ACE-Step PEFT-LoRA adapter.

    ``store`` is expected to be a :class:`backend.domain_store.DomainStore`
    (or a narrow test double) exposing ``create_model_installation_asset`` /
    ``register_model_installation_asset``.  The service never launches a
    worker and never calls a command supplied by a caller.
    """

    def __init__(
        self,
        store: Any | None = None,
        *,
        model_import_roots: Iterable[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
        roots: Iterable[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
        managed_root: str | os.PathLike[str] | None = None,
        managed_asset_root: str | os.PathLike[str] | None = None,
        settings: Any | None = None,
        limits: ImportLimits | None = None,
        max_config_bytes: int | None = None,
        max_adapter_bytes: int | None = None,
        max_total_bytes: int | None = None,
        model_import_max_bytes: int | None = None,
        hash_chunk_bytes: int | None = None,
    ) -> None:
        self.store = store
        configured = model_import_roots if model_import_roots is not None else roots
        if configured is None and settings is not None:
            configured = getattr(settings, "model_import_roots", None)
        if configured is None:
            configured = os.getenv(DEFAULT_MODEL_IMPORTS_ENV_VAR)
        if configured is None:
            configured = (DEFAULT_MODEL_IMPORT_ROOT,)
        if isinstance(configured, (str, os.PathLike)):
            configured_values: list[str | os.PathLike[str]] = [configured]
        else:
            configured_values = list(configured)
        if not configured_values:
            raise ValueError("at least one model import root is required")
        self.roots = tuple(_validate_root(Path(value)) for value in configured_values)
        if managed_root is None:
            managed_root = managed_asset_root
        if managed_root is None:
            managed_root = self.roots[0] / "managed"
        try:
            managed = Path(managed_root).expanduser()
            if not managed.is_absolute():
                managed = self.roots[0] / managed
            raw_managed = managed
            current = Path(raw_managed.anchor) if raw_managed.anchor else Path()
            for part in raw_managed.parts[1:] if raw_managed.anchor else raw_managed.parts:
                current = current / part
                if current.exists() or current.is_symlink():
                    _lstat_no_reparse(current, what="managed model import root")
            managed = raw_managed.resolve(strict=False)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("managed model import root is invalid") from exc
        # The managed object store is a distinct server-owned root.  It is
        # commonly a sibling of the inbox (for example ``state/model-assets``
        # vs ``state/model-import-inbox``), so it need not be beneath the
        # allowlisted handoff root.  It is still required to be absolute,
        # created by this service, and free of reparse points below.
        # Validate/create destination without following an existing reparse
        # point.  ``managed`` may be configured outside ``inbox`` but remains
        # server-owned beneath the configured root.
        current = managed.anchor and Path(managed.anchor) or Path()
        for part in managed.parts[1:] if managed.anchor else managed.parts:
            current = current / part
            if current.exists():
                _lstat_no_reparse(current, what="managed model import root")
        managed.mkdir(parents=True, exist_ok=True)
        _lstat_no_reparse(managed, what="managed model import root")
        self.managed_root = managed
        if limits is None:
            limits = ImportLimits()
        if max_total_bytes is None:
            max_total_bytes = model_import_max_bytes
        overrides = {
            "max_config_bytes": max_config_bytes,
            "max_adapter_bytes": max_adapter_bytes,
            "max_total_bytes": max_total_bytes,
            "hash_chunk_bytes": hash_chunk_bytes,
        }
        if any(value is not None for value in overrides.values()):
            limits = ImportLimits(
                **{
                    field: (value if value is not None else getattr(limits, field))
                    for field, value in overrides.items()
                },
                max_json_depth=limits.max_json_depth,
                max_json_items=limits.max_json_items,
                max_json_string_bytes=limits.max_json_string_bytes,
            )
        self.limits = limits

    # ------------------------------------------------------------------
    # Public import surface
    # ------------------------------------------------------------------

    def import_adapter(
        self,
        source: str | os.PathLike[str] | None = None,
        *,
        source_path: str | os.PathLike[str] | None = None,
        engine_id: str = ACE_ENGINE_ID,
        base_installation_id: str = ACE_XL_INSTALLATION_ID,
        installation_id: str | None = None,
        asset_id: str | None = None,
        model_id: str | None = None,
        expected_sha256: str | None = None,
        expected_manifest_sha256: str | None = None,
        pinned_revision: str | None = None,
        producer: Mapping[str, Any] | None = None,
        origin: Mapping[str, Any] | str | None = None,
        origin_status: str | None = None,
        origin_locator: str | None = None,
        license: Mapping[str, Any] | str | None = None,
        license_status: str | None = None,
        license_spdx_id: str | None = None,
        license_name: str | None = None,
        license_url: str | None = None,
    ) -> dict[str, Any]:
        """Import one validated adapter and return a path-free JSON result.

        ``expected_sha256`` is accepted for either the opaque safetensors
        content hash or the canonical manifest hash.  Supporting both forms
        keeps handoff clients backwards-compatible while still requiring an
        exact 64-character digest match; ``expected_manifest_sha256`` can be
        used when a caller wants to disambiguate explicitly.
        """

        if source is None:
            source = source_path
        if source is None:
            raise ModelImportRejected("adapter source_path is required")

        engine = _safe_identifier(engine_id, field_name="engine_id")
        if engine != ACE_ENGINE_ID:
            raise ModelImportRejected("model adapter imports are restricted to ACE-Step")
        base_id = _safe_identifier(base_installation_id, field_name="base_installation_id")
        if "minimax" in base_id.lower():
            raise ModelImportRejected("MiniMax model installations cannot consume ACE-Step adapters")
        # The model-id is metadata only.  It is never taken from adapter JSON
        # and never resolved as a path.  Reject MiniMax explicitly even if a
        # caller attempts to route an ACE adapter through that worker.
        # The immutable model identity is content-addressed.  A caller may
        # supply a descriptive model_id for compatibility, but the durable
        # installation always records the canonical local adapter identity
        # after the bytes have been hashed below.
        supplied_model_id = None if model_id is None else _safe_identifier(model_id, field_name="model_id")
        if supplied_model_id is not None and "minimax" in supplied_model_id.lower():
            raise ModelImportRejected("MiniMax model installations cannot consume ACE-Step adapters")
        supplied_installation_id = installation_id is not None
        if installation_id is not None:
            installation = _safe_identifier(installation_id, field_name="installation_id")
        else:
            installation = ""  # Determined from the manifest below.
        supplied_asset_id = asset_id is not None
        if asset_id is not None:
            asset = _safe_identifier(asset_id, field_name="asset_id")
        else:
            asset = ""
        expected = _safe_digest(expected_sha256, field_name="expected_sha256") if expected_sha256 is not None else None
        expected_manifest = (
            _safe_digest(expected_manifest_sha256, field_name="expected_manifest_sha256")
            if expected_manifest_sha256 is not None
            else None
        )
        if pinned_revision is not None:
            # Validate a caller-supplied compatibility value, but replace it
            # with the canonical content pin after hashing below.
            pinned = _safe_identifier(pinned_revision, field_name="pinned_revision")
        else:
            pinned = None

        source_path, root = _validate_source(source, self.roots)
        config_payload, config_sha, config_size = _read_bounded(
            source_path / REQUIRED_FILES[0],
            self.limits.max_config_bytes,
            what=REQUIRED_FILES[0],
            chunk_size=self.limits.hash_chunk_bytes,
        )
        _parse_adapter_config(config_payload, limits=self.limits)
        origin_provenance = _normalize_origin(
            origin,
            origin_status=origin_status,
            origin_locator=origin_locator,
        )
        license_provenance = _normalize_license(
            license,
            license_status=license_status,
            license_spdx_id=license_spdx_id,
            license_name=license_name,
            license_url=license_url,
        )
        if producer is not None and not isinstance(producer, Mapping):
            raise ModelImportRejected("producer metadata must be an object")
        producer_metadata = _validate_producer_metadata(dict(producer or {}))
        producer_metadata["origin"] = origin_provenance
        producer_metadata["license"] = license_provenance

        # Enumerate exactly the allowlisted files.  training_state.pt is
        # intentionally ignored and never opened, hashed, or copied.
        try:
            entries = list(source_path.iterdir())
        except OSError as exc:
            raise ModelImportRejected("adapter source could not be enumerated") from exc
        seen_names: set[str] = set()
        for entry in entries:
            name = entry.name
            if name in seen_names:
                raise ModelImportRejected("adapter source contains duplicate file names")
            seen_names.add(name)
            _lstat_no_reparse(entry, what="adapter source entry")
            if entry.is_dir():
                raise ModelImportRejected("adapter source contains an unexpected directory")
            if name in IGNORED_FILES:
                continue
            if name not in REQUIRED_FILES:
                # Do not even read potentially executable/serialized files.
                suffix = entry.suffix.lower()
                if suffix in FORBIDDEN_SUFFIXES:
                    raise ModelImportRejected("adapter source contains a forbidden file type")
                raise ModelImportRejected("adapter source contains an unexpected file")
        missing = [name for name in REQUIRED_FILES if name not in seen_names]
        if missing:
            raise ModelImportRejected("adapter source is missing a required adapter file")

        adapter_path = source_path / REQUIRED_FILES[1]
        # Read/hash the opaque safetensors bytes in bounded chunks.  We retain
        # no parsed representation and never call a deserializer.
        _adapter_payload, adapter_sha, adapter_size = _read_bounded(
            adapter_path,
            self.limits.max_adapter_bytes,
            what=REQUIRED_FILES[1],
            chunk_size=self.limits.hash_chunk_bytes,
            retain=False,
        )
        total_size = config_size + adapter_size
        if total_size > self.limits.max_total_bytes:
            raise ModelImportTooLarge("adapter files exceed the configured total size limit")
        files, manifest_bytes, manifest_sha = _canonical_manifest(
            (
                {"path": REQUIRED_FILES[0], "size_bytes": config_size, "sha256": config_sha},
                {"path": REQUIRED_FILES[1], "size_bytes": adapter_size, "sha256": adapter_sha},
            )
        )
        content_sha = _directory_content_digest(
            source_path,
            REQUIRED_FILES,
            chunk_size=self.limits.hash_chunk_bytes,
            maximum=self.limits.max_total_bytes,
        )
        if expected_manifest is not None and expected_manifest != manifest_sha:
            raise ModelImportDigestMismatch("expected manifest digest does not match adapter content")
        if expected is not None and expected not in {adapter_sha, content_sha, manifest_sha}:
            raise ModelImportDigestMismatch("expected digest does not match adapter content")

        # Imported adapters are immutable local identities.  The canonical
        # model id and pin are derived from the trusted content digest rather
        # than from adapter_config.json or caller metadata.
        model = f"local:{ACE_ENGINE_ID}:adapter:{content_sha}"
        canonical_pin = f"sha256:{content_sha}"
        # A caller-supplied pin is descriptive input only; immutable imported
        # identity always pins the observed content digest.
        pinned = canonical_pin

        if not installation:
            installation = f"{ACE_ENGINE_ID}.lora.{manifest_sha}"
        if not asset:
            asset = f"{installation}.asset"
        relpath = _safe_relative(f"objects/{manifest_sha}")
        final_dir = self.managed_root / Path(relpath)
        # The final directory is content addressed; reject a pre-existing
        # reparse point and verify existing bytes before treating it as an
        # idempotent import.
        final_exists = final_dir.exists()
        if final_exists:
            _lstat_no_reparse(final_dir, what="managed adapter directory")
            self._verify_managed_copy(final_dir, files)

        created_final = False
        created_installation = False
        effective_pinned = pinned
        temp_dir: Path | None = None
        try:
            if not final_exists:
                temp_dir = Path(tempfile.mkdtemp(prefix=".adapter-import-", dir=str(self.managed_root)))
                _lstat_no_reparse(temp_dir, what="managed adapter temporary directory")
                final_dir.parent.mkdir(parents=True, exist_ok=True)
                _lstat_no_reparse(final_dir.parent, what="managed adapter directory")
                # Copy only the two allowlisted files.  ``copyfileobj`` is
                # avoided so the copy remains bounded and each destination is
                # explicitly rehashed below.
                (temp_dir / REQUIRED_FILES[0]).write_bytes(config_payload or b"")
                copied_sha, copied_size = _copy_file_chunked(
                    adapter_path,
                    temp_dir / REQUIRED_FILES[1],
                    maximum=self.limits.max_adapter_bytes,
                    chunk_size=self.limits.hash_chunk_bytes,
                )
                if copied_sha != adapter_sha or copied_size != adapter_size:
                    raise ModelImportRejected("adapter source changed while it was copied")
                self._verify_managed_copy(temp_dir, files)
                # A concurrent importer may win the rename.  On POSIX use
                # rename semantics through os.replace only after ensuring no
                # existing content-addressed path is present; Windows raises
                # when replacing a non-empty directory, which we handle as a
                # race and verify the winner.
                try:
                    os.replace(str(temp_dir), str(final_dir))
                    temp_dir = None
                    created_final = True
                except (FileExistsError, OSError) as exc:
                    if isinstance(exc, OSError) and getattr(exc, "errno", None) not in {
                        errno.EEXIST,
                        errno.ENOTEMPTY,
                        errno.EACCES,
                        errno.EPERM,
                    }:
                        raise
                    if final_dir.exists():
                        _lstat_no_reparse(final_dir, what="managed adapter directory")
                        self._verify_managed_copy(final_dir, files)
                        shutil.rmtree(temp_dir, ignore_errors=True)
                        temp_dir = None
                    else:
                        raise
            manifest_relpath = relpath

            # Registration occurs only after source bytes have been copied,
            # rehashed, and atomically placed in the managed store.
            effective_pinned, created_installation = self._ensure_installation(
                installation_id=installation,
                engine_id=engine,
                model_id=model,
                managed_relpath=manifest_relpath,
                requested_pinned_revision=pinned,
                observed_digest=content_sha,
            )
            registration = self._lookup_existing_asset(
                asset_id=asset,
                installation_id=installation,
                content_sha256=content_sha,
                base_installation_id=base_id,
            )
            # Record the trusted observed digest before creating the immutable
            # asset row.  This ordering keeps a registration failure
            # rollback-safe: a newly-created installation can still be
            # removed, while immutable assets are never deleted as cleanup.
            self._observe_installation(installation, content_sha)
            if registration is None:
                registration = self._register(
                    installation_id=installation,
                    asset_id=asset,
                    base_installation_id=base_id,
                    model_id=model,
                    engine_id=engine,
                    pinned_revision=pinned,
                    content_sha256=content_sha,
                    size_bytes=total_size,
                    managed_relpath=manifest_relpath,
                    manifest=files,
                    producer=producer_metadata,
                    license=(license_provenance.get("name") or license_provenance.get("spdx_id") or "unknown"),
                    origin=origin_provenance,
                    license_provenance=license_provenance,
                )
            observed = content_sha
            result = ImportedAdapter(
                schema_version=IMPORT_SCHEMA_VERSION,
                asset_id=asset,
                installation_id=installation,
                base_installation_id=base_id,
                engine_id=engine,
                model_id=model,
                format="peft-lora",
                content_sha256=content_sha,
                manifest_sha256=manifest_sha,
                adapter_model_sha256=adapter_sha,
                size_bytes=total_size,
                managed_relpath=manifest_relpath,
                files=tuple(dict(item) for item in files["files"]),
                pinned_revision=effective_pinned,
                observed_revision=observed,
                license=(license_provenance.get("name") or license_provenance.get("spdx_id") or "unknown"),
                origin=origin_provenance,
                license_provenance=license_provenance,
            )
            # Prefer trusted IDs returned by the store only if they remain
            # simple identifiers.  Never propagate arbitrary store paths.
            if isinstance(registration, Mapping):
                result = replace(
                    result,
                    asset_id=_safe_identifier(
                        registration.get("asset_id", registration.get("id", result.asset_id)),
                        field_name="asset_id",
                    ),
                    installation_id=_safe_identifier(
                        registration.get("installation_id", result.installation_id),
                        field_name="installation_id",
                    ),
                )
            return result.to_dict()
        except ModelImportError:
            if created_final:
                shutil.rmtree(final_dir, ignore_errors=True)
            if created_installation:
                self._rollback_installation(installation)
            raise
        except Exception as exc:
            if created_final:
                shutil.rmtree(final_dir, ignore_errors=True)
            if created_installation:
                self._rollback_installation(installation)
            raise ModelImportRegistrationError("model adapter registration failed", cause=exc) from exc
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)

    # Alias names make the service straightforward to call from a domain API
    # worker while retaining one implementation and one security boundary.
    import_lora_adapter = import_adapter
    import_model_adapter = import_adapter
    import_adapter_directory = import_adapter

    # ------------------------------------------------------------------
    # Internal managed-copy and store helpers
    # ------------------------------------------------------------------

    def _verify_managed_copy(self, directory: Path, expected_files: Mapping[str, Any]) -> None:
        if not directory.is_dir() or _is_reparse_point(directory):
            raise ModelImportRejected("managed adapter directory is invalid")
        expected_entries = {str(item["path"]): item for item in expected_files["files"]}
        try:
            entries = list(directory.iterdir())
        except OSError as exc:
            raise ModelImportRejected("managed adapter directory is unreadable") from exc
        if {entry.name for entry in entries} != set(expected_entries):
            raise ModelImportRejected("managed adapter directory does not match its manifest")
        for name, expected in expected_entries.items():
            path = directory / name
            _lstat_no_reparse(path, what="managed adapter file")
            digest, size = _hash_file(path, chunk_size=self.limits.hash_chunk_bytes, maximum=self.limits.max_total_bytes)
            if digest != expected["sha256"] or size != int(expected["size_bytes"]):
                raise ModelImportRejected("managed adapter bytes do not match the source manifest")

    def _asset_payload(self, **kwargs: Any) -> dict[str, Any]:
        files = kwargs.pop("manifest")
        manifest = {"schema_version": IMPORT_SCHEMA_VERSION, "files": [dict(item) for item in files["files"]]}
        immutable_identity = {
            "schema_version": IMPORT_SCHEMA_VERSION,
            "asset_kind": "adapter",
            "format": "peft-lora",
            "engine_id": kwargs["engine_id"],
            "installation_id": kwargs["installation_id"],
            "base_installation_id": kwargs["base_installation_id"],
            "content_sha256": kwargs["content_sha256"],
        }
        manifest_sha = hashlib.sha256(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        immutable_identity["manifest_sha256"] = manifest_sha
        immutable_identity["origin"] = dict(kwargs.get("origin") or {"status": "unknown", "locator": None})
        immutable_identity["license"] = dict(
            kwargs.get("license_provenance")
            or {"status": "unknown", "spdx_id": None, "name": None, "url": None}
        )
        # DomainStore computes identity_sha256 itself; retaining the canonical
        # identity here lets test doubles and future stores verify it too.
        identity_bytes = json.dumps(immutable_identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload = {
            "id": kwargs["asset_id"],
            "asset_id": kwargs["asset_id"],
            "installation_id": kwargs["installation_id"],
            "asset_kind": "adapter",
            "format": "peft-lora",
            "base_installation_id": kwargs["base_installation_id"],
            "content_sha256": kwargs["content_sha256"],
            "size_bytes": kwargs["size_bytes"],
            "managed_relpath": kwargs["managed_relpath"],
            "source_kind": "managed",
            # This is a non-path source label.  The submitted inbox path is
            # deliberately not persisted or returned.
            "source_locator": "local-model-import-inbox",
            "license": kwargs.get("license") or "unknown",
            "manifest": manifest,
            "producer": dict(kwargs.get("producer") or {"kind": "ace-peft-lora-import", "schema_version": IMPORT_SCHEMA_VERSION}),
            "immutable_identity": immutable_identity,
            "identity_sha256": hashlib.sha256(identity_bytes).hexdigest(),
        }
        return payload

    def _ensure_installation(
        self,
        *,
        installation_id: str,
        engine_id: str,
        model_id: str,
        managed_relpath: str,
        requested_pinned_revision: str | None,
        observed_digest: str,
    ) -> tuple[str | None, bool]:
        """Ensure the adapter installation row exists before asset creation.

        The immutable asset API intentionally requires both installation IDs to
        exist.  A caller may provide an already-created installation; when it
        does not, this method creates a non-default ACE installation only
        after the managed bytes have been verified.  Narrow test doubles that
        expose only the asset API are supported by skipping this optional
        catalog bootstrap (the asset API remains the registration authority).
        """

        if self.store is None:
            raise ModelImportRegistrationError("a domain store is required to register imported adapters")
        getter = getattr(self.store, "get_model_installation", None)
        if callable(getter):
            try:
                existing = getter(installation_id)
            except Exception as exc:
                if getattr(exc, "code", None) != "model_installation_not_found":
                    raise ModelImportRegistrationError("adapter installation lookup failed", cause=exc) from exc
                existing = None
            if isinstance(existing, Mapping):
                existing_engine = str(existing.get("engine_id") or "")
                if existing_engine and existing_engine != engine_id:
                    raise ModelImportRejected("adapter installation engine does not match ACE-Step")
                observed = existing.get("observed_revision")
                # Existing rows are immutable identity anchors.  A different
                # observed content digest means the requested installation ID
                # is being reused for different bytes and is never idempotent.
                if observed not in (None, ""):
                    observed_text = str(observed).lower()
                    if observed_text != observed_digest:
                        raise ModelImportRejected("adapter installation is already bound to different content")
                pin = existing.get("pinned_revision")
                if pin not in (None, "") and str(pin) != str(requested_pinned_revision):
                    raise ModelImportRejected("adapter installation is already pinned to different content")
                return requested_pinned_revision, False

        creator = getattr(self.store, "create_model_installation", None)
        if not callable(creator):
            # The canonical DomainStore always has this method.  A small fake
            # used by an embedding caller may rely on the asset API itself to
            # create/resolve its installation record.
            return requested_pinned_revision, False
        try:
            creator(
                id=installation_id,
                engine_id=engine_id,
                model_id=model_id,
                source="local",
                location=managed_relpath,
                pinned_revision=requested_pinned_revision,
                enabled=True,
                usable=True,
                is_default=False,
            )
            return requested_pinned_revision, True
        except Exception as exc:
            if getattr(exc, "code", None) == "catalog_conflict":
                # A concurrent/idempotent importer won the installation row;
                # verify it through the trusted getter when possible.
                if callable(getter):
                    try:
                        existing = getter(installation_id)
                    except Exception:
                        raise ModelImportRegistrationError("adapter installation conflict could not be resolved", cause=exc) from exc
                    pin = existing.get("pinned_revision") if isinstance(existing, Mapping) else requested_pinned_revision
                    if pin not in (None, "") and str(pin) != str(requested_pinned_revision):
                        raise ModelImportRejected("adapter installation is already pinned to different content")
                    return requested_pinned_revision, False
            raise ModelImportRegistrationError("adapter installation registration failed", cause=exc) from exc

    def _rollback_installation(self, installation_id: str) -> None:
        deleter = getattr(self.store, "delete_model_installation", None) if self.store is not None else None
        if not callable(deleter):
            return
        try:
            deleter(installation_id)
        except Exception:
            # Best-effort cleanup.  The original registration error is more
            # useful to callers and no source path is included in it.
            return

    def _register(self, **kwargs: Any) -> Any:
        if self.store is None:
            raise ModelImportRegistrationError("a domain store is required to register imported adapters")
        payload = self._asset_payload(**kwargs)
        # Asset registration is intentionally a narrow allowlist.  Do not
        # discover or call arbitrary methods on a worker/path supplied by a
        # request.
        method = None
        for name in (
            "create_model_installation_asset",
            "register_model_installation_asset",
            "create_asset",
            "register_model_asset",
        ):
            candidate = getattr(self.store, name, None)
            if callable(candidate):
                method = candidate
                break
        if method is None:
            raise ModelImportRegistrationError("domain store does not expose model-installation asset registration")
        try:
            signature = inspect.signature(method)
            parameters = signature.parameters
        except (TypeError, ValueError):
            parameters = {}
        # The canonical DomainStore method accepts keyword arguments.  Filter
        # only against a known payload, preserving compatibility with a test
        # double that accepts **kwargs.  If it accepts one ``asset`` object,
        # pass the validated mapping as that object rather than attempting an
        # untrusted dynamic call.
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            try:
                return method(**payload)
            except Exception as exc:
                return self._resolve_existing_asset_after_conflict(
                    exc,
                    asset_id=payload["asset_id"],
                    installation_id=payload["installation_id"],
                    content_sha256=payload["content_sha256"],
                    base_installation_id=payload["base_installation_id"],
                )
        accepted = {
            key: value
            for key, value in payload.items()
            if key in parameters and parameters[key].kind
            in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        }
        if accepted:
            try:
                return method(**accepted)
            except Exception as exc:
                return self._resolve_existing_asset_after_conflict(
                    exc,
                    asset_id=payload["asset_id"],
                    installation_id=payload["installation_id"],
                    content_sha256=payload["content_sha256"],
                    base_installation_id=payload["base_installation_id"],
                )
        positional = [
            parameter
            for parameter in parameters.values()
            if parameter.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        ]
        if positional:
            try:
                return method(payload)
            except Exception as exc:
                return self._resolve_existing_asset_after_conflict(
                    exc,
                    asset_id=payload["asset_id"],
                    installation_id=payload["installation_id"],
                    content_sha256=payload["content_sha256"],
                    base_installation_id=payload["base_installation_id"],
                )
        try:
            return method()
        except Exception as exc:
            return self._resolve_existing_asset_after_conflict(
                exc,
                asset_id=payload["asset_id"],
                installation_id=payload["installation_id"],
                content_sha256=payload["content_sha256"],
                base_installation_id=payload["base_installation_id"],
            )

    def _resolve_existing_asset_after_conflict(
        self,
        exc: Exception,
        *,
        asset_id: str,
        installation_id: str,
        content_sha256: str,
        base_installation_id: str,
    ) -> Any:
        """Resolve a same-content idempotent registration race."""

        if getattr(exc, "code", None) != "catalog_conflict":
            raise exc
        getter = None
        if self.store is not None:
            for name in ("get_model_installation_asset", "get_installation_asset", "get_asset"):
                candidate = getattr(self.store, name, None)
                if callable(candidate):
                    getter = candidate
                    break
        if getter is None:
            raise exc
        try:
            existing = getter(asset_id)
        except Exception:
            try:
                existing = getter(installation_id)
            except Exception:
                raise exc
        if isinstance(existing, Mapping):
            digest = existing.get("content_sha256")
            if digest is not None and str(digest).lower() != content_sha256:
                raise ModelImportRejected("existing adapter asset has a different content digest")
            existing_base = existing.get("base_installation_id")
            if existing_base is not None and str(existing_base) != base_installation_id:
                raise ModelImportRejected("existing adapter asset is bound to a different base installation")
        return existing

    def _lookup_existing_asset(
        self,
        *,
        asset_id: str,
        installation_id: str,
        content_sha256: str,
        base_installation_id: str | None = None,
    ) -> Any | None:
        """Return an existing same-content asset without duplicate writes."""

        if self.store is None:
            return None
        getter = None
        for name in ("get_model_installation_asset", "get_installation_asset", "get_asset"):
            candidate = getattr(self.store, name, None)
            if callable(candidate):
                getter = candidate
                break
        if getter is None:
            return None
        existing = None
        for identifier in (asset_id, installation_id):
            try:
                existing = getter(identifier)
                break
            except Exception as exc:
                if getattr(exc, "code", None) == "model_installation_not_found":
                    continue
                # A conventional test double often uses KeyError for a miss.
                if isinstance(exc, (KeyError, LookupError)):
                    continue
                return None
        if not isinstance(existing, Mapping):
            return existing
        digest = existing.get("content_sha256")
        if digest is not None and str(digest).lower() != content_sha256:
            raise ModelImportRejected("existing adapter asset has a different content digest")
        existing_base = existing.get("base_installation_id")
        if base_installation_id is not None and existing_base is not None and str(existing_base) != base_installation_id:
            raise ModelImportRejected("existing adapter asset is bound to a different base installation")
        return existing

    def _observe_installation(self, installation_id: str, observed_revision: str) -> None:
        if self.store is None:
            raise ModelImportRegistrationError("a domain store is required to observe imported adapters")
        method = getattr(self.store, "observe_model_installation", None)
        if not callable(method):
            # Some narrow store implementations atomically persist observed
            # revision from the asset API.  Absence is tolerated; generic
            # DomainStore always exposes this trusted method.
            return
        try:
            signature = inspect.signature(method)
            params = signature.parameters
        except (TypeError, ValueError):
            params = {}
        if "trusted" in params:
            method(installation_id, observed_revision, trusted=True)
        else:
            # Never call an untrusted public method shape: a store that does
            # not accept the trusted marker is not allowed to mutate observed
            # state through this importer.
            return


# Concise aliases for API/worker integrations that use a noun-oriented class
# name.  They all point to the same implementation and therefore the same
# filesystem policy.
ModelImporter = ModelImportService
LoraImportService = ModelImportService
ACEModelImporter = ModelImportService


def import_lora_adapter(
    source: str | os.PathLike[str],
    *,
    store: Any | None = None,
    service: ModelImportService | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Functional convenience wrapper around :class:`ModelImportService`."""

    importer = service or ModelImportService(store, **kwargs.pop("service_options", {}))
    return importer.import_adapter(source, **kwargs)


def import_model_adapter(
    source: str | os.PathLike[str],
    *,
    store: Any | None = None,
    service: ModelImportService | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return import_lora_adapter(source, store=store, service=service, **kwargs)


__all__ = [
    "IMPORT_SCHEMA_VERSION",
    "ACE_ENGINE_ID",
    "ACE_XL_INSTALLATION_ID",
    "DEFAULT_MODEL_IMPORT_ROOT",
    "DEFAULT_MODEL_IMPORT_ROOTS",
    "MODEL_IMPORT_ROOTS_ENV_VAR",
    "REQUIRED_FILES",
    "IGNORED_FILES",
    "ImportLimits",
    "ImportedAdapter",
    "ModelImportResult",
    "ModelImportError",
    "ModelImportRejected",
    "ModelImportTooLarge",
    "ModelImportDigestMismatch",
    "ModelImportRegistrationError",
    "AdapterImportError",
    "AdapterImportRejected",
    "ModelImportService",
    "ModelImporter",
    "LoraImportService",
    "ACEModelImporter",
    "import_lora_adapter",
    "import_model_adapter",
]
