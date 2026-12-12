"""Per-run worker staging and artifact-manifest verification.

Workers receive a private staging directory and can never choose a final
history path.  The control plane validates every relative path, symlink,
size/hash, and audio metadata entry before handing artifacts to the existing
``HistoryStore``/``DomainStore`` completion barrier.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
import shutil
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .engine_contracts import ArtifactAudioMetadata
from .errors import ArtifactIntegrityError, InvalidRequestError, OutputWriteError
from .history import read_wav_metadata


STAGING_SCHEMA_VERSION = 1
_HEX64 = set("0123456789abcdef")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("path must be a non-empty relative POSIX path")
    candidate = value.replace("\\", "/")
    path = PurePosixPath(candidate)
    if "\x00" in candidate:
        raise ValueError("path must not contain NUL bytes")
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("path must remain inside the staging directory")
    if any(":" in part for part in path.parts):
        raise ValueError("path must not contain a drive prefix or alternate data stream")
    return path.as_posix()


class StagedArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    key: str | None = None
    kind: str
    media_type: str
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    audio: ArtifactAudioMetadata | None = None
    take_index: int = Field(default=0, ge=0)
    # Optional per-Take seed reported by a multi-candidate worker.  It is
    # metadata only; the control plane still verifies the artifact bytes and
    # keeps the Run's requested/resolved seed authoritative.
    resolved_seed: int | None = None
    parent_artifact_id: str | None = None
    parent_run_id: str | None = None
    lineage: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "kind", "media_type")
    @classmethod
    def validate_text_fields(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("artifact identifiers and media fields must be non-empty")
        return value

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        return _relative_path(value)

    @field_validator("sha256")
    @classmethod
    def validate_hash(cls, value: str) -> str:
        value = str(value).lower()
        if len(value) != 64 or any(char not in _HEX64 for char in value):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        return value

    @model_validator(mode="after")
    def validate_lineage_pair(self) -> "StagedArtifact":
        if self.parent_run_id is not None and self.parent_artifact_id is None:
            raise ValueError("parent_run_id requires parent_artifact_id")
        return self


class StagingManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=STAGING_SCHEMA_VERSION, ge=1)
    run_id: str
    artifacts: list[StagedArtifact] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_schema_version(self) -> "StagingManifest":
        if self.schema_version != STAGING_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported staging manifest schema version: {self.schema_version}"
            )
        return self


class StagingValidationError(ArtifactIntegrityError):
    code = "staging_validation_failed"


class StagingManager:
    """Create and verify isolated per-run staging directories."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_component(value: str, name: str) -> str:
        if not isinstance(value, str) or not value or value in {".", ".."}:
            raise InvalidRequestError(f"invalid {name}")
        if any(char in value for char in ("/", "\\", "\x00", ":")):
            raise InvalidRequestError(f"invalid {name}")
        if value != value.rstrip(". ") or value.upper().split(".", 1)[0] in {
            "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4",
            "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2",
            "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
        }:
            raise InvalidRequestError(f"invalid {name}")
        return value

    def run_dir(self, run_id: str) -> Path:
        safe_id = self._safe_component(run_id, "run id")
        result = (self.root / safe_id).resolve()
        try:
            result.relative_to(self.root)
        except ValueError as exc:
            raise InvalidRequestError("staging path escapes staging root") from exc
        return result

    def create(self, run_id: str) -> Path:
        path = self.run_dir(run_id)
        if path.exists():
            if path.is_symlink() or not path.is_dir():
                raise StagingValidationError("staging run path is not a directory")
            # A retry never consumes an old worker's files.
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=False)
        return path

    def artifact_path(self, run_id: str, relative_path: str) -> Path:
        run_root = self.run_dir(run_id)
        safe_relative = _relative_path(relative_path)
        path = (run_root / Path(safe_relative)).resolve()
        try:
            path.relative_to(run_root)
        except ValueError as exc:
            raise StagingValidationError("artifact path escapes staging directory") from exc
        # Reject an existing symlink at any level, including a symlinked parent
        # directory.  ``resolve`` alone would otherwise make the check appear
        # contained while allowing a worker to write outside the run root.
        current = run_root
        for part in Path(safe_relative).parts:
            current = current / part
            if current.is_symlink():
                raise StagingValidationError(
                    "staged artifact path contains a symlink",
                    details={"path": safe_relative},
                )
        return path

    def write_bytes(self, run_id: str, relative_path: str, payload: bytes) -> Path:
        path = self.artifact_path(run_id, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(payload))
        return path

    def stage_input(
        self,
        run_id: str,
        source_path: str | Path,
        *,
        artifact_id: str,
        parent_run_id: str | None = None,
        relative_path: str = "inputs/source.wav",
        media_type: str = "audio/wav",
        sha256: str | None = None,
        size_bytes: int | None = None,
        audio: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Copy a committed parent artifact into private run staging.

        The returned descriptor is intentionally relative-path-only.  Source
        files are opened and hashed on the control-plane side before they are
        handed to an engine worker; no storage-root absolute path crosses the
        process boundary.  This helper is also useful to embedders that do
        not use :class:`DomainStore` directly, but it never relaxes symlink,
        size, or hash checks.
        """

        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise InvalidRequestError("input artifact id must be a non-empty string")
        safe_relative = _relative_path(relative_path)
        if not safe_relative.startswith("inputs/"):
            raise StagingValidationError(
                "managed input artifacts must remain beneath inputs/",
                details={"relative_path": safe_relative},
            )
        try:
            source = Path(source_path).expanduser()
        except (TypeError, ValueError) as exc:
            raise StagingValidationError("input artifact path is invalid") from exc
        try:
            resolved_source = source.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise StagingValidationError("input artifact file is missing") from exc
        if source.is_symlink() or resolved_source.is_symlink() or not resolved_source.is_file():
            raise StagingValidationError(
                "input artifact must be a regular non-symlink file",
                details={"artifact_id": artifact_id},
            )
        try:
            observed_size = int(resolved_source.stat().st_size)
        except OSError as exc:
            raise StagingValidationError("input artifact metadata could not be read") from exc
        if size_bytes is not None and observed_size != int(size_bytes):
            raise StagingValidationError(
                "input artifact size does not match the committed metadata",
                details={"artifact_id": artifact_id, "expected": int(size_bytes), "observed": observed_size},
            )
        try:
            observed_hash = sha256_file(resolved_source)
        except OSError as exc:
            raise StagingValidationError("input artifact hash could not be read") from exc
        expected_hash = str(sha256 or observed_hash).lower()
        if expected_hash != observed_hash:
            raise StagingValidationError(
                "input artifact hash does not match the committed metadata",
                details={"artifact_id": artifact_id, "expected": expected_hash, "observed": observed_hash},
            )

        input_audio: dict[str, Any] | None = None
        if str(media_type) == "audio/wav":
            try:
                input_audio = read_wav_metadata(resolved_source)
            except Exception as exc:
                raise StagingValidationError(
                    "managed input WAV metadata could not be read",
                    details={"artifact_id": artifact_id},
                ) from exc
            if audio is not None:
                expected_audio = dict(audio)
                for key in ("sample_rate", "channels", "subtype", "bit_depth", "frames"):
                    if expected_audio.get(key) is not None and expected_audio.get(key) != input_audio.get(key):
                        raise StagingValidationError(
                            "managed input audio metadata does not match the committed metadata",
                            details={"artifact_id": artifact_id, "field": key},
                        )
                if expected_audio.get("duration") is not None and abs(
                    float(expected_audio["duration"]) - float(input_audio.get("duration", 0.0))
                ) > 1e-6:
                    raise StagingValidationError(
                        "managed input audio duration does not match the committed metadata",
                        details={"artifact_id": artifact_id},
                    )
        elif audio is not None:
            # Non-audio descriptors should not carry an audio claim.  This is
            # stricter than silently discarding metadata and keeps provenance
            # truthful for future multi-artifact inputs.
            raise StagingValidationError(
                "non-audio managed input cannot include audio metadata",
                details={"artifact_id": artifact_id},
            )

        run_root = self.run_dir(run_id)
        if not run_root.is_dir() or run_root.is_symlink():
            raise StagingValidationError("staging run directory is missing")
        destination = self.artifact_path(run_id, safe_relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise StagingValidationError("managed input destination already exists")
        # Copy through bytes rather than preserving links/metadata from the
        # committed output tree.  A temporary sibling plus replace gives the
        # worker an all-or-nothing source file.
        temporary = destination.parent / f".{destination.name}-{uuid.uuid4().hex}.tmp"
        try:
            with resolved_source.open("rb") as source_handle, temporary.open("xb") as destination_handle:
                shutil.copyfileobj(source_handle, destination_handle, length=1024 * 1024)
            os.replace(temporary, destination)
        except (OSError, shutil.Error) as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise StagingValidationError("managed input artifact could not be staged") from exc

        descriptor: dict[str, Any] = {
            "artifact_id": artifact_id,
            "parent_run_id": parent_run_id,
            "relative_path": safe_relative,
            "sha256": observed_hash,
            "size_bytes": observed_size,
            "media_type": str(media_type),
        }
        if input_audio is not None:
            descriptor["audio"] = input_audio
        return descriptor

    def write_manifest(self, manifest: StagingManifest | Mapping[str, Any]) -> Path:
        try:
            value = manifest if isinstance(manifest, StagingManifest) else StagingManifest.model_validate(manifest)
        except ValidationError as exc:
            raise StagingValidationError("staging manifest is malformed") from exc
        run_root = self.run_dir(value.run_id)
        if not run_root.is_dir() or run_root.is_symlink():
            raise StagingValidationError("staging run directory is missing")
        # Validation computes actual metadata; workers cannot claim completion
        # by putting a forged manifest on disk.
        self.validate(value)
        path = run_root / "manifest.json"
        temp = run_root / f".manifest-{uuid.uuid4().hex}.tmp"
        temp.write_text(json.dumps(value.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temp, path)
        return path

    def load_manifest(self, run_id: str) -> StagingManifest:
        path = self.run_dir(run_id) / "manifest.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return StagingManifest.model_validate(raw)
        except Exception as exc:
            raise StagingValidationError("staging manifest is missing or malformed", cause=exc) from exc

    def validate(
        self,
        manifest: StagingManifest | Mapping[str, Any],
        *,
        expected_run_id: str | None = None,
        parent_artifacts: Mapping[str, str] | None = None,
        max_size_bytes: int | None = None,
    ) -> list[dict[str, Any]]:
        try:
            value = manifest if isinstance(manifest, StagingManifest) else StagingManifest.model_validate(manifest)
        except ValidationError as exc:
            raise StagingValidationError("staging manifest is malformed") from exc
        if expected_run_id is not None and value.run_id != str(expected_run_id):
            raise StagingValidationError(
                "staging manifest run_id does not match the requested run",
                details={"expected_run_id": expected_run_id, "manifest_run_id": value.run_id},
            )
        run_root = self.run_dir(value.run_id)
        if not run_root.is_dir() or run_root.is_symlink():
            raise StagingValidationError("staging run directory is missing", details={"run_id": value.run_id})
        if not value.artifacts:
            raise StagingValidationError("staging manifest has no artifacts", details={"run_id": value.run_id})
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        records: list[dict[str, Any]] = []
        for artifact in value.artifacts:
            if artifact.id in seen_ids:
                raise StagingValidationError("staging manifest contains duplicate artifact ids")
            seen_ids.add(artifact.id)
            if artifact.relative_path in seen_paths or artifact.relative_path == "manifest.json":
                raise StagingValidationError("staging manifest contains duplicate/reserved paths")
            seen_paths.add(artifact.relative_path)
            if artifact.relative_path.startswith("inputs/"):
                # ``inputs/`` is reserved for control-plane managed source
                # descriptors and must never be reported as a worker output.
                raise StagingValidationError(
                    "staging manifest cannot publish managed input files",
                    details={"artifact_id": artifact.id, "relative_path": artifact.relative_path},
                )
            path = self.artifact_path(value.run_id, artifact.relative_path)
            if not path.is_file() or path.is_symlink():
                raise StagingValidationError("staged artifact file is missing or symlinked", details={"path": artifact.relative_path})
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise StagingValidationError(
                    "staged artifact metadata could not be read",
                    details={"path": artifact.relative_path},
                ) from exc
            if max_size_bytes is not None and size > int(max_size_bytes):
                raise StagingValidationError("staged artifact exceeds size limit", details={"path": artifact.relative_path, "size_bytes": size})
            if int(size) != int(artifact.size_bytes):
                raise StagingValidationError("staged artifact size does not match manifest", details={"artifact_id": artifact.id, "expected": artifact.size_bytes, "observed": size})
            try:
                digest = sha256_file(path)
            except OSError as exc:
                raise StagingValidationError(
                    "staged artifact hash could not be read",
                    details={"path": artifact.relative_path},
                ) from exc
            if digest != artifact.sha256:
                raise StagingValidationError("staged artifact hash does not match manifest", details={"artifact_id": artifact.id, "expected": artifact.sha256, "observed": digest})
            audio = None
            if artifact.media_type == "audio/wav":
                try:
                    audio = read_wav_metadata(path)
                except Exception as exc:
                    raise StagingValidationError("staged WAV metadata could not be read", details={"artifact_id": artifact.id}) from exc
                if artifact.audio is not None:
                    expected = artifact.audio.model_dump(mode="json")
                    for key in ("sample_rate", "channels", "subtype", "bit_depth", "frames"):
                        if expected.get(key) != audio.get(key):
                            raise StagingValidationError("staged audio metadata does not match manifest", details={"artifact_id": artifact.id, "field": key})
                    if abs(float(expected.get("duration", 0.0)) - float(audio.get("duration", 0.0))) > 1e-6:
                        raise StagingValidationError("staged audio duration does not match manifest", details={"artifact_id": artifact.id})
            if artifact.parent_artifact_id is not None:
                if parent_artifacts is None or artifact.parent_artifact_id not in parent_artifacts:
                    raise StagingValidationError("artifact parent is not owned by the parent run", details={"artifact_id": artifact.id, "parent_artifact_id": artifact.parent_artifact_id})
                declared_parent_run = artifact.parent_run_id or parent_artifacts[artifact.parent_artifact_id]
                if declared_parent_run != parent_artifacts[artifact.parent_artifact_id]:
                    raise StagingValidationError("artifact parent run ownership mismatch", details={"artifact_id": artifact.id})
            records.append({
                "id": artifact.id,
                "key": artifact.key or artifact.id,
                "kind": artifact.kind,
                "media_type": artifact.media_type,
                "relative_path": artifact.relative_path,
                "path": str(path),
                "sha256": digest,
                "size_bytes": int(size),
                "audio": audio,
                "take_index": artifact.take_index,
                "parent_artifact_id": artifact.parent_artifact_id,
                "lineage": dict(artifact.lineage),
            })
        return records

    def read_validated(self, run_id: str, record: Mapping[str, Any]) -> bytes:
        """Read a validated staged file through a no-follow file descriptor.

        Validation and consumption are intentionally adjacent and the hash/
        size are checked again after the read.  This closes the common
        post-manifest symlink/replacement race before bytes reach history.
        """

        relative = str(record.get("relative_path") or "")
        path = self.artifact_path(run_id, relative)
        try:
            resolved_before = path.resolve()
            resolved_before.relative_to(self.run_dir(run_id))
        except (OSError, RuntimeError, ValueError) as exc:
            raise StagingValidationError(
                "staged artifact path is outside the run directory",
                details={"path": relative},
            ) from exc
        expected_hash = str(record.get("sha256") or "").lower()
        expected_size = int(record.get("size_bytes") or 0)
        flags = os.O_RDONLY
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        if nofollow:
            flags |= nofollow
        try:
            descriptor = os.open(str(path), flags)
        except OSError as exc:
            raise StagingValidationError(
                "staged artifact could not be opened safely",
                details={"path": relative},
            ) from exc
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise StagingValidationError(
                    "staged artifact is not a regular file",
                    details={"path": relative},
                )
            with os.fdopen(descriptor, "rb", closefd=True) as handle:
                data = handle.read()
            descriptor = -1
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        try:
            resolved_after = path.resolve()
        except (OSError, RuntimeError) as exc:
            raise StagingValidationError(
                "staged artifact path changed while reading",
                details={"path": relative},
            ) from exc
        if path.is_symlink() or resolved_after != resolved_before:
            raise StagingValidationError(
                "staged artifact path changed while reading",
                details={"path": relative},
            )
        if len(data) != expected_size or hashlib.sha256(data).hexdigest() != expected_hash:
            raise StagingValidationError(
                "staged artifact changed after validation",
                details={"path": relative},
            )
        return data

    def cleanup(self, run_id: str) -> None:
        path = self.run_dir(run_id)
        if path.exists() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)

    def cleanup_stale(
        self,
        active_run_ids: Iterable[str] = (),
        *,
        max_age_seconds: float = 24 * 60 * 60,
    ) -> int:
        """Remove abandoned run directories left by a crashed process."""

        active = {str(item) for item in active_run_ids}
        cutoff = time.time() - max(0.0, float(max_age_seconds))
        removed = 0
        try:
            children = list(self.root.iterdir())
        except OSError:
            return 0
        for child in children:
            if child.name in active or child.is_symlink() or not child.is_dir():
                continue
            try:
                if child.stat().st_mtime <= cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
        return removed


__all__ = [
    "STAGING_SCHEMA_VERSION",
    "StagedArtifact",
    "StagingManifest",
    "StagingValidationError",
    "StagingManager",
    "sha256_file",
]
