"""Application service for generic durable run submission and cancellation."""

from __future__ import annotations

import asyncio
import json
import math
import uuid
from typing import Any, Mapping

from pydantic import ValidationError

from .engines.ace_step_15 import AceCoverTask, AceRepaintTask
from .domain_models import RunSubmitRequest
from .domain_store import DomainStore, TERMINAL_STATUSES
from .engine_contracts import RunAdapterBinding, RunDerivation, RunEnvelope, RunRuntimeSelection
from .engine_registry import EngineRegistry
from .errors import (
    InvalidRequestError,
    JobNotFoundError,
    RunStateConflictError,
    UnsupportedTaskFieldsError,
    UnsupportedTaskTypeError,
    UnsupportedCapabilityError,
)


class RunService:
    def __init__(
        self,
        *,
        registry: EngineRegistry,
        queue: Any,
        store: DomainStore,
    ) -> None:
        self.registry = registry
        self.queue = queue
        self.store = store

    @staticmethod
    def _adapter_selection(request: Any) -> Any | None:
        """Extract the normalized W7 adapter selection from a request."""

        selection = getattr(request, "adapter", None)
        if selection is None:
            selection = getattr(request, "adapter_selection", None)
        installation_id = getattr(request, "adapter_installation_id", None)
        asset_id = getattr(request, "adapter_asset_id", None)
        scale = getattr(request, "adapter_scale", None)
        if selection is None and (installation_id is not None or asset_id is not None):
            return {
                "installation_id": installation_id,
                "asset_id": asset_id,
                "adapter_installation_id": installation_id,
                "adapter_asset_id": asset_id,
                "scale": 1.0 if scale is None else scale,
            }
        if selection is None and scale is not None:
            return {"scale": scale}
        if selection is not None and scale is not None:
            values = RunService._mapping(selection)
            if values.get("scale") is not None and abs(float(values["scale"]) - float(scale)) > 1e-9:
                raise InvalidRequestError("adapter_scale and adapter.scale must match")
            values["scale"] = scale
            return values
        return selection

    @staticmethod
    def _mapping(value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        dumper = getattr(value, "model_dump", None)
        if callable(dumper):
            raw = dumper(mode="json")
            return dict(raw) if isinstance(raw, Mapping) else {}
        return {}

    @staticmethod
    def _adapter_scale_range(profile: Any) -> tuple[float, float]:
        capabilities = getattr(profile, "capabilities", {})
        capabilities = capabilities if isinstance(capabilities, Mapping) else {}
        raw = capabilities.get("adapter_scale_range")
        minimum = capabilities.get("adapter_scale_min", capabilities.get("scale_min", 0.0))
        maximum = capabilities.get("adapter_scale_max", capabilities.get("scale_max", 1.0))
        if isinstance(raw, Mapping):
            minimum = raw.get("min", raw.get("minimum", minimum))
            maximum = raw.get("max", raw.get("maximum", maximum))
        elif isinstance(raw, (tuple, list)) and len(raw) == 2:
            minimum, maximum = raw
        try:
            minimum_value, maximum_value = float(minimum), float(maximum)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError("runtime adapter scale range is malformed") from exc
        if not math.isfinite(minimum_value) or not math.isfinite(maximum_value) or minimum_value > maximum_value:
            raise InvalidRequestError("runtime adapter scale range is malformed")
        return minimum_value, maximum_value

    def _resolve_adapter_snapshot(
        self,
        request: Any,
        *,
        engine_id: str,
        installation: Any,
        profile: Any,
    ) -> tuple[dict[str, Any] | None, RunAdapterBinding | None]:
        """Resolve one server-owned adapter asset into an immutable snapshot.

        Public requests carry only durable adapter/asset ids.  The returned
        snapshot combines the immutable asset row and its adapter installation
        with the selected base installation/profile; no caller path or digest
        is trusted.
        """

        selection_raw = self._adapter_selection(request)
        if selection_raw is None:
            return None, None
        if engine_id != "ace-step-1.5":
            raise UnsupportedCapabilityError(
                "the selected engine does not support peft-lora adapters",
                details={"engine_id": engine_id, "capability": "peft-lora"},
            )
        selection = self._mapping(selection_raw)
        asset_id = (
            selection.get("asset_id")
            or selection.get("adapter_asset_id")
            or selection.get("adapter_id")
        )
        adapter_installation_id = (
            selection.get("installation_id")
            or selection.get("adapter_installation_id")
        )
        if asset_id is None and adapter_installation_id is None:
            raise InvalidRequestError(
                "an adapter asset or installation id is required",
                details={"engine_id": engine_id},
            )
        getter = getattr(self.store, "get_model_installation_asset", None)
        if not callable(getter):
            getter = getattr(self.store, "get_asset", None)
        if not callable(getter):
            raise InvalidRequestError("adapter asset catalog is unavailable")
        try:
            asset = getter(str(asset_id or adapter_installation_id))
        except Exception:
            # Keep store's typed not-found/conflict errors.  A selection that
            # names an adapter installation may be resolved by its asset row;
            # do not fall back to caller-supplied metadata.
            raise
        if not isinstance(asset, Mapping):
            raise InvalidRequestError("adapter asset metadata is malformed")
        asset = dict(asset)
        adapter_installation_id = str(
            adapter_installation_id or asset.get("installation_id") or ""
        )
        if not adapter_installation_id:
            raise InvalidRequestError("adapter asset is missing installation_id")
        installation_getter = getattr(self.store, "get_model_installation", None)
        if not callable(installation_getter):
            raise InvalidRequestError("model installation catalog is unavailable")
        adapter_installation = installation_getter(adapter_installation_id)
        adapter_installation = self._mapping(adapter_installation)
        if (
            adapter_installation.get("engine_id") != engine_id
            or not bool(adapter_installation.get("enabled", False))
            or not bool(adapter_installation.get("usable", False))
        ):
            raise InvalidRequestError(
                "the selected adapter installation is disabled, unusable, or belongs to another engine",
                details={
                    "adapter_installation_id": adapter_installation_id,
                    "engine_id": engine_id,
                    "enabled": adapter_installation.get("enabled"),
                    "usable": adapter_installation.get("usable"),
                },
            )
        asset_installation_id = asset.get("installation_id")
        if asset_installation_id is not None and str(asset_installation_id) != adapter_installation_id:
            raise InvalidRequestError(
                "the selected adapter asset does not belong to the selected adapter installation",
                details={
                    "adapter_installation_id": adapter_installation_id,
                    "asset_installation_id": asset_installation_id,
                },
            )
        asset_format = str(asset.get("format") or "").lower()
        if asset_format != "peft-lora":
            raise UnsupportedCapabilityError(
                "only peft-lora adapter assets are supported",
                details={"format": asset_format or None, "supported_formats": ["peft-lora"]},
            )
        if str(asset.get("asset_kind") or "adapter") != "adapter":
            raise InvalidRequestError("adapter asset_kind must be adapter")
        if asset.get("enabled") is False or asset.get("usable") is False:
            raise InvalidRequestError(
                "the selected adapter asset is disabled or unusable",
                details={"adapter_asset_id": asset.get("asset_id") or asset.get("id")},
            )
        base_installation_id = str(asset.get("base_installation_id") or "")
        selected_installation_id = (
            getattr(installation, "id", None)
            if not isinstance(installation, Mapping)
            else installation.get("id")
        )
        if base_installation_id != str(selected_installation_id):
            raise InvalidRequestError(
                "adapter asset base installation does not match the selected model installation",
                details={
                    "base_installation_id": base_installation_id,
                    "installation_id": selected_installation_id,
                },
            )
        formats = getattr(profile, "capabilities", {})
        formats = formats if isinstance(formats, Mapping) else {}
        formats = formats.get("adapter_formats") or formats.get("supported_adapter_formats")
        if isinstance(formats, str):
            formats = [formats]
        if formats is not None and "peft-lora" not in {str(item).lower() for item in formats}:
            raise UnsupportedCapabilityError(
                "runtime profile does not advertise peft-lora support",
                details={"runtime_profile_id": getattr(profile, "id", None), "supported_formats": formats},
            )
        scale_raw = selection.get("scale", 1.0)
        try:
            scale = float(scale_raw)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError("adapter scale must be numeric") from exc
        if not math.isfinite(scale):
            raise InvalidRequestError("adapter scale must be finite")
        minimum, maximum = self._adapter_scale_range(profile)
        # Asset manifests may advertise a stricter range; never widen the
        # runtime profile's code-owned bounds.
        manifest = asset.get("manifest") if isinstance(asset.get("manifest"), Mapping) else {}
        asset_min = asset.get("min_scale", manifest.get("min_scale", manifest.get("scale_min")))
        asset_max = asset.get("max_scale", manifest.get("max_scale", manifest.get("scale_max")))
        if asset_min is not None:
            minimum = max(minimum, float(asset_min))
        if asset_max is not None:
            maximum = min(maximum, float(asset_max))
        if minimum > maximum or scale < minimum or scale > maximum:
            raise InvalidRequestError(
                "adapter scale is outside the advertised range",
                details={"scale": scale, "minimum": minimum, "maximum": maximum},
            )
        base_mapping = self._mapping(installation)
        base_identity = base_mapping.get("identity") if isinstance(base_mapping.get("identity"), Mapping) else base_mapping
        asset_identity = asset.get("immutable_identity") if isinstance(asset.get("immutable_identity"), Mapping) else asset.get("identity")
        asset_identity = dict(asset_identity) if isinstance(asset_identity, Mapping) else {}
        snapshot = dict(asset)
        snapshot.update(
            {
                "engine_id": engine_id,
                "enabled": True,
                "usable": True,
                "adapter_installation_id": adapter_installation_id,
                "adapter_asset_id": str(asset.get("asset_id") or asset.get("id") or asset_id),
                "adapter_id": str(
                    selection.get("adapter_id")
                    or asset.get("adapter_name")
                    or asset.get("name")
                    or asset_identity.get("adapter_id")
                    or asset.get("asset_id")
                    or asset.get("id")
                ),
                "base_installation_id": base_installation_id,
                "base_model_id": str(
                    asset.get("base_model_id")
                    or asset_identity.get("base_model_id")
                    or base_mapping.get("model_id")
                    or base_identity.get("model_id")
                    or ""
                ),
                "base_pinned_revision": (
                    asset.get("base_pinned_revision")
                    or asset_identity.get("base_pinned_revision")
                    or base_mapping.get("pinned_revision")
                    or base_identity.get("pinned_revision")
                ),
                "scale": scale,
                "scale_min": minimum,
                "scale_max": maximum,
            }
        )
        # The importer deliberately returns only a relative managed_relpath.
        # RuntimeManager joins that path to its server-owned asset root before
        # dispatch; never reinterpret source_locator (which is a non-path
        # provenance label) as a filesystem path here.
        snapshot["asset"] = dict(asset)
        # Defensive JSON round-trip gives every run its own immutable object.
        snapshot = json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
        binding = RunAdapterBinding(
            installation_id=adapter_installation_id,
            asset_id=snapshot.get("adapter_asset_id"),
            adapter_installation_id=adapter_installation_id,
            adapter_asset_id=snapshot.get("adapter_asset_id"),
            adapter_id=snapshot.get("adapter_id"),
            scale=scale,
            snapshot=dict(snapshot),
        )
        return snapshot, binding

    async def submit(self, request: RunSubmitRequest, *, capture_composition: bool = False) -> dict[str, Any]:
        registration = self.registry.get(request.engine_id)
        task_type = request.task_type or request.task_id or registration.definition.task_type
        task_registration = self.registry.task(request.engine_id, task_type)
        try:
            task = task_registration.task_model.model_validate(request.task)
        except ValidationError as exc:
            errors = exc.errors()
            extra_fields = sorted(
                {
                    str(error.get("loc", ("",))[-1])
                    for error in errors
                    if error.get("type") == "extra_forbidden"
                }
            )
            if extra_fields:
                raise UnsupportedTaskFieldsError(
                    details={
                        "engine_id": request.engine_id,
                        "task_type": task_type,
                        "fields": extra_fields,
                    },
                    cause=exc,
                ) from exc
            safe_errors = [
                {
                    "loc": list(error.get("loc", ())),
                    "type": str(error.get("type", "value_error")),
                    "msg": str(error.get("msg", "Invalid value")),
                }
                for error in errors
            ]
            raise InvalidRequestError(
                details={
                    "engine_id": request.engine_id,
                    "task_type": task_type,
                    "errors": safe_errors,
                },
                cause=exc,
            ) from exc

        # ACE cover/repaint are single-output derivations in the durable
        # domain contract.  Ignore a caller's multi-take value rather than
        # leaking it into an engine-specific worker request.
        if isinstance(task, (AceCoverTask, AceRepaintTask)) and task.num_takes != 1:
            task = task.model_copy(update={"num_takes": 1})

        # ACE audio-conditioned tasks refer only to immutable, managed output
        # artifacts. Resolve that reference before queueing and derive the
        # canonical lineage edge; arbitrary source paths never enter a run.
        derivation = request.derivation
        if isinstance(task, (AceCoverTask, AceRepaintTask)):
            source = self.store.get_artifact(task.source_artifact_id)
            if source.get("media_type") != "audio/wav" or not isinstance(source.get("audio"), dict):
                raise InvalidRequestError(
                    "ACE-Step source_artifact_id must reference a managed WAV artifact.",
                    details={"source_artifact_id": task.source_artifact_id},
                )
            source_audio = source["audio"]
            source_duration = source_audio.get("duration")
            kind = "cover" if isinstance(task, AceCoverTask) else "repaint"
            parameters: dict[str, Any] = {
                "source_artifact_id": task.source_artifact_id,
            }
            # Persist the immutable source digest alongside its ID.  The ID
            # establishes the managed lineage edge; the digest makes the
            # exact input auditable even if a future retention/export process
            # moves the underlying file.
            source_sha256 = source.get("sha256")
            if isinstance(source_sha256, str) and source_sha256:
                parameters["source_artifact_sha256"] = source_sha256
            source_size = source.get("size_bytes")
            if isinstance(source_size, (int, float)) and not isinstance(source_size, bool):
                parameters["source_artifact_size_bytes"] = int(source_size)
            if isinstance(task, AceCoverTask):
                parameters["audio_cover_strength"] = task.audio_cover_strength
            else:
                parameters.update(
                    {
                        "repaint_start_seconds": task.repaint_start_seconds,
                        "repaint_end_seconds": task.repaint_end_seconds,
                    }
                )
                if source_duration is not None and task.repaint_end_seconds > float(source_duration):
                    raise InvalidRequestError(
                        "repaint_end_seconds cannot exceed the source artifact duration.",
                        details={
                            "source_artifact_id": task.source_artifact_id,
                            "source_duration_seconds": float(source_duration),
                            "repaint_end_seconds": task.repaint_end_seconds,
                        },
                    )
            if derivation is not None:
                if (
                    derivation.parent_run_id != source.get("run_id")
                    or derivation.parent_artifact_id != task.source_artifact_id
                    or derivation.kind != kind
                ):
                    raise InvalidRequestError(
                        "ACE-Step derivation must match source_artifact_id lineage.",
                        details={
                            "source_artifact_id": task.source_artifact_id,
                            "expected_parent_run_id": source.get("run_id"),
                            "expected_kind": kind,
                        },
                    )
                # Keep caller-supplied explanatory parameters, but make the
                # source/range fields canonical and non-forgeable.
                parameters = {**dict(derivation.parameters), **parameters}
            derivation = RunDerivation(
                parent_run_id=str(source["run_id"]),
                parent_artifact_id=str(task.source_artifact_id),
                kind=kind,
                parameters=parameters,
            )

        from .acemusic_flash.contracts import SESSION_ID_PATTERN, FlashRetakeTask
        if isinstance(task, FlashRetakeTask):
            source = self.store.get_artifact(task.source_artifact_id)
            if source.get("media_type") != "audio/wav" or not isinstance(source.get("audio"), dict):
                raise InvalidRequestError("Flash retake requires a managed WAV take.",
                                          details={"source_artifact_id": task.source_artifact_id})
            parent = self.store.get_run(source["run_id"])
            if parent.get("engine_id") != "ace-music-v1-flash" or parent.get("status") != "completed":
                raise InvalidRequestError("Flash retake needs a completed ACE Music v1 Flash take.",
                                          details={"source_artifact_id": task.source_artifact_id})
            session_id = (parent.get("effective_payload") or {}).get("acemusic_session_id")
            if not isinstance(session_id, str) or not SESSION_ID_PATTERN.fullmatch(session_id):
                raise InvalidRequestError("The source take has no official ACE Music song id.",
                                          details={"source_run_id": parent.get("id")})
            source_duration = float(source["audio"].get("duration") or 0)
            if task.keep_seconds >= source_duration:
                raise InvalidRequestError("keep_seconds must be shorter than the source take.",
                                          details={"source_duration_seconds": source_duration})
            task = task.model_copy(update={"source_session_id": session_id})
            expected = RunDerivation(
                parent_run_id=str(source["run_id"]), parent_artifact_id=str(task.source_artifact_id), kind="retake",
                parameters={"keep_seconds": task.keep_seconds, "source_sha256": source.get("sha256"),
                            "acemusic_session_id": session_id})
            if derivation is not None and (derivation.parent_run_id != expected.parent_run_id
                                           or derivation.parent_artifact_id != expected.parent_artifact_id):
                raise InvalidRequestError("Flash retake derivation must match the managed source take.")
            derivation = expected
            if request.project_id is None and parent.get("project_id"):
                request = request.model_copy(update={"project_id": parent["project_id"]})

        from .audio_edit.contracts import EditTask, build_plan
        if isinstance(task, EditTask):
            if task.source_artifact_id:
                source = self.store.get_artifact(task.source_artifact_id)
                if source.get("media_type") != "audio/wav" or not source.get("audio"):
                    raise InvalidRequestError("Audio editing requires a managed WAV source")
                parent = self.store.get_run(source["run_id"])
                if parent["status"] != "completed":
                    raise InvalidRequestError("The source run must be completed before editing")
                if request.project_id is None and parent.get("project_id"):
                    request = request.model_copy(update={"project_id": parent["project_id"]})
                try:
                    build_plan(task, float(source["audio"]["duration"]))
                except ValueError as exc:
                    raise InvalidRequestError(str(exc)) from exc
                expected = RunDerivation(parent_run_id=source["run_id"], parent_artifact_id=task.source_artifact_id,
                    kind="audio_edit", parameters={"operation": task.operation, "source_sha256": source["sha256"],
                        "start_seconds": task.start_seconds, "end_seconds": task.end_seconds})
                if derivation and (derivation.parent_run_id != expected.parent_run_id or derivation.parent_artifact_id != expected.parent_artifact_id):
                    raise InvalidRequestError("Audio edit derivation must match the managed source")
                derivation = expected
            else:
                try:
                    build_plan(task, None)
                except ValueError as exc:
                    raise InvalidRequestError(str(exc)) from exc
                if derivation is not None:
                    raise InvalidRequestError("Description TTS has no source derivation")

        from .composition.contracts import YueTask, TranscribeTask
        if isinstance(task, TranscribeTask):
            task = task.model_copy(update={"transcription_run_id": None})
        reference = task if isinstance(task, TranscribeTask) else task.reference if isinstance(task, YueTask) else None
        if reference:
            source = self.store.get_artifact(reference.source_artifact_id)
            if source.get("media_type") != "audio/wav" or not source.get("audio"):
                raise InvalidRequestError("Reference requires a managed WAV artifact")
            if reference.end_seconds > source["audio"]["duration"] + 1e-6:
                raise InvalidRequestError("Reference end exceeds source duration")
            if self.store.get_run(source["run_id"])["status"] != "completed":
                raise InvalidRequestError("Reference source must be completed")
            if isinstance(task, YueTask):
                transcription = self.store.get_run(reference.transcription_run_id)
                recorded = transcription["requested_payload"]
                if transcription["engine_id"] != "sheetsage2" or transcription["status"] != "completed" or any(
                    recorded.get(k) != getattr(reference, k) for k in ("source_artifact_id", "start_seconds", "end_seconds")
                ):
                    raise InvalidRequestError("The reference changed; transcribe the selected range again")
            expected = RunDerivation(parent_run_id=source["run_id"], parent_artifact_id=source["id"], kind="score_reference",
                parameters={**reference.model_dump(), "source_sha256": source["sha256"], "condition": "reviewed melody ABC"})
            if derivation and derivation != expected:
                raise InvalidRequestError("Reference lineage must match the selected source")
            derivation = expected

        installation_id = request.installation_id
        installation = (
            self.registry.get_installation(request.engine_id, installation_id)
            if installation_id is not None
            else self.registry.default_installation(request.engine_id)
        )
        if not installation.enabled or not installation.usable:
            raise InvalidRequestError(
                "The requested model installation is disabled or unusable.",
                details={
                    "engine_id": request.engine_id,
                    "installation_id": installation.id,
                    "enabled": installation.enabled,
                    "usable": installation.usable,
                },
            )

        requested_profile_id = request.runtime_profile_id or (
            request.runtime.profile_id if request.runtime is not None else None
        )
        profile = (
            self.registry.get_profile(request.engine_id, requested_profile_id)
            if requested_profile_id is not None
            else self.registry.default_profile(request.engine_id)
        )
        if not profile.enabled:
            raise InvalidRequestError(
                "The requested runtime profile is disabled.",
                details={
                    "engine_id": request.engine_id,
                    "runtime_profile_id": profile.id,
                },
            )
        if profile.execution_mode != "subprocess" and profile.adapter_id != registration.runtime_profile.adapter_id:
            raise InvalidRequestError(
                "The requested runtime profile adapter is not supported by this process.",
                details={
                    "engine_id": request.engine_id,
                    "runtime_profile_id": profile.id,
                    "adapter_id": profile.adapter_id,
                    "supported_adapter_id": registration.runtime_profile.adapter_id,
                },
            )
        component_installations = self.registry.resolve_component_installations(
            request.engine_id,
            selected_installation=installation,
        )
        # The current executor is the in-process MiniMax adapter.  A durable
        # row can keep the same ID while its model/device/dtype fields are
        # edited; accepting that row would execute the old loaded runtime
        # under a new configuration and break reproducibility.  An explicit
        # W3 subprocess profile is isolated from this process and therefore
        # resolves its own installation/compute metadata in the child.
        loaded_installation = registration.installation
        loaded_profile = registration.runtime_profile
        if profile.execution_mode != "subprocess" and any(
            (
                installation.model_id != loaded_installation.model_id,
                installation.source != loaded_installation.source,
                installation.location != loaded_installation.location,
                installation.pinned_revision != loaded_installation.pinned_revision,
                profile.device_family != loaded_profile.device_family,
                profile.device != loaded_profile.device,
                profile.dtype != loaded_profile.dtype,
                profile.memory_mode != loaded_profile.memory_mode,
            )
        ):
            raise InvalidRequestError(
                "The requested model installation/runtime profile is not loaded by this process.",
                details={
                    "engine_id": request.engine_id,
                    "installation_id": installation.id,
                    "runtime_profile_id": profile.id,
                    "action": "load_model_or_select_loaded_default",
                },
            )
        runtime = RunRuntimeSelection(
            profile_id=profile.id,
            requested_memory_mode=(
                request.runtime.requested_memory_mode
                if request.runtime is not None
                else None
            ),
        )

        adapter_snapshot, adapter_binding = self._resolve_adapter_snapshot(
            request,
            engine_id=request.engine_id,
            installation=installation,
            profile=profile,
        )

        self.store.validate_run_links(
            project_id=request.project_id,
            composition_version_id=request.composition_version_id,
            derivation=derivation,
        )
        composition_version_id = request.composition_version_id
        if capture_composition and isinstance(task, YueTask) and request.project_id:
            version = await asyncio.to_thread(
                self.store.create_composition_version, request.project_id,
                caption=task.caption, lyrics=task.lyrics,
                references=[task.reference.model_dump()] if task.reference else [],
                creative_snapshot=task.model_dump(),
            )
            composition_version_id = version["id"]
        envelope = RunEnvelope(
            id=str(uuid.uuid4()),
            engine_id=request.engine_id,
            installation_id=installation.id,
            task_type=task_type,
            task=task,
            runtime=runtime,
            project_id=request.project_id,
            composition_version_id=composition_version_id,
            derivation=derivation,
            engine_snapshot=registration.definition.model_dump(mode="json"),
            task_snapshot=task_registration.definition.model_dump(mode="json"),
            installation_snapshot=installation.model_dump(mode="json"),
            runtime_profile_snapshot=profile.model_dump(mode="json"),
            component_installation_snapshots={
                role: item.model_dump(mode="json")
                for role, item in component_installations.items()
            },
            adapter_installation_id=(
                adapter_binding.adapter_installation_id
                if adapter_binding is not None
                else None
            ),
            adapter_asset_id=(
                adapter_binding.adapter_asset_id
                if adapter_binding is not None
                else None
            ),
            adapter_binding=adapter_binding,
            adapter_snapshot=adapter_snapshot,
        )
        await self.queue.submit_envelope(envelope)
        return self.store.get_run(envelope.id)

    async def retry(self, run_id: str) -> dict[str, Any]:
        source = await asyncio.to_thread(self.store.get_run, run_id)
        if source["status"] not in TERMINAL_STATUSES:
            raise RunStateConflictError("Wait for the original run to finish before retrying.")
        if source["engine_id"] not in {"minimax-music3", "ace-step-1.5", "ace-music-v1-flash"}:
            raise UnsupportedCapabilityError("This engine does not support retry from Projects.")
        profile_id = source["runtime_profile_id"]
        runtime = RunRuntimeSelection(
            profile_id=profile_id,
            requested_memory_mode=source["requested_compute"].get("requested_memory_mode"),
        )
        return await self.submit(RunSubmitRequest(
            project_id=source["project_id"],
            composition_version_id=source["composition_version_id"],
            engine_id=source["engine_id"],
            installation_id=source["installation_id"],
            task_type=source["task_type"],
            task=source["requested_payload"],
            runtime_profile_id=profile_id,
            runtime=runtime,
            derivation=source["derivation"],
            adapter_asset_id=source["adapter_asset_id"],
            adapter_installation_id=source["adapter_installation_id"],
            adapter_scale=source["adapter_scale"],
        ))

    def cancel(self, run_id: str) -> dict[str, Any]:
        try:
            self.queue.cancel_run(run_id)
        except JobNotFoundError:
            durable = self.store.get_run(run_id)
            if durable["status"] not in TERMINAL_STATUSES:
                raise RunStateConflictError(
                    "The durable run is not attached to this process.",
                    details={
                        "run_id": run_id,
                        "status": durable["status"],
                        "action": "restart_recovery_or_resubmit",
                    },
                )
        return self.store.get_run(run_id)


__all__ = ["RunService"]
