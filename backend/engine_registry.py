"""Code-owned engine/task catalog and durable installation/profile resolver.

The registry owns executable adapter factories and typed task models. User
mutable model installations and runtime profiles live in :mod:`domain_store`
and are attached by the application at startup. Keeping those concerns
separate means a catalog edit can never rewrite a historical run snapshot.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from pydantic import BaseModel

from .engine_contracts import (
    EngineCapabilitiesResponse,
    EngineComponentDefinition,
    EngineDefinition,
    EngineDiscoveryItem,
    EngineDiscoveryResponse,
    ModelInstallation,
    RunEnvelope,
    RuntimeCapabilities,
    RuntimeExecutionAdapter,
    RuntimeProfile,
    TaskDefinition,
)
from .errors import (
    EngineNotFoundError,
    InvalidRequestError,
    ModelInstallationNotFoundError,
    RuntimeProfileNotFoundError,
)


CompatibilityMapper = Callable[[Any, str], RunEnvelope[Any]]
RuntimeBinder = Callable[[Any], RuntimeExecutionAdapter]


@dataclass(frozen=True, slots=True)
class TaskRegistration:
    """Executable binding for one public :class:`TaskDefinition`."""

    definition: TaskDefinition
    task_model: type[BaseModel]

    @property
    def request_model(self) -> type[BaseModel]:
        """Descriptive alias used by W3 handoff code."""
        return self.task_model


@dataclass(frozen=True, slots=True)
class EngineRegistration:
    definition: EngineDefinition
    # Legacy single-installation/profile attributes remain available to the
    # compatibility queue. Durable catalog rows are resolved by the registry.
    installation: ModelInstallation
    runtime_profile: RuntimeProfile
    capabilities: RuntimeCapabilities
    task_model: type[BaseModel]
    compatibility_mapper: CompatibilityMapper
    runtime_binder: RuntimeBinder
    tasks: tuple[TaskRegistration, ...] = field(default_factory=tuple)
    # Engines may publish more than one durable installation/profile.  The
    # legacy ``installation``/``runtime_profile`` fields remain the canonical
    # compatibility defaults; these tuples are additive catalog entries used
    # by newer multi-component engines such as ACE-Step.
    installations: tuple[ModelInstallation, ...] = field(default_factory=tuple)
    runtime_profiles: tuple[RuntimeProfile, ...] = field(default_factory=tuple)
    # Code-owned component role -> installation id mapping.  Components are
    # resolved and snapshotted at run submission; they are not user-provided
    # filesystem paths or shell commands.
    component_installation_ids: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.installations:
            object.__setattr__(self, "installations", (self.installation,))
        else:
            installations = tuple(self.installations)
            object.__setattr__(self, "installations", installations)
            installation_ids = [item.id for item in installations]
            if len(installation_ids) != len(set(installation_ids)):
                raise ValueError(f"duplicate installation ids for engine {self.definition.id}")
            if self.installation.id not in {item.id for item in installations}:
                raise ValueError("legacy installation must be present in installations")
        if not self.runtime_profiles:
            object.__setattr__(self, "runtime_profiles", (self.runtime_profile,))
        else:
            profiles = tuple(self.runtime_profiles)
            object.__setattr__(self, "runtime_profiles", profiles)
            profile_ids = [item.id for item in profiles]
            if len(profile_ids) != len(set(profile_ids)):
                raise ValueError(f"duplicate runtime profile ids for engine {self.definition.id}")
            if self.runtime_profile.id not in {item.id for item in profiles}:
                raise ValueError("legacy runtime profile must be present in runtime_profiles")
        component_ids = dict(self.component_installation_ids or {})
        for role, installation_id in component_ids.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("component installation roles must be non-empty strings")
            if not isinstance(installation_id, str) or not installation_id.strip():
                raise ValueError("component installation ids must be non-empty strings")
        object.__setattr__(self, "component_installation_ids", component_ids)

        registrations = self.tasks
        if not registrations:
            if len(self.definition.tasks) > 1:
                raise ValueError(
                    "a task registration is required for every engine task"
                )
            # Existing integrations only supplied ``task_model`` and one
            # task_type. Keep that constructor contract while exposing a
            # complete task catalog to new callers.
            registrations = (
                TaskRegistration(
                    definition=next(
                        (
                            item
                            for item in self.definition.tasks
                            if item.id == self.definition.task_type
                        ),
                        TaskDefinition(
                            id=self.definition.task_type,
                            display_name=self.definition.display_name,
                            schema_version=self.definition.task_schema_version,
                            limits=self.definition.limits,
                        ),
                    ),
                    task_model=self.task_model,
                ),
            )
            object.__setattr__(self, "tasks", registrations)

        ids = [item.definition.id for item in registrations]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate task ids for engine {self.definition.id}")
        definition_ids_list = [item.id for item in self.definition.tasks]
        if len(definition_ids_list) != len(set(definition_ids_list)):
            raise ValueError(f"duplicate task ids for engine {self.definition.id}")
        definition_ids = set(definition_ids_list)
        registration_ids = set(ids)
        if registration_ids != definition_ids:
            raise ValueError(
                "every engine task must have exactly one task registration"
            )

    def task(self, task_id: str) -> TaskRegistration:
        for registration in self.tasks:
            if registration.definition.id == task_id:
                return registration
        raise KeyError(task_id)

    @property
    def task_definitions(self) -> tuple[TaskDefinition, ...]:
        return tuple(item.definition.model_copy(deep=True) for item in self.tasks)

    @property
    def task_models(self) -> dict[str, type[BaseModel]]:
        return {item.definition.id: item.task_model for item in self.tasks}

    @property
    def component_installations(self) -> tuple[tuple[str, ModelInstallation], ...]:
        """Return immutable code-owned component role/install pairs.

        Missing ids are intentionally left for the durable resolver to report
        as a catalog error; keeping this property pure avoids database access
        from code-owned registration construction.
        """

        by_id = {item.id: item for item in self.installations}
        return tuple(
            (role, by_id[installation_id].model_copy(deep=True))
            for role, installation_id in self.component_installation_ids.items()
            if installation_id in by_id
        )


class EngineRegistry:
    def __init__(
        self,
        *,
        default_engine_id: str,
        catalog_store: Any | None = None,
    ) -> None:
        self.default_engine_id = default_engine_id
        self._registrations: dict[str, EngineRegistration] = {}
        self._catalog_store = catalog_store
        # Studio preselection is separate from the compatibility default so
        # the legacy MiniMax facade keeps its engine.  The check runs at
        # discovery time; when it fails (runtime or weights missing) the
        # Studio falls back to ``default_engine_id``.
        self.studio_default_engine_id: str | None = None
        self.studio_default_check: Callable[[], bool] | None = None

    def set_studio_default(self, engine_id: str, check: Callable[[], bool] | None = None) -> None:
        self.get(engine_id)
        self.studio_default_engine_id = engine_id
        self.studio_default_check = check

    def resolve_studio_default(self) -> str:
        engine_id = self.studio_default_engine_id
        if not engine_id or engine_id not in self._registrations:
            return self.default_engine_id
        try:
            installation = self.default_installation(engine_id)
            profile = self.default_profile(engine_id)
        except InvalidRequestError:
            return self.default_engine_id
        if not (installation.enabled and installation.usable and profile.enabled):
            return self.default_engine_id
        if self.studio_default_check is not None:
            try:
                if not self.studio_default_check():
                    return self.default_engine_id
            except Exception:
                return self.default_engine_id
        return engine_id

    def register(self, registration: EngineRegistration) -> None:
        engine_id = registration.definition.id
        if engine_id in self._registrations:
            raise ValueError(f"engine already registered: {engine_id}")
        for installation in registration.installations:
            if installation.engine_id != engine_id:
                raise ValueError("installation engine_id does not match definition")
        for profile in registration.runtime_profiles:
            if profile.engine_id != engine_id:
                raise ValueError("runtime profile engine_id does not match definition")
        installation_ids = {item.id for item in registration.installations}
        for role, installation_id in registration.component_installation_ids.items():
            if installation_id not in installation_ids:
                raise ValueError(
                    f"component installation {role!r} is not registered for {engine_id}"
                )
        for task in registration.tasks:
            if task.definition.id not in {item.id for item in registration.definition.tasks}:
                raise ValueError("task registration does not belong to engine")
        if self._catalog_store is not None:
            self._catalog_store.bootstrap_engine_catalog(registration)
        # Publish only after durable bootstrap succeeds.  A conflicting
        # installation/profile must not leave a half-registered engine in the
        # in-memory catalog.
        self._registrations[engine_id] = registration

    def attach_catalog_store(self, store: Any) -> None:
        """Attach durable user-owned catalog and idempotently bootstrap defaults."""

        self._catalog_store = store
        for registration in self._registrations.values():
            store.bootstrap_engine_catalog(registration)

    @property
    def catalog_store(self) -> Any | None:
        return self._catalog_store

    def clone(self) -> "EngineRegistry":
        """Return an isolated registry copy for one application instance.

        The process-wide registry is a code-owned catalog template.  Durable
        installations/profiles are application-owned state, so sharing the
        mutable ``_catalog_store`` between two FastAPI apps would make the
        first app read the second app's database.  Keep executable callables
        shared, but deep-copy the Pydantic contract values and deliberately do
        not copy the attached store.
        """

        cloned = EngineRegistry(default_engine_id=self.default_engine_id)
        cloned.studio_default_engine_id = self.studio_default_engine_id
        cloned.studio_default_check = self.studio_default_check
        for registration in self._registrations.values():
            tasks = tuple(
                TaskRegistration(
                    definition=item.definition.model_copy(deep=True),
                    task_model=item.task_model,
                )
                for item in registration.tasks
            )
            cloned.register(
                EngineRegistration(
                    definition=registration.definition.model_copy(deep=True),
                    installation=registration.installation.model_copy(deep=True),
                    runtime_profile=registration.runtime_profile.model_copy(deep=True),
                    capabilities=registration.capabilities.model_copy(deep=True),
                    task_model=registration.task_model,
                    compatibility_mapper=registration.compatibility_mapper,
                    runtime_binder=registration.runtime_binder,
                    tasks=tasks,
                    installations=tuple(
                        item.model_copy(deep=True)
                        for item in registration.installations
                    ),
                    runtime_profiles=tuple(
                        item.model_copy(deep=True)
                        for item in registration.runtime_profiles
                    ),
                    component_installation_ids=dict(
                        registration.component_installation_ids
                    ),
                )
            )
        return cloned

    def get(self, engine_id: str) -> EngineRegistration:
        try:
            return self._registrations[engine_id]
        except KeyError as exc:
            raise EngineNotFoundError(details={"engine_id": engine_id}) from exc

    def list_registrations(self) -> list[EngineRegistration]:
        return list(self._registrations.values())

    def default_registration(self) -> EngineRegistration:
        return self.get(self.default_engine_id)

    def tasks(self, engine_id: str) -> list[TaskDefinition]:
        registration = self.get(engine_id)
        return [item.definition.model_copy(deep=True) for item in registration.tasks]

    # Explicitly named aliases keep call sites readable and make the W3
    # handoff seam stable while the compatibility names remain available.
    list_tasks = tasks

    def task(self, engine_id: str, task_id: str) -> TaskRegistration:
        registration = self.get(engine_id)
        try:
            return registration.task(task_id)
        except KeyError as exc:
            from .errors import UnsupportedTaskTypeError

            raise UnsupportedTaskTypeError(
                details={"engine_id": engine_id, "task_type": task_id}
            ) from exc

    def _fallback_installation(self, engine_id: str) -> ModelInstallation:
        registration = self.get(engine_id)
        return registration.installation.model_copy(deep=True)

    def _fallback_profile(self, engine_id: str) -> RuntimeProfile:
        registration = self.get(engine_id)
        return registration.runtime_profile.model_copy(deep=True)

    def list_installations(
        self,
        engine_id: str | None = None,
        *,
        enabled: bool | None = None,
        usable: bool | None = None,
    ) -> list[ModelInstallation]:
        if self._catalog_store is not None:
            rows = self._catalog_store.list_model_installations(
                engine_id=engine_id,
                enabled=enabled,
                usable=usable,
            )
            return [ModelInstallation.model_validate(row) for row in rows]
        registrations = (
            [self.get(engine_id)] if engine_id is not None else self.list_registrations()
        )
        values = [
            item.model_copy(deep=True)
            for registration in registrations
            for item in registration.installations
        ]
        return [
            item
            for item in values
            if (enabled is None or item.enabled is enabled)
            and (usable is None or item.usable is usable)
        ]

    installations = list_installations

    def get_installation(self, engine_id: str, installation_id: str) -> ModelInstallation:
        self.get(engine_id)
        if self._catalog_store is not None:
            installation = ModelInstallation.model_validate(
                self._catalog_store.get_model_installation(installation_id)
            )
        else:
            installation = self._fallback_installation(engine_id)
            if installation.id != installation_id:
                raise ModelInstallationNotFoundError(
                    details={"installation_id": installation_id, "engine_id": engine_id}
                )
        if installation.engine_id != engine_id:
            raise InvalidRequestError(
                "The model installation belongs to a different engine.",
                details={"installation_id": installation_id, "engine_id": engine_id},
            )
        return installation

    def default_installation(self, engine_id: str) -> ModelInstallation:
        self.get(engine_id)
        if self._catalog_store is not None:
            row = self._catalog_store.get_default_model_installation(engine_id)
            if row is None:
                raise InvalidRequestError(
                    "No enabled usable default model installation is configured.",
                    details={"engine_id": engine_id, "action": "select_installation"},
                )
            return ModelInstallation.model_validate(row)
        registration = self.get(engine_id)
        candidates = [item for item in registration.installations if item.is_default]
        if len(candidates) == 1:
            value = candidates[0].model_copy(deep=True)
        else:
            value = self._fallback_installation(engine_id)
        if not value.enabled or not value.usable:
            raise InvalidRequestError(
                "No enabled usable default model installation is configured.",
                details={"engine_id": engine_id, "action": "select_installation"},
            )
        return value

    def list_profiles(
        self,
        engine_id: str | None = None,
        *,
        enabled: bool | None = None,
    ) -> list[RuntimeProfile]:
        if self._catalog_store is not None:
            rows = self._catalog_store.list_runtime_profiles(
                engine_id=engine_id,
                enabled=enabled,
            )
            return [RuntimeProfile.model_validate(row) for row in rows]
        registrations = (
            [self.get(engine_id)] if engine_id is not None else self.list_registrations()
        )
        values = [
            item.model_copy(deep=True)
            for registration in registrations
            for item in registration.runtime_profiles
        ]
        return [item for item in values if enabled is None or item.enabled is enabled]

    profiles = list_profiles

    def get_profile(self, engine_id: str, profile_id: str) -> RuntimeProfile:
        self.get(engine_id)
        if self._catalog_store is not None:
            profile = RuntimeProfile.model_validate(
                self._catalog_store.get_runtime_profile(profile_id)
            )
        else:
            profile = self._fallback_profile(engine_id)
            if profile.id != profile_id:
                raise RuntimeProfileNotFoundError(
                    details={"runtime_profile_id": profile_id, "engine_id": engine_id}
                )
        if profile.engine_id != engine_id:
            raise InvalidRequestError(
                "The runtime profile belongs to a different engine.",
                details={"runtime_profile_id": profile_id, "engine_id": engine_id},
            )
        return profile

    def default_profile(self, engine_id: str) -> RuntimeProfile:
        self.get(engine_id)
        if self._catalog_store is not None:
            row = self._catalog_store.get_default_runtime_profile(engine_id)
            if row is None:
                raise InvalidRequestError(
                    "No enabled default runtime profile is configured.",
                    details={"engine_id": engine_id, "action": "select_runtime_profile"},
                )
            return RuntimeProfile.model_validate(row)
        registration = self.get(engine_id)
        candidates = [item for item in registration.runtime_profiles if item.is_default]
        if len(candidates) == 1:
            value = candidates[0].model_copy(deep=True)
        else:
            value = self._fallback_profile(engine_id)
        if not value.enabled:
            raise InvalidRequestError(
                "No enabled default runtime profile is configured.",
                details={"engine_id": engine_id, "action": "select_runtime_profile"},
            )
        return value

    def resolve_run_catalog(
        self,
        engine_id: str,
        *,
        task_id: str | None = None,
        installation_id: str | None = None,
        runtime_profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a complete immutable W3 handoff selection.

        The returned values are defensive Pydantic copies. Callers may add
        them to a :class:`RunEnvelope` snapshot without retaining mutable
        catalog state.
        """
        registration = self.get(engine_id)
        task_registration = self.task(engine_id, task_id or registration.definition.task_type)
        installation = (
            self.get_installation(engine_id, installation_id)
            if installation_id is not None
            else self.default_installation(engine_id)
        )
        profile = (
            self.get_profile(engine_id, runtime_profile_id)
            if runtime_profile_id is not None
            else self.default_profile(engine_id)
        )
        if not installation.enabled or not installation.usable:
            raise InvalidRequestError(
                "The selected model installation is disabled or unusable.",
                details={"installation_id": installation.id, "engine_id": engine_id},
            )
        if not profile.enabled:
            raise InvalidRequestError(
                "The selected runtime profile is disabled.",
                details={"runtime_profile_id": profile.id, "engine_id": engine_id},
            )
        if profile.execution_mode != "subprocess" and profile.adapter_id != registration.runtime_profile.adapter_id:
            raise InvalidRequestError(
                "The selected runtime profile adapter is not registered for this engine.",
                details={
                    "runtime_profile_id": profile.id,
                    "adapter_id": profile.adapter_id,
                    "supported_adapter_id": registration.runtime_profile.adapter_id,
                },
            )
        capabilities = self._capabilities_for_profile(registration, profile)
        adapter_factory: Any | None = (
            None if profile.execution_mode == "subprocess" else registration.runtime_binder
        )
        component_installations = self.resolve_component_installations(
            engine_id,
            selected_installation=installation,
        )
        return {
            "registration": registration,
            "task": task_registration,
            "installation": installation.model_copy(deep=True),
            "runtime_profile": profile.model_copy(deep=True),
            "capabilities": capabilities,
            "adapter_factory": adapter_factory,
            "execution_mode": profile.execution_mode,
            "component_installations": component_installations,
            # Adapter capability metadata remains opaque/additive on the
            # runtime profile so generic RuntimeCapabilities stays strict.
            "adapter_capabilities": {
                key: value
                for key, value in dict(profile.capabilities or {}).items()
                if "adapter" in str(key).lower() or key in {"supports_adapters", "scale_min", "scale_max"}
            },
        }

    def resolve_component_installations(
        self,
        engine_id: str,
        *,
        selected_installation: ModelInstallation | None = None,
    ) -> dict[str, ModelInstallation]:
        """Resolve code-owned engine component installations defensively.

        A component map is intentionally not accepted from a request.  The
        registration declares role-to-installation ids and the durable store
        supplies the mutable rows; every selected component must remain
        enabled and usable before it can be snapshotted into a run.
        """

        registration = self.get(engine_id)
        if not registration.component_installation_ids:
            # Preserve the common single-model shape for older engines.
            primary = selected_installation or self.default_installation(engine_id)
            return {"primary": primary.model_copy(deep=True)}
        resolved: dict[str, ModelInstallation] = {}
        for role, installation_id in registration.component_installation_ids.items():
            installation = self.get_installation(engine_id, installation_id)
            if not installation.enabled or not installation.usable:
                raise InvalidRequestError(
                    "A required engine component installation is disabled or unusable.",
                    details={
                        "engine_id": engine_id,
                        "component": role,
                        "installation_id": installation.id,
                    },
                )
            resolved[role] = installation.model_copy(deep=True)
        # When a caller selected a non-default primary installation, retain
        # that explicit identity for the primary role while still requiring
        # all additional code-owned components.
        if selected_installation is not None and "primary" in resolved:
            resolved["primary"] = selected_installation.model_copy(deep=True)
        return resolved

    def discovery(
        self,
        *,
        runtime_state: Mapping[str, Any] | None = None,
    ) -> EngineDiscoveryResponse:
        items: list[EngineDiscoveryItem] = []

        for engine_id, registration in self._registrations.items():
            installations = self.list_installations(engine_id)
            profiles = self.list_profiles(engine_id)
            try:
                installation = self.default_installation(engine_id)
            except InvalidRequestError:
                # Discovery remains useful when a user intentionally disabled
                # the default; generation will fail explicitly rather than
                # silently choosing another row.
                configured_defaults = [item for item in installations if item.is_default]
                installation = (
                    configured_defaults[0]
                    if len(configured_defaults) == 1
                    else registration.installation.model_copy(
                        update={"enabled": False, "usable": False, "is_default": False},
                        deep=True,
                    )
                )
            try:
                runtime_profile = self.default_profile(engine_id)
            except InvalidRequestError:
                configured_defaults = [item for item in profiles if item.is_default]
                runtime_profile = (
                    configured_defaults[0]
                    if len(configured_defaults) == 1
                    else registration.runtime_profile.model_copy(
                        update={"enabled": False, "is_default": False},
                        deep=True,
                    )
                )

            installation = installation.model_copy(deep=True)
            runtime_profile = runtime_profile.model_copy(deep=True)

            if runtime_state is not None and engine_id == self.default_engine_id:
                source = str(runtime_state.get("model_source") or installation.source)
                location = (
                    str(runtime_state.get("model_path"))
                    if source == "local" and runtime_state.get("model_path")
                    else None
                )
                # Runtime observations are read-through only. They are not
                # persisted by discovery and cannot mutate user catalog rows.
                observed_revision = runtime_state.get("model_observed_revision")
                identity = installation.identity.model_copy(
                    update={
                        "model_id": str(
                            runtime_state.get("model_id")
                            or installation.identity.model_id
                        ),
                        "observed_revision": (
                            str(observed_revision)
                            if observed_revision is not None
                            else installation.identity.observed_revision
                        ),
                    }
                )
                installation = installation.model_copy(
                    update={
                        "source": source,
                        "location": location,
                        "identity": identity,
                        "model_id": identity.model_id,
                        "observed_revision": identity.observed_revision,
                    }
                )

                device = str(runtime_state.get("device") or runtime_profile.device)
                runtime_profile = runtime_profile.model_copy(
                    update={
                        "device": device,
                        "device_family": device.split(":", 1)[0],
                        "dtype": str(runtime_state.get("dtype") or runtime_profile.dtype),
                        "memory_mode": str(
                            runtime_state.get("requested_memory_mode")
                            or runtime_state.get("memory_mode")
                            or runtime_profile.memory_mode
                        ),
                    }
                )

            items.append(
                EngineDiscoveryItem(
                    definition=registration.definition,
                    installation=installation,
                    runtime_profile=runtime_profile,
                    capabilities=self._capabilities_for_profile(registration, runtime_profile),
                    tasks=self.tasks(engine_id),
                    components=[
                        EngineComponentDefinition(
                            role=role,
                            installation_id=installation_id,
                        )
                        for role, installation_id in (
                            registration.component_installation_ids
                            or {"primary": installation.id}
                        ).items()
                    ],
                    installations=installations,
                    runtime_profiles=profiles,
                )
            )

        return EngineDiscoveryResponse(
            default_engine_id=self.default_engine_id,
            engines=items,
            studio_default_engine_id=self.resolve_studio_default(),
        )

    @staticmethod
    def _capabilities_for_profile(
        registration: EngineRegistration,
        profile: RuntimeProfile,
    ) -> RuntimeCapabilities:
        if profile.execution_mode != "subprocess":
            return registration.capabilities.model_copy(deep=True)
        values = {
            key: value
            for key, value in dict(profile.capabilities or {}).items()
            if key in RuntimeCapabilities.model_fields
        }
        values.setdefault("max_concurrency", profile.max_concurrency)
        values.setdefault("streaming", True)
        values.setdefault("interruptible", True)
        values.setdefault("requires_explicit_load", True)
        values.setdefault("device_families", [profile.device_family])
        values.setdefault("output_media_types", ["audio/wav"])
        return RuntimeCapabilities.model_validate(values)

    def capabilities(
        self,
        engine_id: str,
        *,
        runtime_profile_id: str | None = None,
    ) -> EngineCapabilitiesResponse:
        registration = self.get(engine_id)
        profile = (
            self.get_profile(engine_id, runtime_profile_id)
            if runtime_profile_id is not None
            else self.default_profile(engine_id)
        )
        capabilities = self._capabilities_for_profile(registration, profile)
        return EngineCapabilitiesResponse(
            engine_id=engine_id,
            runtime_profile_id=profile.id,
            capabilities=capabilities,
        )

    def adapter_capabilities(
        self,
        engine_id: str,
        *,
        runtime_profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Return opaque code-owned model-adapter capability metadata."""

        registration = self.get(engine_id)
        profile = (
            self.get_profile(engine_id, runtime_profile_id)
            if runtime_profile_id is not None
            else self.default_profile(engine_id)
        )
        values = {
            key: value
            for key, value in dict(profile.capabilities or {}).items()
            if "adapter" in str(key).lower()
            or key in {"supports_adapters", "scale_min", "scale_max"}
        }
        values.setdefault("supports_adapters", False)
        values.setdefault("engine_id", registration.definition.id)
        values.setdefault("runtime_profile_id", profile.id)
        return values


_registry: EngineRegistry | None = None
_registry_lock = threading.Lock()


def get_engine_registry() -> EngineRegistry:
    global _registry
    with _registry_lock:
        if _registry is None:
            from .engines.minimax_music3 import build_minimax_registration
            from .engines.ace_step_15 import build_ace_step_registration

            registration = build_minimax_registration()
            registry = EngineRegistry(default_engine_id=registration.definition.id)
            registry.register(registration)
            registry.register(build_ace_step_registration())
            from .engines.yue2 import build_yue_registrations
            for yue_registration in build_yue_registrations():
                registry.register(yue_registration)
            from .engines.auk import build_audio_registrations
            for audio_registration in build_audio_registrations():
                registry.register(audio_registration)
            from .engines.ace_music_flash import build_flash_registration, flash_ready
            flash_registration = build_flash_registration()
            registry.register(flash_registration)
            # New users start on Flash once its official runtime and weights
            # are present; explicit selections and history are client-owned.
            registry.set_studio_default(flash_registration.definition.id, flash_ready)
            _registry = registry
        return _registry


def reset_engine_registry() -> None:
    global _registry
    with _registry_lock:
        _registry = None


__all__ = [
    "TaskRegistration",
    "EngineRegistration",
    "EngineRegistry",
    "get_engine_registry",
    "reset_engine_registry",
]
