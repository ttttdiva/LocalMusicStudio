"""Conservative process-runtime resource leases.

The scheduler treats a physical CUDA device as one exclusive resource unless
the profile explicitly proves a larger capacity.  CPU/test resources remain
independent.  Leases are always releasable in ``finally`` and stale leases can
be reclaimed during supervisor crash/shutdown handling.
"""

from __future__ import annotations

import threading
import time
import uuid
import csv
import io
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Protocol

from .engine_contracts import RuntimeProfile
from .errors import BackendError


class ResourceUnavailableError(BackendError):
    code = "runtime_resource_unavailable"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details=details)

    status_code = 409


class GPUProbe(Protocol):
    """Small injectable probe contract for physical GPU memory state."""

    def probe(self, index: int) -> Mapping[str, Any] | None:
        ...


@dataclass(frozen=True, slots=True)
class GPUState:
    """Normalized physical-device memory observation in GiB."""

    index: int
    total_vram_gb: float
    free_vram_gb: float
    name: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "total_vram_gb": self.total_vram_gb,
            "free_vram_gb": self.free_vram_gb,
            "name": self.name,
        }


class NvidiaGPUProbe:
    """Production NVIDIA memory probe with an explicit argv/no-shell call."""

    def __init__(self, *, executable: str = "nvidia-smi", timeout: float = 2.0) -> None:
        self.executable = str(executable)
        self.timeout = max(0.1, float(timeout))

    def probe(self, index: int) -> Mapping[str, Any] | None:
        try:
            completed = subprocess.run(
                [
                    self.executable,
                    f"--id={int(index)}",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        # nvidia-smi's CSV output may quote names containing commas.  The
        # query is explicitly one row, so parse through csv rather than split
        # on commas and accidentally accept malformed values.
        try:
            rows = list(csv.reader(io.StringIO(completed.stdout or ""), skipinitialspace=True))
            if not rows:
                return None
            row = rows[0]
            if len(row) < 4:
                return None
            observed_index = int(str(row[0]).strip())
            if observed_index != int(index):
                return None
            total_mb = float(str(row[2]).strip())
            free_mb = float(str(row[3]).strip())
            if total_mb <= 0 or free_mb < 0 or free_mb > total_mb:
                return None
        except (TypeError, ValueError, IndexError):
            return None
        return {
            "index": observed_index,
            "name": str(row[1]).strip() or None,
            "total_vram_gb": total_mb / 1024.0,
            "free_vram_gb": free_mb / 1024.0,
            "total_vram_mb": total_mb,
            "free_vram_mb": free_mb,
        }


# Friendly aliases used by embedders that spell the acronym differently.
NvidiaSmiGPUProbe = NvidiaGPUProbe
NvidiaGpuProbe = NvidiaGPUProbe


_DEFAULT_GPU_PROBE = object()


@dataclass(frozen=True, slots=True)
class ResourceLease:
    id: str
    resource_key: str
    run_id: str
    profile_id: str
    acquired_at: float
    reserved_vram_gb: float | None = None
    vram_headroom_gb: float | None = None
    exclusive_device: bool = True
    observed_total_vram_gb: float | None = None
    observed_free_vram_gb: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "resource_key": self.resource_key,
            "run_id": self.run_id,
            "profile_id": self.profile_id,
            "acquired_at": self.acquired_at,
            "reserved_vram_gb": self.reserved_vram_gb,
            "vram_headroom_gb": self.vram_headroom_gb,
            "exclusive_device": self.exclusive_device,
            "observed_total_vram_gb": self.observed_total_vram_gb,
            "observed_free_vram_gb": self.observed_free_vram_gb,
        }


def resource_key_for_profile(profile: RuntimeProfile | Mapping[str, Any]) -> str:
    value = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
    resource_class = str(value.resource_class or value.device_family or "cpu").lower()
    device = str(value.device or "cpu").lower()
    if device.startswith("cpu") and resource_class == "gpu":
        resource_class = "cpu"
    if resource_class in {"gpu", "cuda", "accelerator"} or device.startswith(("cuda", "gpu", "xpu", "mps")):
        # ``cuda:0`` and ``cuda`` refer to the same default physical device.
        if ":" in device:
            index = device.split(":", 1)[1] or "0"
        else:
            index = "0"
        return f"gpu:{index}"
    return f"{resource_class}:{device}"


class ResourceScheduler:
    """Thread-safe bounded lease manager."""

    def __init__(
        self,
        *,
        default_gpu_capacity: int = 1,
        gpu_count: int | None = None,
        gpu_probe: GPUProbe | Callable[[int], Mapping[str, Any] | None] | None | object = _DEFAULT_GPU_PROBE,
    ) -> None:
        # ``gpu_count`` is retained as an informational compatibility
        # argument; it must never turn one physical ``gpu:N`` key into a
        # multi-lease resource.  Each device remains capacity-one by default.
        if gpu_count is not None and int(gpu_count) < 1:
            raise ValueError("gpu_count must be positive")
        if int(default_gpu_capacity) < 1:
            raise ValueError("default_gpu_capacity must be positive")
        self.default_gpu_capacity = int(default_gpu_capacity)
        self.gpu_count = int(gpu_count) if gpu_count is not None else None
        self.gpu_probe = (
            NvidiaGPUProbe()
            if gpu_probe is _DEFAULT_GPU_PROBE
            else gpu_probe
        )
        self._lock = threading.Condition(threading.RLock())
        self._capacities: dict[str, int] = {}
        self._effective_capacities: dict[str, int] = {}
        self._leases: dict[str, ResourceLease] = {}
        self._by_resource: dict[str, set[str]] = {}
        self._exclusive: set[str] = set()

    def configure(self, resource_key: str, *, capacity: int = 1) -> None:
        key = str(resource_key)
        capacity = int(capacity)
        if capacity < 1:
            raise ValueError("resource capacity must be positive")
        # A physical GPU is a generation-exclusive resource.  Configuration
        # cannot turn ``gpu:N`` into a multi-lease pool; CPU/test resources
        # retain their caller-provided capacity.
        if key.startswith("gpu:"):
            capacity = 1
        with self._lock:
            self._capacities[key] = capacity
            self._effective_capacities[key] = capacity
            self._lock.notify_all()

    def capacity(self, resource_key: str) -> int:
        with self._lock:
            key = str(resource_key)
            if key.startswith("gpu:"):
                return 1
            return self._effective_capacities.get(
                key,
                self._capacities.get(key, self.default_gpu_capacity),
            )

    def _profile_capacity(self, profile: RuntimeProfile) -> tuple[int, bool]:
        # ``max_concurrency`` controls CPU/test pools only.  A physical GPU is
        # always one active generation regardless of profile flags.
        capacity = max(1, int(profile.max_concurrency or 1))
        exclusive = bool(profile.exclusive_device)
        key = resource_key_for_profile(profile)
        if key.startswith("gpu:"):
            return 1, True
        if exclusive:
            capacity = 1
        return capacity, exclusive

    @staticmethod
    def _normalize_gpu_state(index: int, observed: Any) -> GPUState | None:
        if isinstance(observed, GPUState):
            return observed if observed.index == index else None
        if isinstance(observed, (tuple, list)) and len(observed) >= 2:
            observed = {"free_vram_gb": observed[0], "total_vram_gb": observed[1]}
        if not isinstance(observed, Mapping):
            return None

        def number(*keys: str, divisor: float = 1.0) -> float | None:
            for key in keys:
                if key not in observed or observed[key] is None:
                    continue
                try:
                    value = float(observed[key]) / divisor
                except (TypeError, ValueError):
                    return None
                if value != value or value in {float("inf"), float("-inf")}:
                    return None
                return value
            return None

        total = number("total_vram_gb", "total_gb", "total_vram")
        free = number("free_vram_gb", "free_gb", "free_vram")
        if total is None:
            total = number("total_vram_bytes", "total_bytes", divisor=1024.0**3)
        if free is None:
            free = number("free_vram_bytes", "free_bytes", divisor=1024.0**3)
        # Common nvidia-smi/test probe form is MiB.
        if total is None:
            total = number("total_vram_mb", "total_mb", divisor=1024.0)
        if free is None:
            free = number("free_vram_mb", "free_mb", divisor=1024.0)
        if total is None or free is None or total <= 0 or free < 0 or free > total:
            return None
        observed_index = observed.get("index", index)
        try:
            if int(observed_index) != index:
                return None
        except (TypeError, ValueError):
            return None
        return GPUState(
            index=index,
            total_vram_gb=total,
            free_vram_gb=free,
            name=(str(observed.get("name")) if observed.get("name") is not None else None),
        )

    def _probe_gpu(self, key: str) -> GPUState:
        try:
            index = int(key.split(":", 1)[1])
        except (IndexError, ValueError):
            raise ResourceUnavailableError(
                "runtime GPU device index is invalid",
                details={"resource_key": key},
            )
        probe = self.gpu_probe
        observed: Any = None
        try:
            if probe is not None:
                method = getattr(probe, "probe", None)
                if callable(method):
                    observed = method(index)
                elif callable(probe):
                    observed = probe(index)
                elif isinstance(probe, Mapping):
                    observed = probe.get(index, probe.get(str(index), probe.get(key)))
        except Exception as exc:
            raise ResourceUnavailableError(
                "runtime GPU memory state is unavailable",
                details={"resource_key": key, "index": index, "reason": str(exc)},
            ) from exc
        state = self._normalize_gpu_state(index, observed)
        if state is None:
            raise ResourceUnavailableError(
                "runtime GPU memory state is unavailable",
                details={
                    "resource_key": key,
                    "index": index,
                    "reason": "unknown_gpu_state",
                    "gpu_state": "unknown",
                },
            )
        return state

    def probe_gpu(self, index: int | str) -> GPUState:
        """Expose one normalized probe result for diagnostics/tests."""

        return self._probe_gpu(f"gpu:{int(index)}")

    def acquire(
        self,
        profile: RuntimeProfile | Mapping[str, Any],
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> ResourceLease:
        value = profile if isinstance(profile, RuntimeProfile) else RuntimeProfile.model_validate(profile)
        key = resource_key_for_profile(value)
        profile_capacity, exclusive = self._profile_capacity(value)
        gpu_state = self._probe_gpu(key) if key.startswith("gpu:") else None

        def validate_gpu_state(observed: GPUState | None) -> None:
            if observed is None:
                return
            requested_vram = float(value.reserved_vram_gb or 0.0) + float(value.vram_headroom_gb or 0.0)
            if requested_vram > observed.total_vram_gb or requested_vram > observed.free_vram_gb:
                raise ResourceUnavailableError(
                    "runtime GPU does not have enough available VRAM for this profile",
                    details={
                        "resource_key": key,
                        "run_id": run_id,
                        "required_vram_gb": requested_vram,
                        "reserved_vram_gb": value.reserved_vram_gb,
                        "vram_headroom_gb": value.vram_headroom_gb,
                        "free_vram_gb": observed.free_vram_gb,
                        "total_vram_gb": observed.total_vram_gb,
                    },
                )

        validate_gpu_state(gpu_state)
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            while True:
                holders = self._by_resource.setdefault(key, set())
                configured_capacity = self._capacities.get(key)
                if configured_capacity is None:
                    # Every physical GPU is generation-exclusive.  CPU/test
                    # resources may use the profile's declared concurrency.
                    desired_capacity = 1 if key.startswith("gpu:") else profile_capacity
                    previous_capacity = self._effective_capacities.get(key) if holders else None
                    capacity = (
                        min(previous_capacity, desired_capacity)
                        if previous_capacity is not None
                        else desired_capacity
                    )
                else:
                    capacity = 1 if key.startswith("gpu:") else min(configured_capacity, profile_capacity)
                self._effective_capacities[key] = capacity
                blocked = bool(holders) if key.startswith("gpu:") else (bool(holders) if exclusive else len(holders) >= capacity)
                if not blocked:
                    if key.startswith("gpu:"):
                        # A waiter may sit behind another generation long
                        # enough for free memory to change.  Re-probe at the
                        # actual lease boundary instead of trusting the
                        # observation taken before waiting.
                        gpu_state = self._probe_gpu(key)
                        validate_gpu_state(gpu_state)
                    lease = ResourceLease(
                        id=str(uuid.uuid4()),
                        resource_key=key,
                        run_id=str(run_id),
                        profile_id=value.id,
                        acquired_at=time.time(),
                        reserved_vram_gb=value.reserved_vram_gb,
                        vram_headroom_gb=value.vram_headroom_gb,
                        exclusive_device=exclusive,
                        observed_total_vram_gb=(gpu_state.total_vram_gb if gpu_state is not None else None),
                        observed_free_vram_gb=(gpu_state.free_vram_gb if gpu_state is not None else None),
                    )
                    self._leases[lease.id] = lease
                    holders.add(lease.id)
                    if exclusive:
                        self._exclusive.add(key)
                    return lease
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ResourceUnavailableError(
                            "runtime resource is busy",
                            details={"resource_key": key, "run_id": run_id, "capacity": capacity},
                        )
                    self._lock.wait(timeout=remaining)
                else:
                    self._lock.wait()

    def release(self, lease: ResourceLease | str) -> bool:
        lease_id = lease.id if isinstance(lease, ResourceLease) else str(lease)
        with self._lock:
            value = self._leases.pop(lease_id, None)
            if value is None:
                return False
            holders = self._by_resource.get(value.resource_key)
            if holders is not None:
                holders.discard(lease_id)
                if not holders:
                    self._by_resource.pop(value.resource_key, None)
                    self._exclusive.discard(value.resource_key)
                    if value.resource_key not in self._capacities:
                        self._effective_capacities.pop(value.resource_key, None)
            self._lock.notify_all()
            return True

    def try_acquire(
        self,
        profile: RuntimeProfile | Mapping[str, Any],
        run_id: str,
    ) -> ResourceLease | None:
        try:
            return self.acquire(profile, run_id, timeout=0.0)
        except ResourceUnavailableError:
            return None

    release_lease = release

    def release_run(self, run_id: str) -> int:
        with self._lock:
            lease_ids = [item.id for item in self._leases.values() if item.run_id == str(run_id)]
        return sum(1 for lease_id in lease_ids if self.release(lease_id))

    def leases(self) -> list[ResourceLease]:
        with self._lock:
            return list(self._leases.values())

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            resources = {}
            keys = set(self._capacities) | set(self._by_resource) | set(self._effective_capacities)
            for key in sorted(keys):
                resources[key] = {
                    "capacity": self._effective_capacities.get(
                        key,
                        self._capacities.get(key, self.default_gpu_capacity),
                    ),
                    "active": len(self._by_resource.get(key, set())),
                    "lease_ids": sorted(self._by_resource.get(key, set())),
                }
            return {
                "resources": resources,
                "leases": [item.as_dict() for item in self._leases.values()],
                "gpu_count": self.gpu_count,
            }

    @contextmanager
    def lease(
        self,
        profile: RuntimeProfile | Mapping[str, Any],
        run_id: str,
        *,
        timeout: float | None = None,
    ) -> Iterator[ResourceLease]:
        value = self.acquire(profile, run_id, timeout=timeout)
        try:
            yield value
        finally:
            self.release(value)


__all__ = [
    "ResourceUnavailableError",
    "GPUProbe",
    "GPUState",
    "NvidiaGPUProbe",
    "NvidiaSmiGPUProbe",
    "NvidiaGpuProbe",
    "ResourceLease",
    "resource_key_for_profile",
    "ResourceScheduler",
]
