from __future__ import annotations

import json

from backend.workers.acestep_worker import AceStepWorker, AceStepWorkerError


def test_ace_error_payload_promotes_nested_initialization_diagnostics() -> None:
    """The child envelope keeps component diagnostics without ACE imports."""

    low_level = RuntimeError("CUDA allocator could not reserve memory")
    component = AceStepWorkerError(
        "ACE-Step DiT initialization was not successful",
        details={
            "stage": "dit",
            "status": "checkpoint load failed",
            "device": "cuda:0",
            "memory_mode": "aggressive",
            "model_path": "C:/private/checkpoints",
        },
        cause=low_level,
    )
    wrapped = AceStepWorkerError(
        "ACE-Step service initialization failed",
        details={
            "action": "verify_acestep_snapshot_and_runtime",
            "model_path": "C:/private/checkpoints",
        },
        cause=component,
    )

    payload = AceStepWorker._error_payload(wrapped, run_id="run-1")

    assert payload["code"] == "runtime_acestep_worker_error"
    assert payload["run_id"] == "run-1"
    details = payload["details"]
    assert details["stage"] == "dit"
    assert details["status"] == "checkpoint load failed"
    assert details["device"] == "cuda:0"
    assert details["memory_mode"] == "aggressive"
    assert details["cause"]["code"] == "runtime_acestep_worker_error"
    assert details["cause"]["details"]["model_path"] == "C:/private/checkpoints"
    assert details["cause_details"]["stage"] == "dit"
    assert details["cause"]["cause"]["message"] == str(low_level)
    # The result is suitable for the versioned JSON-lines protocol even when
    # the original cause has no structured ``details`` mapping.
    json.dumps(payload)


def test_ace_load_failure_cleanup_is_best_effort() -> None:
    class Handler:
        def __init__(self, *, fail: bool = False) -> None:
            self.calls: list[str] = []
            self.fail = fail

        def cleanup(self) -> None:
            self.calls.append("cleanup")
            if self.fail:
                raise RuntimeError("teardown failed")

    class Cuda:
        def __init__(self) -> None:
            self.empty_cache_calls = 0

        def is_available(self) -> bool:
            return True

        def empty_cache(self) -> None:
            self.empty_cache_calls += 1

    class Torch:
        def __init__(self) -> None:
            self.cuda = Cuda()

    dit = Handler(fail=True)
    lm = Handler()
    torch_module = Torch()

    # Teardown failures are swallowed, while both partially-created handlers
    # and an available CUDA cache are still cleaned up.
    AceStepWorker._cleanup_partial_handlers(dit, lm, torch_module=torch_module)

    assert dit.calls == ["cleanup"]
    assert lm.calls == ["cleanup"]
    assert torch_module.cuda.empty_cache_calls == 1
