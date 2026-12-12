"""Production-equivalent W6 browser server.

Runs the real FastAPI application and durable SQLite store with the code-owned
reference worker. The reference worker is dependency-light and is deliberately
bound to the catalog profiles at the factory seam, so browser acceptance tests
exercise the same scheduler, staging, events, lineage, and persistence paths
without requiring model weights or a GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.config import AppSettings  # noqa: E402
from backend.domain_store import DomainStore  # noqa: E402
from backend.worker_supervisor import WorkerSupervisor  # noqa: E402


def build_app(root: Path, *, frontend_dist: Path | None = None, composition_fixture: bool = False):
    root = root.expanduser().resolve()
    state_dir = root / "state"
    output_dir = root / "outputs"
    log_dir = root / "logs"
    for directory in (state_dir, output_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    import_root = root / "model-import-roots"
    adapter_fixture = import_root / "inbox" / "reference-lora"
    adapter_fixture.mkdir(parents=True, exist_ok=True)
    # A tiny valid PEFT manifest is sufficient for the dependency-free
    # reference worker to exercise the importer/runtime identity contract.
    # It is never loaded by a production ACE process.
    (adapter_fixture / "adapter_config.json").write_text(
        '{"peft_type":"LORA","base_model_name_or_path":"ignored-by-importer"}\n',
        encoding="utf-8",
    )
    (adapter_fixture / "adapter_model.safetensors").write_bytes(b"reference-lora-bytes")
    settings = AppSettings(
        output_dir=output_dir,
        log_dir=log_dir,
        state_dir=state_dir,
        frontend_dist=frontend_dist or REPO_ROOT / "frontend" / "dist",
        # The reference worker is explicitly selected below; no MiniMax or
        # ACE model paths are read by this browser harness.
        model_source="local",
        model_path=str(root / "reference-model"),
        model_import_roots=(import_root,),
        model_asset_root=root / "model-assets",
    )
    store = DomainStore(state_dir / "localmusicstudio.sqlite3")

    def reference_factory(profile):
        # Use the current interpreter for the dependency-free reference child,
        # while preserving the catalog-selected engine/profile identity and
        # staging-root trust boundary.
        worker_profile = profile.model_copy(update={"python_executable": sys.executable, "environment": None})
        env = {
            "LMS_WORKER_ENGINE_ID": profile.engine_id,
            "LMS_WORKER_PROFILE_ID": profile.id,
            "LMS_WORKER_ADAPTER_ID": profile.adapter_id,
            "LMS_WORKER_DEVICE": profile.device,
            "LMS_WORKER_DTYPE": profile.dtype,
            "LMS_WORKER_STAGING_ROOT": str(state_dir / "staging"),
        }
        return WorkerSupervisor(
            worker_profile,
            worker_module=("tests.browser.composition_worker"
                           if composition_fixture and profile.engine_id in {"yue2", "sheetsage2"}
                           else "backend.workers.reference_worker"),
            cwd=REPO_ROOT,
            startup_timeout=15,
            request_timeout=30,
            staging_root=state_dir / "staging",
            env=env,
        )

    # backend.app creates a default instance on import. Keep even that
    # instance inside the fixture tree when running from a normal checkout.
    with patch.dict(os.environ, {
        "LOCALMUSICSTUDIO_STATE_DIR": str(root / "default-app"),
        "LOCALMUSICSTUDIO_MODEL_IMPORT_ROOTS": str(import_root),
        "LOCALMUSICSTUDIO_MODEL_ASSET_ROOT": str(root / "model-assets"),
        "MINIMAX_OUTPUT_DIR": str(output_dir),
        "MINIMAX_LOG_DIR": str(log_dir),
    }):
        from backend.app import create_app

        app = create_app(
            settings,
            domain_store=store,
            runtime_worker_factory=reference_factory,
        )
    app.state.runtime_manager.scheduler.gpu_probe = lambda index: {
        "index": index, "name": "Synthetic browser GPU", "total_vram_gb": 48, "free_vram_gb": 48,
    }
    # Behave like an installation whose official ACE Music runtime and
    # weights are present (production Studio default) regardless of whether
    # this checkout's real runtime exists; the reference worker executes it.
    app.state.engine_registry.studio_default_check = lambda: True

    return app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8041)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / ".tmp" / "w6-browser")
    parser.add_argument("--frontend-dist", type=Path)
    parser.add_argument("--composition-fixture", action="store_true")
    args = parser.parse_args()

    import uvicorn

    app = build_app(args.root, frontend_dist=args.frontend_dist, composition_fixture=args.composition_fixture)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
