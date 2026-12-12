"""Real CPU audio-edit browser server; no reference worker or fake model.

Uses isolated app storage and the same production worker factory as start.py.
AuK is visible in the catalog, but this CPU acceptance harness never loads it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import AppSettings  # noqa: E402


def build_app(root: Path, *, frontend_dist: Path | None = None):
    root = root.expanduser().resolve()
    with patch.dict(os.environ, {
        "LOCALMUSICSTUDIO_STATE_DIR": str(root / 'default-app'),
        "LOCALMUSICSTUDIO_MODEL_IMPORT_ROOTS": str(root / 'imports'),
        "LOCALMUSICSTUDIO_MODEL_ASSET_ROOT": str(root / 'assets'),
        "MINIMAX_OUTPUT_DIR": str(root / 'outputs'),
        "MINIMAX_LOG_DIR": str(root / 'logs'),
    }):
        from backend.app import create_app

        app = create_app(AppSettings(
            output_dir=root / 'outputs', state_dir=root / 'state', log_dir=root / 'logs',
            frontend_dist=frontend_dist or ROOT / 'frontend' / 'dist',
            model_import_roots=(root / 'imports',), model_asset_root=root / 'assets',
        ))
    return app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8042)
    parser.add_argument('--root', type=Path, default=ROOT / '.tmp' / 'audio-browser')
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(build_app(args.root), host=args.host, port=args.port, log_level='warning')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
