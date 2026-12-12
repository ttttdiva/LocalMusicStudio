"""MiniMax Music 3 local backend package.

Keep package imports ML-light.  In particular, importing a child module such
as ``backend.runtime_workers`` or ``backend.queue`` must not import
``backend.app`` and construct the process-wide FastAPI application (which in
turn used to instantiate ``ModelManager``).  Compatibility names remain
available through module-level lazy attribute resolution.
"""

from typing import Any

from .config import MODEL_ID


def create_app(*args: Any, **kwargs: Any):
    """Lazily import and construct an application instance."""

    from .app import create_app as _create_app

    return _create_app(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "app":
        from .app import app

        return app
    if name in {"ModelManager", "get_model_manager"}:
        from .model_manager import ModelManager, get_model_manager

        return {"ModelManager": ModelManager, "get_model_manager": get_model_manager}[name]
    raise AttributeError(name)


__all__ = ["app", "create_app", "MODEL_ID", "ModelManager", "get_model_manager"]
