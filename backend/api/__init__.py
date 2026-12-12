"""API package compatibility exports."""

from ..app import create_app
from ..schemas import *  # noqa: F401,F403

__all__ = ["create_app"]
