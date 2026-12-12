"""Concrete engine implementations."""

from .minimax_music3 import (
    MiniMaxMusic3ExecutionAdapter,
    MiniMaxMusic3RuntimeAdapter,
    MiniMaxMusic3Task,
    build_minimax_registration,
)

__all__ = [
    "MiniMaxMusic3ExecutionAdapter",
    "MiniMaxMusic3RuntimeAdapter",
    "MiniMaxMusic3Task",
    "build_minimax_registration",
]
