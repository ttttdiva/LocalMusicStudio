"""Backward-compatible Diffusers backend import path.

The real implementation now lives in the MiniMax Music 3 runtime adapter.
"""

from .engines.minimax_music3 import (
    GenerationOutput,
    MiniMaxMusic3RuntimeAdapter,
    torch_dtype,
)

DiffusersBackend = MiniMaxMusic3RuntimeAdapter

__all__ = [
    "DiffusersBackend",
    "GenerationOutput",
    "torch_dtype",
]
