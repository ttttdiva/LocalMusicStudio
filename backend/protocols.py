"""Backend protocol used to keep future SGLang/ComfyUI implementations isolated."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MusicGenerationBackend(Protocol):
    async def load(self, **kwargs: Any) -> Any: ...

    async def unload(self) -> Any: ...

    async def generate(self, **kwargs: Any) -> Any: ...

    def status(self) -> dict[str, Any]: ...


__all__ = ["MusicGenerationBackend"]
