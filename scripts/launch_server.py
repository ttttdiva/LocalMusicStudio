#!/usr/bin/env python3
"""Canonical launcher for the MiniMax Music 3 backend."""

from __future__ import annotations

import uvicorn

from backend.config import AppSettings


def main() -> None:
    settings = AppSettings.from_sources()
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        factory=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
