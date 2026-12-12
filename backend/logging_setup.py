"""Small local logging setup with date-based, rotating log files."""

from __future__ import annotations

import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(log_dir: str | Path = "logs", *, level: int = logging.INFO) -> logging.Logger:
    """Configure and return the ``minimax`` logger.

    A date-stamped filename is created at startup (``app_YYYYMMDD.log``), and
    rotation by size prevents a long-running local UI from filling the disk.
    Existing handlers installed by a test runner or an embedding application
    are left intact; duplicate handlers from repeated ``create_app`` calls are
    avoided.
    """

    path = Path(log_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("minimax")
    logger.setLevel(level)
    logger.propagate = False
    filename = path / f"app_{datetime.now().strftime('%Y%m%d')}.log"
    key = str(filename.resolve())
    if not any(getattr(handler, "_minimax_path", None) == key for handler in logger.handlers):
        handler = RotatingFileHandler(filename, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        handler._minimax_path = key  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("minimax")


__all__ = ["configure_logging", "get_logger"]
