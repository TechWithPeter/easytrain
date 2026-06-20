"""Logging and small shared helpers."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime

_LOGGER_NAME = "easytrain"


def setup_logging(logs_dir: str, level: int = logging.INFO) -> logging.Logger:
    """Configure a logger that writes to stdout and a timestamped file in ``logs_dir``."""
    os.makedirs(logs_dir, exist_ok=True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    file_handler = logging.FileHandler(os.path.join(logs_dir, f"easytrain-{stamp}.log"))
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def human_int(n: int) -> str:
    """Format a parameter count like 7000000000 -> '7.0B'."""
    for unit, size in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def is_available(module_name: str) -> bool:
    """Return True if a module can be imported, without importing it into the caller."""
    import importlib.util

    return importlib.util.find_spec(module_name) is not None
