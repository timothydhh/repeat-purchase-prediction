"""Small helpers: JSON writing, directory creation, logging, timing."""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


def get_logger(name: str = "repeat_purchase") -> logging.Logger:
    """Console logger with timestamps (configured once)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dir(path: Path | str) -> Path:
    """Create `path` (and parents) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj):
    """Make numpy / pandas scalars JSON serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot serialise {type(obj)}")


def write_json(obj, path: Path | str) -> None:
    """Write `obj` as indented JSON (creating parent directories)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


@contextmanager
def timed(label: str, logger: logging.Logger | None = None, store: dict | None = None):
    """Context manager that logs (and optionally stores) elapsed seconds."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if logger is not None:
        logger.info("%s done in %.1fs", label, elapsed)
    if store is not None:
        store[label] = round(elapsed, 2)
