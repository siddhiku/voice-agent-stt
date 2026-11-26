"""Uniform logging + JSONL metrics sinks.

Everything that reports progress or metrics goes through here so that Kaggle
notebook output and offline runs look the same, and so telemetry can be parsed
programmatically later (Phase 2 latency reports reuse ``append_jsonl``).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

__all__ = ["get_logger", "append_jsonl", "read_jsonl", "stage_timer", "log_kv"]

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger("voice_agent")
    root.setLevel(os.environ.get("VA_LOG_LEVEL", "INFO").upper())
    root.handlers = [handler]
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(f"voice_agent.{name}")


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one JSON object per line. Used for metrics/telemetry streams."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


@contextmanager
def stage_timer(logger: logging.Logger, label: str, **fields: Any) -> Iterator[Dict[str, Any]]:
    """Time a stage and log elapsed milliseconds.

    Yields a mutable dict so callers can attach extra fields discovered mid-stage.
    """
    start = time.perf_counter()
    payload: Dict[str, Any] = dict(fields)
    try:
        yield payload
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        payload["elapsed_ms"] = round(elapsed_ms, 2)
        log_kv(logger, label, payload)


def log_kv(logger: logging.Logger, label: str, fields: Dict[str, Any]) -> None:
    rendered = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.info("%s | %s", label, rendered)
