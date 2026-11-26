"""Lightweight YAML-backed config loading.

Deliberately dependency-free (no pydantic) so the same module imports cleanly on
a bare Kaggle/Colab image. Configs are plain nested dicts; attribute access is
provided for readability.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

__all__ = ["Config", "load_config", "deep_update", "PROJECT_ROOT"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """A dict with recursive attribute access: ``cfg.train.output_dir``."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - developer error
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, key: str, default: str | None = None) -> Path:
        """Resolve a config string to an absolute path relative to the repo root."""
        raw = self.get(key, default)
        if raw is None:
            raise KeyError(f"Missing required path key: {key}")
        path = Path(raw)
        return path if path.is_absolute() else (PROJECT_ROOT / path)


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (returns a new dict)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: List[str] | None = None) -> Config:
    """Load a YAML config, optionally applying ``key.sub=value`` overrides.

    ``overrides`` uses YAML-parsed values so ``--set train.fp16=false`` and
    ``--set train.learning_rate=5e-4`` both behave sensibly from the CLI.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Bad --set value (expected key=value): {override!r}")
        dotted, raw_value = override.split("=", 1)
        keys = dotted.split(".")
        node: Dict[str, Any] = data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw_value)

    return Config(data)
