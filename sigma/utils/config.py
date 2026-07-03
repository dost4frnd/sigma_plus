"""Minimal configuration system.

We deliberately avoid heavy config frameworks. A run is described by a YAML file
under ``configs/``; this module loads it into a dotted-access dict and supports
CLI overrides of the form ``a.b.c=value``. This is what replaces the original
prototype's "comment/uncomment one of four pooling classes" approach: the pooling
variant and scan directions are now ordinary config fields.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, Dict, List

import yaml


class Config(dict):
    """Dict with attribute access and recursive wrapping.

    ``cfg.model.dim`` works as well as ``cfg["model"]["dim"]``.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self.items():
            out[k] = v.to_dict() if isinstance(v, Config) else v
        return out


def _coerce(value: str) -> Any:
    """Best-effort literal parsing for CLI override values."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _deep_update(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path, overrides: List[str] | None = None) -> Config:
    """Load a YAML config, applying an optional ``base`` include and CLI overrides.

    A config may contain a top-level ``base: <path>`` key; that file is loaded
    first and the current file is merged on top. This lets ablation configs be a
    few lines that inherit ``default.yaml``.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "base" in raw:
        base_path = (path.parent / raw.pop("base")).resolve()
        base = load_config(base_path).to_dict()
        raw = _deep_update(base, raw)

    cfg = Config(copy.deepcopy(raw))

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Malformed override '{override}', expected key=value")
        key, value = override.split("=", 1)
        node: Dict[str, Any] = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, Config())
        node[parts[-1]] = _coerce(value)

    return cfg
