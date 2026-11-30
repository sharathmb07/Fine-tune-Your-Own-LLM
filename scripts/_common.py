"""Shared path and serialization helpers for CLI scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_src_on_path() -> Path:
    """Ensure local `src/` directory is importable when running scripts directly."""
    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load config files (`pip install pyyaml`).") from exc

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def save_json(path: Path, payload: Any) -> None:
    """Write formatted UTF-8 JSON to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
