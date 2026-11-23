"""Resolve data paths from local_config.json (same convention as R/00)."""

from __future__ import annotations

import json
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_local_config() -> dict:
    root = repo_root()
    for name in ("local_config.json", "local_config.example.json"):
        path = root / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("Missing local_config.json / local_config.example.json")


def pathogen_data_root() -> Path:
    cfg = load_local_config()
    root = Path(cfg["pathogen_data_root"])
    if not root.is_absolute():
        root = (repo_root() / root).resolve()
    return root.resolve()


def counts_weekly_path() -> Path:
    cfg = load_local_config()
    return (
        pathogen_data_root()
        / cfg.get("processed_subdir", "processed_data")
        / cfg.get("counts_weekly", "cities/city_weekly_pathogen_counts.csv")
    )


def climate_dir() -> Path:
    cfg = load_local_config()
    return (
        pathogen_data_root()
        / cfg.get("processed_subdir", "processed_data")
        / cfg.get("climate_subdir", "climate")
    )


def output_root(*parts: str) -> Path:
    path = repo_root() / "output"
    for part in parts:
        path = path / part
    return path
