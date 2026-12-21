"""Load the YAML configuration in `config/`.

`paths.yaml` holds data locations; `paths.local.yaml` (not in git) may override any of them,
for example on Colab where the data sits under /content.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config"


def _read(name: str) -> dict:
    path = CONFIG / name
    return yaml.safe_load(path.read_text()) if path.exists() else {}


@lru_cache
def read_config(name: str) -> dict:
    """Any other file in config/ (e.g. training.yaml)."""
    return _read(name)


@lru_cache
def paths() -> dict[str, Path]:
    """All data locations as absolute paths."""
    raw = {**_read("paths.yaml"), **_read("paths.local.yaml")}
    root = Path(raw.pop("data_root")).expanduser()
    result = {"data_root": root}
    for key, value in raw.items():
        if key in ("drive_remote", "image_prefix_from"):
            result[key] = value          # not a local path (rclone remote; prefix as stored in the inputs)
            continue
        p = Path(value).expanduser()
        result[key] = p if p.is_absolute() else root / p
    return result


@lru_cache
def methods() -> dict[str, dict]:
    """The 24 methods (config/methods.yaml), in file order."""
    return _read("methods.yaml")


@lru_cache
def search_space() -> dict:
    return _read("search_space.yaml")


@lru_cache
def compute() -> dict:
    return _read("compute.yaml")


def default_settings(method: str) -> dict:
    """The author default of every searched setting of one method."""
    space = search_space()["methods"][method]
    return {name: spec["default"] for name, spec in space.items()}


def work_dir(*parts: str) -> Path:
    """A folder inside the work directory, created on demand."""
    folder = paths()["work"].joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder
