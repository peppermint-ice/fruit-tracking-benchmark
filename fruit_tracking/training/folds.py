"""Plant groups for training without leakage, and which fruit model a take must use.

The 24 plants are shuffled (fixed seed) and split into 4 groups of 6.
  fold k model   trained on the 18 plants outside group k; used for every reference take of a plant in group k
  final model    trained on all plants; used only for full-corpus runs (step 6)

So a reference take is never scored with an appearance model that saw its plant.
"""
from __future__ import annotations

import random
from pathlib import Path

from ..config import CONFIG, read_config, work_dir
from ..data import TakeId


def plants() -> list[int]:
    """The 24 plants (from the frozen reference-take list, which covers every plant), the same on every machine."""
    import json
    takes = json.loads((CONFIG / "reference_takes.json").read_text())["takes"]
    return sorted({TakeId.parse(t["take"]).plant for t in takes})


def groups() -> list[list[int]]:
    settings = read_config("training.yaml")["folds"]
    order = plants()
    random.Random(settings["seed"]).shuffle(order)
    n = settings["groups"]
    return [sorted(order[k::n]) for k in range(n)]


def fold_of(plant: int) -> int:
    for k, group in enumerate(groups()):
        if plant in group:
            return k
    raise KeyError(f"Plant {plant} is in no group")


def split(fold: int | None) -> dict[str, list[int]]:
    """Training, validation and held-out plants of a fold (fold None = the final model on all plants)."""
    settings = read_config("training.yaml")["folds"]
    held_out = [] if fold is None else groups()[fold]
    rest = [p for p in plants() if p not in held_out]
    validation = sorted(random.Random(settings["seed"] + (fold if fold is not None else 99)).sample(
        rest, settings["validation_plants_per_fold"]))
    return {"train": [p for p in rest if p not in validation], "validation": validation, "held_out": held_out}


def model_dir(fold: int | None) -> Path:
    return work_dir("training", "final" if fold is None else f"fold{fold}")


MODEL_FILES = {"mars": "mars_fruit.pt", "osnet_ain": "osnet_ain_fruit.pth.tar", "aflink": "aflink_fruit.pth"}


def fruit_checkpoint(model: str, plant: int, production: bool) -> Path:
    """The fruit-trained weight file to use for a take of `plant`."""
    path = model_dir(None if production else fold_of(plant)) / MODEL_FILES[model]
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run step 3 (scripts/03_train.py) first")
    return path
