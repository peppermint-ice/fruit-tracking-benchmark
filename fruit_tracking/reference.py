"""Reference tracks: the reviewed fruit identity of every detection in a reviewed take.

File format (one file per take, `<reference>/<take>.json`):
    {
      "take": "p002_r01_t02",
      "labels": {"p02_r01_t02_f000001:D0": "A", ...},   # observation key -> fruit letter, or an exclusion code
      "status": "user-reviewed 2026-12-20",
      "source": "how the labels were made"
    }

Exclusion codes (these detections are not scored):
    "X"          not a fruit
    "M:<a>,<b>"  one box covering several fruits
    "S:<a>"      a duplicate piece of a fruit that already has a detection in this frame

Events derived from the labels:
    reappearance  a fruit is missing for ≥ 1 frame and then detected again
    jump          a fruit moves more than 40 px between two consecutive frames
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from .config import paths
from .data import Take, TakeId

JUMP_PX = 40


def is_scored(label: str) -> bool:
    return label != "X" and label[:2] not in ("M:", "S:")


@dataclass
class Reference:
    take: TakeId
    fruit: dict[str, str]                       # scored observation key -> fruit
    frame: dict[str, int]                       # observation key -> frame number
    center: dict[str, tuple[float, float]]      # observation key -> pixel centre
    reappearances: list[tuple[str, str, str, int]] = field(default_factory=list)   # fruit, before, after, gap frames
    jumps: list[tuple[str, str, str, float]] = field(default_factory=list)         # fruit, before, after, pixels

    @property
    def keys(self) -> list[str]:
        return list(self.fruit)

    @property
    def plant(self) -> int:
        return self.take.plant


def _labels_from_legacy(take: TakeId, frames: list[dict]) -> dict[str, str]:
    """The first 11 reviewed takes store labels per frame and detection index; convert to observation keys."""
    raw = json.loads((paths()["legacy_reference"] / take.name / "ground_truth.json").read_text())
    labels = {}
    for frame in frames:
        per_detection = raw["assignments"].get(str(frame["frame"]), {})
        for observation in frame["observations"]:
            detection = "D" + observation["key"].split(":D")[1]
            if detection in per_detection:
                labels[observation["key"]] = per_detection[detection]
    return labels


def reviewed_takes() -> list[TakeId]:
    """Every take with reviewed labels (new format first, then the first 11 in the legacy folder)."""
    names = {p.stem for p in paths()["reference"].glob("p*_r*_t*.json")}
    legacy = paths()["legacy_reference"]
    names |= {p.parent.name for p in legacy.glob("p*_r*_t*/ground_truth.json")}
    return sorted((TakeId.parse(n) for n in names), key=lambda t: (t.plant, t.view, t.part, t.take))


def load(take: TakeId) -> Reference:
    with Take(take) as data:
        frames = data.frames
    path = paths()["reference"] / f"{take.name}.json"
    labels = json.loads(path.read_text())["labels"] if path.exists() else _labels_from_legacy(take, frames)

    reference = Reference(take, {}, {}, {})
    for frame in frames:
        for observation in frame["observations"]:
            label = labels.get(observation["key"])
            if label is None or not is_scored(label):
                continue
            key = observation["key"]
            reference.fruit[key] = label
            reference.frame[key] = frame["frame"]
            reference.center[key] = tuple(observation["center"])

    by_fruit = defaultdict(list)
    for key, fruit in reference.fruit.items():
        by_fruit[fruit].append(key)
    for fruit, keys in by_fruit.items():
        keys.sort(key=reference.frame.get)
        for before, after in zip(keys, keys[1:]):
            gap = reference.frame[after] - reference.frame[before] - 1
            if gap > 0:
                reference.reappearances.append((fruit, before, after, gap))
            else:
                distance = math.dist(reference.center[before], reference.center[after])
                if distance > JUMP_PX:
                    reference.jumps.append((fruit, before, after, distance))
    return reference


def save(take: TakeId, labels: dict[str, str], status: str, source: str) -> None:
    """Write reviewed labels in the new format."""
    folder = paths()["reference"]
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"take": take.name, "labels": labels, "status": status, "source": source}
    (folder / f"{take.name}.json").write_text(json.dumps(payload, indent=1))
