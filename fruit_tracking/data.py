"""Reading one take: its frames, detections and masks.

Each take has one frozen input database (`input.sqlite`) with two tables:
  frames(seq, take, payload)   payload = JSON: frame number, image path, width, height, observations
  masks(key, x, y, h, w, packed)   the detection's mask, cropped to its bounding rectangle and bit-packed

An observation (detection) has:
  key      unique id, e.g. "p02_r01_t02_f000001:D0" (plant 2, view 1, take 2, frame 1, detection 0)
  bbox     [x1, y1, x2, y2] in pixels
  center   [x, y] in pixels
  score    YOLO confidence (inputs hold every red-fruit detection with score ≥ 0.25;
           red = the mask has a coherent red patch, rule in tomato_uncovered docs/PERSISTENT_RED_FRUIT_TRACKING.md)
  radius_px, appearance (colour histogram), xyz (3D position, may be null)

Masks are read one frame at a time, so a take never has to fit in memory.
"""
from __future__ import annotations

import os

import json
import re
import sqlite3
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import paths

TAKE_NAME = re.compile(r"p(\d{3})_r(\d{2})(?:_part(\d))?_t(\d{2})")


@dataclass(frozen=True)
class TakeId:
    """One take. `part` > 0 only where a view was split because the camera moved mid-rotation (P035 R02);
    the parts are treated as two separate views."""
    plant: int
    view: int
    take: int
    part: int = 0

    @property
    def name(self) -> str:
        part = f"_part{self.part}" if self.part else ""
        return f"p{self.plant:03d}_r{self.view:02d}{part}_t{self.take:02d}"

    @property
    def view_key(self) -> tuple[int, int, int]:
        return (self.plant, self.view, self.part)

    @classmethod
    def parse(cls, name: str) -> "TakeId":
        match = TAKE_NAME.fullmatch(name)
        if not match:
            raise ValueError(f"Not a take name: {name!r} (expected e.g. p002_r01_t02 or p035_r02_part1_t05)")
        plant, view, part, take = match.groups()
        return cls(int(plant), int(view), int(take), int(part or 0))

    def resolved(self) -> "TakeId":
        """The same take under its stored name: a take of a split view is found under its part."""
        if self.part:
            return self
        for root in (paths()["take_inputs"], paths()["legacy_take_inputs"]):
            if (root / self.name).is_dir():
                return self
            parts = sorted(root.glob(f"p{self.plant:03d}_r{self.view:02d}_part*_t{self.take:02d}"))
            if len(parts) == 1:
                return TakeId.parse(parts[0].name)
        return self

    def __str__(self) -> str:
        return self.name


def input_database(take: TakeId) -> Path:
    """The frozen input of a take. New inputs first, then the earlier per-take inputs (same format)."""
    take = take.resolved()
    for root in (paths()["take_inputs"], paths()["legacy_take_inputs"]):
        candidate = root / take.name / "input.sqlite"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No input database for {take} (run scripts/00_prepare_inputs.py)")


def all_takes() -> list[TakeId]:
    """Every take that has an input database."""
    names = set()
    for root in (paths()["take_inputs"], paths()["legacy_take_inputs"]):
        if root.is_dir():
            names |= {p.parent.name for p in root.glob("p*_r*_t*/input.sqlite")}
    return sorted((TakeId.parse(n) for n in names), key=lambda t: (t.plant, t.view, t.part, t.take))


class Take:
    """Read-only access to one take. Use as a context manager."""

    def __init__(self, take: TakeId):
        self.id = take
        self.path = input_database(take)
        self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        self.frames: list[dict] = [json.loads(p) for (p,) in self._db.execute("select payload from frames order by seq")]
        if not self.frames:
            raise ValueError(f"{take} has no frames")
        self.width = self.frames[0]["width"]
        self.height = self.frames[0]["height"]

    def __enter__(self) -> "Take":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def observations(self) -> Iterator[dict]:
        for frame in self.frames:
            yield from frame["observations"]

    def image(self, frame: dict) -> np.ndarray:
        """The frame's BGR image (as OpenCV reads it)."""
        import cv2
        path = frame["image"]
        settings = paths()
        if "image_prefix_from" in settings and path.startswith(settings["image_prefix_from"]):
            # On another machine (Colab) the images sit elsewhere; paths.local.yaml says where.
            # FT_IMAGE_PREFIX_TO overrides it for one process (frames staged on a node's local disk).
            target = os.environ.get("FT_IMAGE_PREFIX_TO") or str(settings["image_prefix_to"])
            path = target + path[len(settings["image_prefix_from"]):]
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        return image

    def masks(self, frame: dict) -> list[np.ndarray]:
        """Full-size boolean mask of every detection in the frame, in observation order."""
        result = []
        for observation in frame["observations"]:
            x, y, h, w, packed = self._db.execute(
                "select x, y, h, w, packed from masks where key = ?", (observation["key"],)).fetchone()
            crop = np.unpackbits(np.frombuffer(zlib.decompress(packed), np.uint8), bitorder="big")[: h * w]
            mask = np.zeros((frame["height"], frame["width"]), bool)
            mask[y:y + h, x:x + w] = crop.reshape(h, w).astype(bool)
            result.append(mask)
        return result
