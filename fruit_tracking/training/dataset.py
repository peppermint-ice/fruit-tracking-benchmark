"""Pseudo-identity training data for MARS, OSNet-AIN and AFLink.

There are no reviewed identities outside the 50 reference takes, and those are only for testing. Training
identities come from two trackers of different families (Cutie and Ultrack, author defaults, per take):
a group of detections is one pseudo-identity when both trackers gave all of them the same identity.
Two different families rarely make the same mistake, so agreed groups are mostly correct.

Output (<work>/training/data):
  index.csv            one row per crop: plant, view, take, frame, detection, pid, box, crop box, crop file
  crops/<take>.zip     JPEG crops, each 2× the box size around the box (room for box jitter during training)
  tracklets/<take>.txt MOT rows (frame, pid, x, y, w, h) for AFLink

Reference takes are never included.
"""
from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from collections import defaultdict

import numpy as np

from ..config import default_settings, read_config, work_dir
from ..data import Take, TakeId, all_takes
from ..matching import box_iou
from ..reference import reviewed_takes
from ..runner import result_path

COLUMNS = ["plant", "view", "take", "frame", "seq", "det", "pid", "score",
           "x1", "y1", "x2", "y2", "cx1", "cy1", "cx2", "cy2", "file"]


def training_takes() -> list[TakeId]:
    """One random take per view (seeded), never one of the 50 frozen reference takes.

    Drawn from the frozen take list (config/takes.json) so the choice does not change as reviews are added."""
    from ..inputs import frozen_takes
    from ..reference_takes import frozen_selection
    settings = read_config("training.yaml")["pseudo_identities"]
    reference = {TakeId.parse(t["take"]) for t in frozen_selection()} | set(reviewed_takes())
    by_view = defaultdict(list)
    for take in frozen_takes():
        if take not in reference:
            by_view[take.view_key].append(take)
    rng = random.Random(settings["seed"])
    chosen = []
    for view in sorted(by_view):
        chosen += rng.sample(by_view[view], min(settings["takes_per_view"], len(by_view[view])))
    return chosen


def agreed_identities(take: TakeId) -> dict[str, str]:
    """{observation key: pseudo-identity} where the source trackers agree."""
    settings = read_config("training.yaml")["pseudo_identities"]
    runs = []
    for method in settings["sources"]:
        path = result_path(settings["run"], method, default_settings(method), take.name)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run the default {method} run on the training takes first")
        runs.append(json.loads(path.read_text())["identities"])
    groups = defaultdict(list)
    for key in runs[0]:
        ids = [r.get(key) for r in runs]
        if all(i is not None for i in ids):
            groups[tuple(ids)].append(key)
    result = {}
    for ids, keys in groups.items():
        if len(keys) >= settings["min_group_detections"]:
            pid = f"{take.name}|" + "|".join(ids)
            result.update({k: pid for k in keys})
    return result


def build() -> dict:
    """Write the training data; returns counts."""
    import cv2
    settings = read_config("training.yaml")["pseudo_identities"]
    folder = work_dir("training", "data")
    (folder / "crops").mkdir(exist_ok=True)
    (folder / "tracklets").mkdir(exist_ok=True)
    rows, counts = [], defaultdict(int)
    for take_id in training_takes():
        identities = agreed_identities(take_id)
        tracklet_rows, numbers = [], {}
        with Take(take_id) as take, zipfile.ZipFile(folder / "crops" / f"{take_id.name}.zip", "w") as archive:
            for frame in take.frames:
                observations = frame["observations"]
                boxes = np.asarray([o["bbox"] for o in observations], float).reshape(-1, 4)
                overlap = box_iou(boxes, boxes)
                np.fill_diagonal(overlap, 0)
                image = None
                for j, o in enumerate(observations):
                    pid = identities.get(o["key"])
                    counts["observations"] += 1
                    if pid is None:
                        continue
                    if overlap.shape[0] and overlap[j].max(initial=0) > settings["duplicate_iou"]:
                        counts["dropped_overlap"] += 1
                        continue
                    image = take.image(frame) if image is None else image
                    x1, y1, x2, y2 = o["bbox"]
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    half_w = (x2 - x1) * settings["crop_context"] / 2
                    half_h = (y2 - y1) * settings["crop_context"] / 2
                    left, top = int(max(0, cx - half_w)), int(max(0, cy - half_h))
                    right, bottom = int(min(take.width, cx + half_w)), int(min(take.height, cy + half_h))
                    member = f"{frame['seq']:06d}_{j:03d}.jpg"
                    archive.writestr(member, cv2.imencode(".jpg", image[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                    rows.append({"plant": take_id.plant, "view": take_id.view, "take": take_id.take, "frame": frame["frame"],
                                 "seq": frame["seq"], "det": j, "pid": pid, "score": o["score"],
                                 "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                 "cx1": x1 - left, "cy1": y1 - top, "cx2": x2 - left, "cy2": y2 - top,
                                 "file": f"crops/{take_id.name}.zip:{member}"})
                    tracklet_rows.append([frame["seq"], numbers.setdefault(pid, len(numbers) + 1), x1, y1, x2 - x1, y2 - y1])
                    counts["crops"] += 1
        np.savetxt(folder / "tracklets" / f"{take_id.name}.txt", np.asarray(tracklet_rows).reshape(-1, 6), delimiter=",", fmt="%.3f")
        counts["takes"] += 1
    with (folder / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts["identities"] = len({r["pid"] for r in rows})
    (folder / "manifest.json").write_text(json.dumps({"settings": settings, "counts": counts}, indent=1))
    return dict(counts)


class Crops:
    """Read the training crops (images are cached in memory once read)."""

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.root = work_dir("training", "data")
        with (self.root / "index.csv").open() as f:
            self.rows = list(csv.DictReader(f))
        for r in self.rows:
            for k in ("plant", "view", "take", "frame", "seq", "det"):
                r[k] = int(r[k])
            for k in ("score", "x1", "y1", "x2", "y2", "cx1", "cy1", "cx2", "cy2"):
                r[k] = float(r[k])
        self.archives: dict[str, zipfile.ZipFile] = {}
        self.cache: dict[int, np.ndarray] = {}

    def image(self, i: int) -> np.ndarray:
        if i not in self.cache:
            name, member = self.rows[i]["file"].split(":")
            if name not in self.archives:
                self.archives[name] = zipfile.ZipFile(self.root / name)
            data = np.frombuffer(self.archives[name].read(member), np.uint8)
            self.cache[i] = self.cv2.imdecode(data, self.cv2.IMREAD_COLOR)
        return self.cache[i]

    def of_plants(self, plants: list[int]) -> list[int]:
        chosen = set(plants)
        return [i for i, r in enumerate(self.rows) if r["plant"] in chosen]
