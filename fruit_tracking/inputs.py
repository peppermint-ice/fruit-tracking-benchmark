"""Step 0: freeze the input of every take (frames + YOLO detections + masks) in one SQLite file.

Sources:
  within-view database (per plant)  frames, image paths and the red-fruit detections of each frame
  YOLO shards                       the original confidence and full-resolution mask of each detection
No identity, link or manual decision from earlier work is read: the input holds detections only.

All detections are kept (YOLO score ≥ 0.25, as stored); this repository never filters by score.
Each take is written to a temporary file and renamed when complete, so an interrupted run leaves no half input.
Masks are streamed one YOLO shard at a time (memory-mapped), never loaded whole.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
import zlib
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from .config import paths
from .data import TakeId

FIELDS = ("key", "index", "center", "bbox", "radius_px", "colour", "xyz", "sigma_m", "appearance", "contour", "points", "depth_reason")
SCHEMA = """
CREATE TABLE frames(seq INTEGER PRIMARY KEY, take INTEGER, payload TEXT);
CREATE TABLE masks(key TEXT PRIMARY KEY, x INTEGER, y INTEGER, h INTEGER, w INTEGER, packed BLOB);
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
"""


def source_database(plant: int) -> Path:
    root = paths()["within_view_databases"] / f"p{plant:03d}"
    selected = root / "selected" / "tracking.sqlite"      # identity-repair copy; frames and detections are the same
    return selected if selected.is_file() else root / "tracking.sqlite"


def takes_of_plant(plant: int) -> list[TakeId]:
    with closing(sqlite3.connect(f"file:{source_database(plant)}?mode=ro", uri=True)) as db:
        rows = db.execute("select distinct rotation, take from frames where frame > 0 order by rotation, take").fetchall()
    return [TakeId(plant, view, take).resolved() for view, take in rows]


def read_frames(take: TakeId) -> list[dict]:
    frames = []
    with closing(sqlite3.connect(f"file:{source_database(take.plant)}?mode=ro", uri=True)) as db:
        query = "select seq, frame, frame_key, payload from frames where rotation = ? and take = ? and frame > 0 order by frame"
        for source_seq, frame, frame_key, payload in db.execute(query, (take.view, take.take)):
            observations = []
            for (p,) in db.execute("select payload from observations where seq = ? order by detection", (source_seq,)):
                raw = json.loads(p)["observation"]
                observations.append({k: raw.get(k) for k in FIELDS})
            frames.append({"seq": len(frames), "source_seq": source_seq, "plant": take.plant, "rotation": take.view,
                           "take": take.take, "frame": frame, "frame_key": frame_key,
                           "image": json.loads(payload)["image"], "observations": observations})
    if not frames:
        raise ValueError(f"{take} has no frames in {source_database(take.plant)}")
    return frames


def locate_yolo_rows(frame_keys: set[str]) -> dict[str, tuple[Path, int, dict]]:
    """frame_key -> (shard .npz, row index, YOLO record) for the requested frames (one pass over the shard index)."""
    found = {}
    for index_file in sorted(paths()["yolo_shards"].glob("*.jsonl")):
        with index_file.open() as f:
            for row, line in enumerate(f):
                record = json.loads(line)
                if record["frame_key"] in frame_keys:
                    if record["frame_key"] in found:
                        raise ValueError(f"Duplicate YOLO frame {record['frame_key']}")
                    found[record["frame_key"]] = (index_file.with_suffix(".npz"), row, record)
    missing = frame_keys - set(found)
    if missing:
        raise ValueError(f"No YOLO output for {len(missing)} frames, e.g. {sorted(missing)[:3]}")
    return found


def prepare(take: TakeId, output_root: Path | None = None) -> Path:
    """Write <take_inputs>/<take>/input.sqlite; returns its path (skips a take that is already complete)."""
    from PIL import Image
    folder = (output_root or paths()["take_inputs"]) / take.name
    target = folder / "input.sqlite"
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    frames = read_frames(take)
    yolo = locate_yolo_rows({f["frame_key"] for f in frames})
    by_shard = defaultdict(list)
    for f in frames:
        by_shard[yolo[f["frame_key"]][0]].append(f)

    temporary = target.with_suffix(".sqlite.tmp")
    temporary.unlink(missing_ok=True)
    stream = folder / "mask_stream.npy"
    db = sqlite3.connect(temporary)
    try:
        db.executescript(SCHEMA)
        for shard, shard_frames in sorted(by_shard.items(), key=lambda item: str(item[0])):
            with zipfile.ZipFile(shard) as archive, archive.open("mask_bytes.npy") as source, stream.open("wb") as copy:
                shutil.copyfileobj(source, copy, 1024 ** 2)
            packed = np.load(stream, mmap_mode="r", allow_pickle=False)
            with np.load(shard, allow_pickle=False) as arrays:
                instance_offsets, mask_offsets, mask_shapes = arrays["instance_offsets"], arrays["mask_offsets"], arrays["mask_shapes"]
            for f in shard_frames:
                _, row, record = yolo[f["frame_key"]]
                mask_h, mask_w = map(int, mask_shapes[row])
                with Image.open(f["image"]) as image:
                    f["width"], f["height"] = image.size
                for o in f["observations"]:
                    j = int(o["index"])
                    o["score"] = float(record["scores"][j])
                    o["class"] = int(record["classes"][j])
                    n = int(instance_offsets[row]) + j
                    a, b = map(int, mask_offsets[n:n + 2])
                    mask = np.unpackbits(packed[a:b], bitorder="big")[: mask_h * mask_w].reshape(mask_h, mask_w)
                    if (mask_h, mask_w) != (f["height"], f["width"]):
                        mask = np.asarray(Image.fromarray(mask).resize((f["width"], f["height"]), Image.Resampling.NEAREST))
                    ys, xs = np.nonzero(mask)
                    if len(xs):
                        x, y = int(xs.min()), int(ys.min())
                        crop = mask[y:int(ys.max()) + 1, x:int(xs.max()) + 1]
                    else:
                        x = y = 0
                        crop = np.zeros((1, 1), np.uint8)
                    db.execute("insert into masks values (?, ?, ?, ?, ?, ?)",
                               (o["key"], x, y, *crop.shape, zlib.compress(np.packbits(crop, bitorder="big").tobytes(), 1)))
                db.execute("insert into frames values (?, ?, ?)", (f["seq"], f["take"], json.dumps(f, separators=(",", ":"), allow_nan=False)))
            db.commit()
            del packed
            stream.unlink(missing_ok=True)
        db.execute("insert into metadata values ('source', ?)", (str(source_database(take.plant)),))
        db.commit()
        if db.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ValueError(f"Integrity check failed for {temporary}")
    finally:
        db.close()
        stream.unlink(missing_ok=True)
    temporary.replace(target)
    return target
