"""Pinned author source code and weights.

Every method runs the authors' own code, extracted from an archive whose SHA-256 is recorded in
`<author_reports>/<id>.json`. A few lines are patched so the code runs headless and offline; each patch
is listed in PATCHES below and none changes how identities are assigned.

Weights are listed per method in `<model_assets>` (JSON) and checked by SHA-256 when a run records them.
Nothing is ever downloaded at run time, and a missing file stops the run instead of falling back.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

from .config import paths, work_dir

# id -> list of (file inside the archive, text to replace, replacement, reason)
PATCHES: dict[str, list[tuple[str, str, str, str]]] = {
    "sort": [
        ("sort.py", "matplotlib.use('TkAgg')", "matplotlib.use('Agg')", "no display on servers"),
    ],
    "strongsort": [
        ("deep_sort/linear_assignment.py",
         "from sklearn.utils.linear_assignment_ import linear_assignment",
         "from scipy.optimize import linear_sum_assignment\n"
         "def linear_assignment(cost):\n    return np.asarray(linear_sum_assignment(cost)).T",
         "sklearn removed linear_assignment_; scipy gives the same optimal assignment"),
    ],
    "aflink": [
        ("deep_sort/linear_assignment.py",
         "from sklearn.utils.linear_assignment_ import linear_assignment",
         "from scipy.optimize import linear_sum_assignment\n"
         "def linear_assignment(cost):\n    return np.asarray(linear_sum_assignment(cost)).T",
         "as StrongSORT"),
        ("AFLink/AppFreeLink.py", ".cuda()", ".cpu()", "linker is tiny; runs on CPU"),
        ("AFLink/train.py", ".cuda()", ".cpu()", "linker is tiny; trains on CPU or is moved to GPU by us"),
    ],
    "cutie": [("cutie/model/big_modules.py", "pretrained=True", "pretrained=False",
               "skip ImageNet download; the full Cutie checkpoint is loaded afterwards")],
    "deva": [("deva/model/big_modules.py", "pretrained=True", "pretrained=False", "as Cutie")],
    "xmem": [("model/modules.py", "pretrained=True", "pretrained=False", "as Cutie")],
    "xmempp": [
        ("model/modules.py", "pretrained=True", "pretrained=False", "as Cutie"),
        ("model/network.py", "pretrained_key_encoder=True", "pretrained_key_encoder=False", "as Cutie"),
        ("model/network.py", "pretrained_value_encoder=True", "pretrained_value_encoder=False", "as Cutie"),
        ("inference/inference_core.py",
         "self.network.encode_key(torch.zeros((1, 3, 480, 854), device='cuda:0'))",
         "pass  # unused CUDA warm-up", "warm-up assumes a GPU named cuda:0"),
    ],
    "boosttrack": [
        ("tracker/boost_track.py", "from tracker.embedding import EmbeddingComputer",
         "EmbeddingComputer = None  # the appearance model is supplied by fruit_tracking", "re-ID model injected by us"),
        ("tracker/boost_track.py", "use_cache=True", "use_cache=False", "no ECC disk cache"),
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source(author_id: str) -> Path:
    """Extract (once) and return the pinned author source folder; also put it on sys.path."""
    report = json.loads((paths()["author_reports"] / f"{author_id}.json").read_text())
    asset = report["source_asset"]
    archive = paths()["data_root"] / asset["path"]
    target_root = work_dir("author_code")
    target = target_root / author_id
    marker = target / "extracted.json"

    with (target_root / f"{author_id}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)          # several jobs may start at once
        if not marker.exists():
            if sha256(archive) != asset["sha256"]:
                raise ValueError(f"Author archive changed: {archive}")
            if target.exists():
                shutil.rmtree(target)
            _extract(archive, target)
            applied = _patch(author_id, target)
            marker.write_text(json.dumps({"archive": str(archive), "sha256": asset["sha256"],
                                          "url": asset.get("url"), "patches": applied}, indent=1))
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    return target


def _extract(archive: Path, target: Path) -> None:
    """Extract without the archive's top folder; skip links, absolute paths and huge files."""
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts[1:]
            is_link = ((info.external_attr >> 16) & 0o170000) == 0o120000
            if not parts or ".." in parts or info.is_dir() or is_link or info.file_size > 128 * 1024 ** 2:
                continue
            destination = target.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 16)


def _patch(author_id: str, target: Path) -> list[dict]:
    applied = []
    for relative, old, new, reason in PATCHES.get(author_id, []):
        file = target / relative
        if not file.exists():
            continue
        text = file.read_text()
        if old not in text:
            continue
        file.write_text(text.replace(old, new))
        applied.append({"file": relative, "reason": reason, "sha256": sha256(file)})
    return applied


def weights(method: str) -> dict[str, Path]:
    """Weight files of a method (absolute paths). Raises if any is missing."""
    table = json.loads(paths()["model_assets"].read_text()).get(method, {})
    result = {}
    for key, value in table.items():
        if isinstance(value, str) and value:
            p = Path(value)
            p = p if p.is_absolute() else paths()["data_root"] / p
            if not p.exists():
                raise FileNotFoundError(f"{method}.{key} missing: {p}")
            result[key] = p
    return result
