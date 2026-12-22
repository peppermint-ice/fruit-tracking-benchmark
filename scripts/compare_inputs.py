"""Compare two input databases of the same take: frames, detection keys, features, masks.

    python scripts/compare_inputs.py NEW_DIR [take ...]      # against the earlier inputs of each take
"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import _setup  # noqa: F401
from fruit_tracking.data import TakeId, input_database

FIELDS = ("center", "bbox", "radius_px", "appearance", "contour", "points", "score", "class")


def load(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    frames = {json.loads(p)["frame_key"]: json.loads(p) for (p,) in db.execute("select payload from frames")}
    masks = {k: (x, y, h, w, b) for k, x, y, h, w, b in db.execute("select * from masks")}
    return frames, masks


def compare(new_path, old_path):
    nf, nm = load(new_path)
    of, om = load(old_path)
    out = {"frames_new": len(nf), "frames_old": len(of), "frame_keys_equal": set(nf) == set(of)}
    nobs = {o["key"]: o for f in nf.values() for o in f["observations"]}
    oobs = {o["key"]: o for f in of.values() for o in f["observations"]}
    out.update(detections_new=len(nobs), detections_old=len(oobs), only_new=len(set(nobs) - set(oobs)), only_old=len(set(oobs) - set(nobs)))
    diff = {k: 0 for k in FIELDS}
    for k in set(nobs) & set(oobs):
        for field in FIELDS:
            a, b = nobs[k].get(field), oobs[k].get(field)
            if a is None or b is None or not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-6):
                if not (a is None and b is None):
                    diff[field] += 1
    out["field_differences"] = {k: v for k, v in diff.items() if v}
    out["mask_differences"] = sum(nm[k] != om[k] for k in set(nm) & set(om))
    return out


root = Path(sys.argv[1])
names = sys.argv[2:] or sorted(p.name for p in root.glob("p*_r*_t*") if (p / "input.sqlite").is_file())
for name in names:
    print(name, json.dumps(compare(root / name / "input.sqlite", input_database(TakeId.parse(name)))), flush=True)
