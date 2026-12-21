"""Steps 6 and 7: full-corpus runs and the exported identities.

Step 6. Every method runs with its selected configuration (step 5) on all 1,107 takes, each take separately.
Fruit weights, where selected, are the final model trained on all plants (production=True).
Check: on the reference takes, the full-corpus result must be identical to the search result of the same
configuration, except for the six fruit-weight methods, whose production weights differ by design.

Step 7. For each method, one table per take: observation key -> fruit identity. These are the identities the
movement labels of part 2 are computed from (in the paper repository). Identities are prefixed with the take
name so they are unique across the corpus.
"""
from __future__ import annotations

import csv
import json

from .config import methods, work_dir
from .data import all_takes
from .reference import reviewed_takes
from .runner import result_path
from .search import SEARCH_RUN

FULL_RUN = "full"


def selected_settings() -> dict[str, dict]:
    path = work_dir("evaluation") / "selected_settings.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run step 5 (scripts/05_evaluate.py) first")
    return json.loads(path.read_text())


def jobs(device: str, takes_per_job: int = 40) -> list[dict]:
    """Full-corpus jobs for methods on `device`, in chunks of takes so a job never runs for many hours."""
    takes = [t.name for t in all_takes()]
    result = []
    for method, settings in selected_settings().items():
        if methods()[method]["device"] != device:
            continue
        for start in range(0, len(takes), takes_per_job):
            result.append({"run": FULL_RUN, "method": method, "settings": settings, "takes": takes[start:start + takes_per_job],
                           "device": "cuda" if device == "gpu" else "cpu", "production": True})
    return result


def check_against_search() -> dict[str, list[str]]:
    """Reference takes where the full run differs from the search run of the same configuration."""
    differences = {}
    for method, settings in selected_settings().items():
        if settings.get("weights") == "fruit":
            continue
        changed = []
        for take in reviewed_takes():
            full, search = result_path(FULL_RUN, method, settings, take.name), result_path(SEARCH_RUN, method, settings, take.name)
            if full.exists() and search.exists():
                if json.loads(full.read_text())["identities"] != json.loads(search.read_text())["identities"]:
                    changed.append(take.name)
        differences[method] = changed
    return differences


def export_identities(method: str) -> dict:
    """<work>/identities/<method>.csv: take, observation key, identity (empty = none). Returns counts."""
    settings = selected_settings()[method]
    path = work_dir("identities") / f"{method}.csv"
    counts = {"takes": 0, "missing_takes": [], "detections": 0, "unassigned": 0}
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["take", "observation", "identity"])
        for take in all_takes():
            file = result_path(FULL_RUN, method, settings, take.name)
            if not file.exists():
                counts["missing_takes"].append(take.name)
                continue
            counts["takes"] += 1
            for key, identity in json.loads(file.read_text())["identities"].items():
                counts["detections"] += 1
                counts["unassigned"] += identity is None
                writer.writerow([take.name, key, f"{take.name}:{identity}" if identity is not None else ""])
    return counts
