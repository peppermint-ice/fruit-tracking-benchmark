"""Step 7: export fruit identities per detection for every method (input to the movement labels of part 2).

    python scripts/07_export.py
"""
import _setup  # noqa: F401
from fruit_tracking.config import methods
from fruit_tracking.production import export_identities

for method in methods():
    counts = export_identities(method)
    missing = len(counts["missing_takes"])
    print(f"{method:20s} {counts['takes']:5d} takes, {counts['detections']:7d} detections, "
          f"{counts['unassigned']:6d} without identity" + (f", {missing} takes MISSING" if missing else ""))
