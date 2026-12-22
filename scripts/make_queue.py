"""Write author-default jobs of given methods as one file per job (for a Slurm array).

    python scripts/make_queue.py NAME --methods bytetrack nestcount --takes-per-job 5            # the 50 reference takes
    python scripts/make_queue.py NAME --methods cutie --takes training --takes-per-job 20       # the fruit-training takes
"""
import argparse
import json

import _setup  # noqa: F401
from fruit_tracking.config import methods, work_dir
from fruit_tracking.reference_takes import frozen_selection
from fruit_tracking.runner import settings_id
from fruit_tracking.search import default_jobs

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--methods", nargs="+", required=True)
parser.add_argument("--takes-per-job", type=int, default=50)
parser.add_argument("--takes", choices=["reference", "training"], default="reference")
args = parser.parse_args()
if args.takes == "training":
    from fruit_tracking.training.dataset import training_takes
    names = [t.name for t in training_takes()]
else:
    names = [t["take"] for t in frozen_selection()]
folder = work_dir("queue", args.name)
number = 0
for method in args.methods:
    device = "cuda" if methods()[method]["device"] == "gpu" else "cpu"
    for i in range(0, len(names), args.takes_per_job):
        job = default_jobs(method, names[i:i + args.takes_per_job], device)
        (folder / f"{number:05d}_{method}_{settings_id(job['settings'])}.json").write_text(json.dumps(job))
        number += 1
print(f"{number} jobs in {folder}")
