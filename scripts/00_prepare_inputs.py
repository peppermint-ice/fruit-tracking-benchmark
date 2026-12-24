"""Step 0: build the frozen per-take input (frames, YOLO detections, masks) for every take.

    python scripts/00_prepare_inputs.py                       # earlier source: within-view databases (red rule)
    python scripts/00_prepare_inputs.py --source yolo --rule by_plant --output DIR [--part I --parts N] [--log FILE]

With --source yolo the detections come straight from the YOLO shards and the ripe-colour rule of
fruit_tracking/selection.py (default `by_plant`: yellow on
the yellow-fruited plants P008 and P021, red or red in shade on all others). --part/--parts split the frozen
take list (config/takes.json) for a Slurm array. --log appends one JSON line per take (counts, seconds, host) so the
throughput of a machine can be measured. Takes that already have an input are skipped.
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

import _setup  # noqa: F401
from fruit_tracking.config import paths
from fruit_tracking.data import input_database

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--plant", type=int, nargs="*", help="plants to prepare (default: all)")
parser.add_argument("--source", choices=("within_view", "yolo"), default="within_view")
parser.add_argument("--rule", default="by_plant", help="colour rule for --source yolo (red, red_shade, yellow, combined, by_plant)")
parser.add_argument("--output", type=Path, help="output folder for --source yolo (default: paths take_inputs)")
parser.add_argument("--takes", nargs="*", help="only these take names")
parser.add_argument("--part", type=int, default=0)
parser.add_argument("--parts", type=int, default=1)
parser.add_argument("--log", type=Path, help="append one JSON line per take")
args = parser.parse_args()

if args.source == "within_view":
    from fruit_tracking.inputs import prepare, takes_of_plant
    plants = args.plant or sorted(int(p.name[1:]) for p in paths()["within_view_databases"].glob("p[0-9][0-9][0-9]"))
    for plant in plants:
        for take in takes_of_plant(plant):
            try:
                input_database(take)
                continue
            except FileNotFoundError:
                pass
            print(f"{take}: {prepare(take)}", flush=True)
    raise SystemExit

from fruit_tracking.inputs import frozen_takes, prepare_from_yolo, yolo_frames_by_take
from fruit_tracking.selection import RULES

if args.rule not in RULES:
    raise SystemExit(f"unknown rule {args.rule}; choose from {RULES}")
output = args.output or paths()["take_inputs"]
takes = [t for t in frozen_takes() if (not args.plant or t.plant in args.plant) and (not args.takes or t.name in args.takes)]
takes = takes[args.part::args.parts]
t0 = time.monotonic()
index = yolo_frames_by_take()
index_seconds = time.monotonic() - t0
host, job = socket.gethostname(), os.environ.get("SLURM_JOB_ID", "")
print(f"{len(takes)} takes, YOLO index read in {index_seconds:.1f} s on {host}", flush=True)
for take in takes:
    rows = index.get((take.plant, take.view, take.take))
    if not rows:
        raise SystemExit(f"{take}: no YOLO rows")
    result = prepare_from_yolo(take, rows, args.rule, output)
    result.update(host=host, job=job, array_task=os.environ.get("SLURM_ARRAY_TASK_ID", ""), rule=args.rule,
                  finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(json.dumps(result), flush=True)
    if args.log:
        with args.log.open("a") as f:
            f.write(json.dumps(result) + "\n")
