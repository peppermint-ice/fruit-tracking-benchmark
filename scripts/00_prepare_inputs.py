"""Step 0: build the frozen per-take input (frames, YOLO detections, masks) for every take.

    python scripts/00_prepare_inputs.py            # all plants
    python scripts/00_prepare_inputs.py --plant 29 41 44

Takes that already have an input are skipped. Runs one take at a time (memory stays low).
"""
import argparse

import _setup  # noqa: F401
from fruit_tracking.data import input_database
from fruit_tracking.config import paths
from fruit_tracking.inputs import prepare, takes_of_plant

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--plant", type=int, nargs="*", help="plants to prepare (default: every plant with a within-view database)")
args = parser.parse_args()

plants = args.plant or sorted(int(p.name[1:]) for p in paths()["within_view_databases"].glob("p[0-9][0-9][0-9]"))
for plant in plants:
    for take in takes_of_plant(plant):
        try:
            input_database(take)          # already prepared (new or earlier inputs)
            continue
        except FileNotFoundError:
            pass
        print(f"{take}: {prepare(take)}", flush=True)
