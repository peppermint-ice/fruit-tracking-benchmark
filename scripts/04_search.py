"""Step 4: settings search — random start points, then local search per plant fold (see fruit_tracking/search.py).

    python scripts/04_search.py cpu [--cores 8]   # the CPU methods, here, within the limits of config/compute.yaml
    python scripts/04_search.py gpu               # the 6 GPU methods, one job at a time (run by the Colab notebook)
    python scripts/04_search.py status            # runs, rounds and stopped folds per method

Each round proposes new configurations from the scores so far, runs them on every reviewed take, and repeats
until every fold has reached a local optimum or the budget is used. Finished results are skipped, so a stopped
search continues where it ended. Run the CPU part inside a memory-capped unit, e.g.:
    systemd-run --user --unit fruit-search -p MemoryMax=10G -p CPUQuota=800% <python> scripts/04_search.py cpu
"""
import argparse
import json

import _setup  # noqa: F401
from fruit_tracking import search
from fruit_tracking.runner import run_local, run_sequential

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("action", choices=["cpu", "gpu", "status"])
parser.add_argument("--cores", type=int)
args = parser.parse_args()

if args.action == "cpu":
    search.run("cpu", lambda jobs: run_local(jobs, cores=args.cores))
elif args.action == "gpu":
    search.run("gpu", run_sequential)
else:
    print(json.dumps(search.summary(), indent=1))
