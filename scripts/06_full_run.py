"""Step 6: full-corpus runs with each method's selected configuration (all takes, per take).

    python scripts/06_full_run.py cpu [--cores 8]   # 18 CPU methods here (inside a memory-capped unit)
    python scripts/06_full_run.py gpu               # queue the 6 GPU methods for Colab
    python scripts/06_full_run.py check             # full run must equal the search run on the reference takes
"""
import argparse
import json

import _setup  # noqa: F401
from fruit_tracking.production import check_against_search, jobs
from fruit_tracking.runner import report_failures, run_local, write_queue

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("action", choices=["cpu", "gpu", "check"])
parser.add_argument("--cores", type=int)
args = parser.parse_args()

if args.action == "cpu":
    report_failures(run_local(jobs("cpu"), cores=args.cores))
elif args.action == "gpu":
    write_queue(jobs("gpu"), "full")
else:
    differences = check_against_search()
    print(json.dumps(differences, indent=1))
    if any(differences.values()):
        raise SystemExit("Full-run results differ from the search results: investigate before using them")
