"""Step 4: settings search (20 fixed configurations per method, on every reviewed reference take).

    python scripts/04_search.py plan              # write and show the frozen configurations
    python scripts/04_search.py cpu [--cores 8]   # run the 18 CPU methods here, within the limits of config/compute.yaml
    python scripts/04_search.py gpu               # queue the 6 GPU methods for the Colab notebook

Finished (method, configuration, take) results are skipped, so a stopped run continues where it ended.
Run the CPU part inside a memory-capped unit, e.g.:
    systemd-run --user --unit fruit-search -p MemoryMax=10G -p CPUQuota=800% \\
        <python> scripts/04_search.py cpu
"""
import argparse

import _setup  # noqa: F401
from fruit_tracking.config import methods
from fruit_tracking.runner import report_failures, run_local, write_queue
from fruit_tracking.search import grid_size, jobs, write_plan

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("action", choices=["plan", "cpu", "gpu"])
parser.add_argument("--cores", type=int)
args = parser.parse_args()

if args.action == "plan":
    for method, configurations in write_plan().items():
        print(f"{method:20s} {methods()[method]['device']}  {len(configurations):2d} of {grid_size(method):6d} combinations")
elif args.action == "cpu":
    report_failures(run_local(jobs("cpu"), cores=args.cores))
else:
    write_queue(jobs("gpu"), "search")
