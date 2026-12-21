"""Step 2: reference takes.

    python scripts/02_reference_takes.py select     # recompute the selection and compare with config/reference_takes.json
    python scripts/02_reference_takes.py defaults   # author-default runs needed for the pre-fill (CPU here; GPU jobs queued)
    python scripts/02_reference_takes.py prefill    # write pre-filled labels + review flags per take
    python scripts/02_reference_takes.py status     # which reference takes are reviewed

The pre-fill trackers XMem, XMem++, Cutie and CoTracker3 need a GPU: their jobs are written to the Colab queue
`reference_defaults` (notebooks/colab_gpu_worker.ipynb runs them). Ultrack, ByteTrack and NeSTCount run here.
"""
import argparse
import json

import _setup  # noqa: F401
from fruit_tracking.config import methods, work_dir
from fruit_tracking.data import TakeId
from fruit_tracking.reference import reviewed_takes
from fruit_tracking.reference_takes import PREFILL, SECOND_OPINION, frozen_selection, prefill, select
from fruit_tracking.runner import report_failures, run_local, write_queue
from fruit_tracking.search import default_jobs

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("action", choices=["select", "defaults", "prefill", "status"])
args = parser.parse_args()
frozen = frozen_selection()
names = [t["take"] for t in frozen]

if args.action == "select":
    reviewed = [t["take"] for t in frozen if t["group"] == "reviewed"]
    fresh = select(reviewed)
    old, new = set(names), {t["take"] for t in fresh["takes"]}
    print(f"Recomputed {len(new)} takes; {len(old & new)} as frozen, added {sorted(new - old)}, removed {sorted(old - new)}")
    (work_dir("reference_takes") / "selection_recomputed.json").write_text(json.dumps(fresh, indent=1))

elif args.action == "defaults":
    cpu, gpu = [], []
    for method in PREFILL + SECOND_OPINION:
        device = methods()[method]["device"]
        job = default_jobs(method, names, "cuda" if device == "gpu" else "cpu")
        (gpu if device == "gpu" else cpu).append(job)
    write_queue(gpu, "reference_defaults")
    report_failures(run_local(cpu))

elif args.action == "prefill":
    folder = work_dir("reference_takes", "prefill")
    for name in names:
        (folder / f"{name}.json").write_text(json.dumps(prefill(TakeId.parse(name)), indent=1))
        print(name, flush=True)

else:
    done = {t.name for t in reviewed_takes()}
    for t in frozen:
        print(f"{t['take']}  {t['group']:8s}  {'reviewed' if t['take'] in done else 'not yet reviewed'}")
    print(f"{len(done & set(names))} of {len(names)} reviewed")
