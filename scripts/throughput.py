"""Throughput of a machine from the logs and result files: step 0 per take, tracker runs per take and per job.

    python scripts/throughput.py LOG_DIR [RUNS_DIR]
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

log = Path(sys.argv[1])
rows = [json.loads(l) for p in sorted(log.glob("step0_takes_*.jsonl")) for l in p.open()]
rows = [r for r in rows if not r.get("skipped")]
if rows:
    secs = [r["seconds"] for r in rows]
    frames = sum(r["frames"] for r in rows)
    tasks = [json.loads(l) for l in (log / "step0_tasks.jsonl").open()] if (log / "step0_tasks.jsonl").exists() else []
    print(f"step 0: {len(rows)} takes, {frames} frames, {sum(r['detections'] for r in rows)} detections, "
          f"{sum(r['kept'] for r in rows)} kept")
    print(f"  per take: median {st.median(secs):.2f} s, max {max(secs):.1f} s; {frames / sum(secs):.1f} frames/s per core; "
          f"image reading {sum(r['image_read_seconds'] for r in rows) / sum(secs):.0%} of the time")
    print(f"  hosts: {sorted({r['host'] for r in rows})}; CPU: {sorted({t['cpu'] for t in tasks if 'cpu' in t})}")
for p in sorted(log.glob("runs_*.jsonl")):
    jobs = [json.loads(l) for l in p.open()]
    by = defaultdict(list)
    for j in jobs:
        by[j["method"]].append(j)
    print(f"{p.stem}:")
    for m, js in sorted(by.items()):
        print(f"  {m:12s} {len(js)} jobs, {sum(j['seconds'] for j in js) / 3600:.2f} h total, longest job {max(j['seconds'] for j in js) / 60:.1f} min, "
              f"failed {sum(j['exit'] != 0 for j in js)}, hosts {sorted({j['host'] for j in js})}, gpu {sorted({j['gpu'] for j in js if j['gpu']})}")
if len(sys.argv) > 2:
    per = defaultdict(lambda: [0, 0.])
    for f in Path(sys.argv[2]).glob("*/*/*.json"):
        r = json.loads(f.read_text())
        per[r["method"]][0] += r["frames"]
        per[r["method"]][1] += r["seconds"]
    for m, (frames, secs) in sorted(per.items()):
        print(f"  {m:12s} {frames} frames in {secs / 60:.1f} min of tracking = {frames / secs:.2f} frames/s")
