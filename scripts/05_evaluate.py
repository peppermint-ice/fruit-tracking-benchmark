"""Step 5: leave-one-plant-out evaluation and selection (reads results only).

    python scripts/05_evaluate.py

Writes <work>/evaluation/report.json and selected_settings.json, and prints the ranking.
"""
import _setup  # noqa: F401
from fruit_tracking.evaluation import evaluate

report = evaluate()
print(f"{'method':20s} {'default':>8s} {'tuned':>8s}  95% interval     stability")
for method in report["ranking"]:
    m = report["methods"][method]
    default = m.get("default", {}).get("IDF1", float("nan"))
    low, high = m["tuned"]["ci95"]
    print(f"{method:20s} {default:8.3f} {m['tuned']['IDF1']:8.3f}  [{low:.3f}, {high:.3f}]  {m['stability']:.2f}")
for pair, d in report["paired"].items():
    print(f"{pair}: {d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] {'real' if d['real'] else 'not separable'}")
if report["missing_results"]:
    print(f"WARNING: {report['missing_results']} results missing")
