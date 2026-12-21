"""Step 5: evaluation and selection (reads result files only; runs nothing).

Leave-one-plant-out (24 folds). For each held-out plant and each method:
  1. pick the configuration with the best pooled IDF1 on the reference takes of the other 23 plants;
  2. score that configuration on the held-out plant's takes.
Summing the held-out counts over the 24 plants gives the method's accuracy on plants its settings never saw.

Reported per method: author default, tuned (cross-validated), and for the six appearance methods the best
fruit-weights configuration; 95% intervals from a bootstrap over plants; sensitivity (spread over the 20
configurations); stability (how often the same configuration wins across folds); paired bootstrap of
differences between methods.

The configuration used for the full-corpus run is the best on all reference takes.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .config import default_settings, methods, work_dir
from .metrics import COUNTS, pool, score_take
from .reference import load, reviewed_takes
from .runner import result_path, settings_id
from .search import SEARCH_RUN, write_plan

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20261221


def score_all() -> dict:
    """counts[method][settings_id][take] for every finished result; missing results are listed, not guessed."""
    references = {t.name: load(t) for t in reviewed_takes()}
    plan = write_plan()
    counts, missing = defaultdict(lambda: defaultdict(dict)), []
    for method, configurations in plan.items():
        for settings in configurations:
            for take, reference in references.items():
                path = result_path(SEARCH_RUN, method, settings, take)
                if not path.exists():
                    missing.append((method, settings_id(settings), take))
                    continue
                counts[method][settings_id(settings)][take] = score_take(reference, json.loads(path.read_text())["identities"])
    return {"counts": counts, "missing": missing, "plant_of": {t: r.plant for t, r in references.items()}, "plan": plan}


def _sum(per_take: list[dict]) -> dict:
    return {k: sum(c[k] for c in per_take) for k in COUNTS}


def _idf1(c: dict) -> float:
    return 2 * c["idtp"] / max(1, c["n"] + c["n_predicted"])


def _per_plant(take_counts: dict, plant_of: dict) -> dict[int, dict]:
    grouped = defaultdict(list)
    for take, c in take_counts.items():
        grouped[plant_of[take]].append(c)
    return {plant: _sum(cs) for plant, cs in grouped.items()}


def leave_one_plant_out(per_config: dict[str, dict[int, dict]], plants: list[int]) -> tuple[dict[int, dict], list[str]]:
    """Held-out counts per plant, and the configuration chosen in each fold."""
    held_out, winners = {}, []
    for plant in plants:
        def training_idf1(sid):
            return _idf1(_sum([c for p, c in per_config[sid].items() if p != plant]))
        winner = max(sorted(per_config), key=training_idf1)
        winners.append(winner)
        held_out[plant] = per_config[winner][plant]
    return held_out, winners


def bootstrap(per_plant: dict[int, dict], statistic=_idf1) -> tuple[float, float]:
    """95% interval of a pooled statistic, resampling plants with replacement."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    plants = sorted(per_plant)
    values = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = rng.choice(plants, len(plants))
        values.append(statistic(_sum([per_plant[p] for p in sample])))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_difference(a: dict[int, dict], b: dict[int, dict]) -> dict:
    """IDF1(a) − IDF1(b) with a 95% interval; the same resampled plants are used for both methods."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    plants = sorted(set(a) & set(b))
    differences = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = rng.choice(plants, len(plants))
        differences.append(_idf1(_sum([a[p] for p in sample])) - _idf1(_sum([b[p] for p in sample])))
    low, high = np.percentile(differences, [2.5, 97.5])
    observed = _idf1(_sum([a[p] for p in plants])) - _idf1(_sum([b[p] for p in plants]))
    return {"difference": observed, "low": float(low), "high": float(high), "real": bool(low > 0 or high < 0)}


def evaluate() -> dict:
    scored = score_all()
    plant_of = scored["plant_of"]
    plants = sorted(set(plant_of.values()))
    report = {"missing_results": len(scored["missing"]), "methods": {}, "selected": {}}
    if scored["missing"]:
        print(f"WARNING: {len(scored['missing'])} search results are missing; those configurations are excluded")
    held_out_by_method = {}
    for method in methods():
        complete = {sid: _per_plant(tc, plant_of) for sid, tc in scored["counts"][method].items()
                    if len(tc) == len(plant_of)}          # only configurations with every take finished
        if not complete:
            report["methods"][method] = {"status": "no complete configuration"}
            continue
        default_id = settings_id(default_settings(method))
        held_out, winners = leave_one_plant_out(complete, plants)
        held_out_by_method[method] = held_out
        all_idf1 = {sid: _idf1(_sum(list(pp.values()))) for sid, pp in complete.items()}
        best_id = max(sorted(all_idf1), key=all_idf1.get)
        entry = {
            "configurations_complete": len(complete),
            "tuned": {**pool(list(held_out.values())), "ci95": bootstrap(held_out)},
            "fold_winners": Counter(winners).most_common(),
            "stability": Counter(winners).most_common(1)[0][1] / len(plants),
            "sensitivity": {"min": min(all_idf1.values()), "median": float(np.median(list(all_idf1.values()))), "max": max(all_idf1.values())},
        }
        if default_id in complete:
            entry["default"] = {**pool(list(complete[default_id].values())), "ci95": bootstrap(complete[default_id])}
        configs = {settings_id(s): s for s in scored["plan"][method]}
        fruit = [sid for sid in complete if configs[sid].get("weights") == "fruit"]
        if fruit:
            fruit_held_out, _ = leave_one_plant_out({sid: complete[sid] for sid in fruit}, plants)
            author = [sid for sid in complete if configs[sid].get("weights") == "author"]
            author_held_out, _ = leave_one_plant_out({sid: complete[sid] for sid in author}, plants)
            entry["fruit_weights"] = {**pool(list(fruit_held_out.values())), "ci95": bootstrap(fruit_held_out),
                                      "versus_author_weights": paired_difference(fruit_held_out, author_held_out)}
        report["methods"][method] = entry
        report["selected"][method] = configs[best_id]

    ranking = sorted(held_out_by_method, key=lambda m: -report["methods"][m]["tuned"]["IDF1"])
    report["ranking"] = ranking
    report["paired"] = {f"{a} vs {b}": paired_difference(held_out_by_method[a], held_out_by_method[b])
                        for a, b in zip(ranking, ranking[1:])}
    folder = work_dir("evaluation")
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=list))
    (folder / "selected_settings.json").write_text(json.dumps(report["selected"], indent=1))
    return report
