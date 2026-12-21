"""Step 5: evaluation and selection (reads result files only; runs nothing).

Cross-validation over the 4 plant folds of the search (6 plants each). For each method and fold k:
  1. the fold's choice = its best configuration on its training plants, among the configurations it was allowed to
     use (the shared start points and what it proposed itself; see search.py); for methods searched once per weight
     set, the choice is made across both sets;
  2. that configuration is scored on the held-out plants of fold k.
Summing the held-out counts of the 4 folds gives each method's accuracy on plants its settings never saw.

Reported per method: the author default, tuned (cross-validated), and for the appearance methods tuned with author
weights vs tuned with fruit weights; 95% intervals from a bootstrap over plants; sensitivity (spread over all
configurations run); stability (how many folds chose the same configuration); paired bootstrap of differences
between methods.

The configuration for the full-corpus run is the best on all reference takes among all configurations run.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .config import default_settings, methods, work_dir
from .metrics import COUNTS, pool
from .runner import settings_id
from .search import Scores, SearchLine, fold_plants, line_name, search_lines

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20261221


def _sum(per_take: list[dict]) -> dict:
    return {k: sum(c[k] for c in per_take) for k in COUNTS}


def _idf1(c: dict) -> float:
    return 2 * c["idtp"] / max(1, c["n"] + c["n_predicted"])


def per_plant(take_counts: dict, plant_of: dict) -> dict[int, dict]:
    grouped = defaultdict(list)
    for take, c in take_counts.items():
        grouped[plant_of[take]].append(c)
    return {plant: _sum(cs) for plant, cs in grouped.items()}


def cross_validate(candidates: list[list[dict]], plants_of_config, folds) -> tuple[dict[int, dict], list[str]]:
    """candidates[k] = configurations fold k may choose from; plants_of_config(c) = {plant: counts}.

    Returns held-out counts per plant and the configuration id each fold chose.
    """
    held_out, choices = {}, []
    for k, (training, test) in enumerate(folds):
        def training_idf1(c):
            return _idf1(_sum([v for p, v in plants_of_config(c).items() if p in training]))
        best = max(candidates[k], key=lambda c: (training_idf1(c), c["id"]))
        choices.append(best["id"])
        held_out.update({p: v for p, v in plants_of_config(best).items() if p in test})
    return held_out, choices


def bootstrap(per_plant_counts: dict[int, dict], statistic=_idf1) -> tuple[float, float]:
    """95% interval of a pooled statistic, resampling plants with replacement."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    plants = sorted(per_plant_counts)
    values = [statistic(_sum([per_plant_counts[p] for p in rng.choice(plants, len(plants))])) for _ in range(BOOTSTRAP_SAMPLES)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_difference(a: dict[int, dict], b: dict[int, dict]) -> dict:
    """IDF1(a) − IDF1(b) with a 95% interval; the same resampled plants are used for both."""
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
    scores = Scores()
    folds = fold_plants()
    report = {"folds": [sorted(test) for _, test in folds], "methods": {}, "selected": {}}
    held_out_by_method = {}

    for method in methods():
        lines = [SearchLine(method, fixed) for fixed in search_lines(method)]
        if not all(line.state["finished"] for line in lines):
            report["methods"][method] = {"status": "search not finished: " + ", ".join(
                line_name(l.fixed) for l in lines if not l.state["finished"])}
            continue
        counts = {}
        for line in lines:
            for c in line.configurations:
                counts[c["id"]] = per_plant(scores.take_counts(method, c["settings"]), scores.plant_of)

        def plants_of(c):
            return counts[c["id"]]

        def tuned(selected_lines):
            candidates = [[c for line in selected_lines for c in line.usable_by(k)] for k in range(len(folds))]
            return cross_validate(candidates, plants_of, folds)

        held_out, choices = tuned(lines)
        held_out_by_method[method] = held_out
        everything = {c["id"]: c for line in lines for c in line.configurations}
        all_idf1 = {sid: _idf1(_sum(list(counts[sid].values()))) for sid in everything}
        entry = {
            "runs": len(everything),
            "rounds": {line_name(l.fixed): l.state["round"] for l in lines},
            "tuned": {**pool(list(held_out.values())), "ci95": bootstrap(held_out)},
            "fold_choices": [everything[sid]["settings"] for sid in choices],
            "stability": Counter(choices).most_common(1)[0][1] / len(folds),
            "sensitivity": {"min": min(all_idf1.values()), "median": float(np.median(list(all_idf1.values()))),
                            "max": max(all_idf1.values())},
        }
        default_id = settings_id({**default_settings(method)})
        if default_id in counts:
            entry["default"] = {**pool(list(counts[default_id].values())), "ci95": bootstrap(counts[default_id])}
        if len(lines) > 1:     # appearance methods: tuned with each weight set separately
            per_weights = {line_name(l.fixed): tuned([l])[0] for l in lines}
            entry["by_weights"] = {name: {**pool(list(h.values())), "ci95": bootstrap(h)} for name, h in per_weights.items()}
            if {"weights=author", "weights=fruit"} <= set(per_weights):
                entry["fruit_minus_author"] = paired_difference(per_weights["weights=fruit"], per_weights["weights=author"])
        report["methods"][method] = entry
        report["selected"][method] = everything[max(sorted(all_idf1), key=all_idf1.get)]["settings"]

    ranking = sorted(held_out_by_method, key=lambda m: -report["methods"][m]["tuned"]["IDF1"])
    report["ranking"] = ranking
    report["paired"] = {f"{a} vs {b}": paired_difference(held_out_by_method[a], held_out_by_method[b])
                        for a, b in zip(ranking, ranking[1:])}
    folder = work_dir("evaluation")
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    (folder / "selected_settings.json").write_text(json.dumps(report["selected"], indent=1))
    return report
