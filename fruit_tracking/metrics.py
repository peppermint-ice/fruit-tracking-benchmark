"""Tracking accuracy against reference tracks.

Only detections with a reviewed fruit label are scored. Detections are identical for every method,
so these numbers measure identity assignment only.

Per take, counts are computed; over many takes, counts are summed and the ratios recomputed
("pooled"), so a take with many fruits weighs more than a take with few.

  IDF1          2·IDTP / (N_reference + N_predicted). IDTP = detections whose predicted identity is the one
                matched to their fruit by an optimal one-to-one fruit ↔ identity matching (Hungarian).
                N_predicted counts scored detections that received any identity.
  switches      consecutive detections of one fruit (in frame order) with different identities
  merges        for every predicted identity: number of different fruits it covers − 1
  unassigned    scored detections that received no identity
  reappearances_kept   reappearance events where the identity before and after the gap is the same
  jumps_kept           jump events (> 40 px between consecutive frames) where the identity is the same
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .reference import Reference

COUNTS = ("n", "n_predicted", "idtp", "switches", "merges", "unassigned",
          "reappearances", "reappearances_kept", "jumps", "jumps_kept")


def score_take(reference: Reference, predicted: dict[str, str]) -> dict[str, int]:
    """Counts for one take. `predicted` maps observation key -> identity (missing = no identity)."""
    keys = reference.keys
    labelled = [k for k in keys if predicted.get(k) is not None]

    # IDF1: optimal one-to-one matching of fruits to predicted identities.
    fruits = sorted(set(reference.fruit.values()))
    identities = sorted({predicted[k] for k in labelled})
    idtp = 0
    if fruits and identities:
        overlap = np.zeros((len(fruits), len(identities)))
        fruit_index = {f: i for i, f in enumerate(fruits)}
        identity_index = {p: j for j, p in enumerate(identities)}
        for k in labelled:
            overlap[fruit_index[reference.fruit[k]], identity_index[predicted[k]]] += 1
        rows, cols = linear_sum_assignment(-overlap)
        idtp = int(overlap[rows, cols].sum())

    # Switches: walk each fruit in frame order; unassigned detections are skipped.
    switches = 0
    by_fruit = defaultdict(list)
    for k in keys:
        by_fruit[reference.fruit[k]].append(k)
    for fruit_keys in by_fruit.values():
        fruit_keys.sort(key=reference.frame.get)
        previous = None
        for k in fruit_keys:
            if predicted.get(k) is None:
                continue
            if previous is not None and predicted[previous] != predicted[k]:
                switches += 1
            previous = k

    # Merges: one identity covering several fruits.
    fruits_per_identity = defaultdict(set)
    for k in labelled:
        fruits_per_identity[predicted[k]].add(reference.fruit[k])
    merges = sum(len(f) - 1 for f in fruits_per_identity.values())

    def kept(events) -> int:
        return sum(predicted.get(a) is not None and predicted.get(a) == predicted.get(b) for _, a, b, _ in events)

    return {
        "n": len(keys),
        "n_predicted": len(labelled),
        "idtp": idtp,
        "switches": switches,
        "merges": merges,
        "unassigned": len(keys) - len(labelled),
        "reappearances": len(reference.reappearances),
        "reappearances_kept": kept(reference.reappearances),
        "jumps": len(reference.jumps),
        "jumps_kept": kept(reference.jumps),
    }


def pool(per_take: list[dict[str, int]]) -> dict[str, float]:
    """Sum counts over takes and compute the ratios."""
    total = Counter()
    for counts in per_take:
        total.update({k: counts[k] for k in COUNTS})
    result = dict(total)
    denominator = total["n"] + total["n_predicted"]
    result["IDF1"] = 2 * total["idtp"] / denominator if denominator else float("nan")
    result["reappearances_kept_share"] = total["reappearances_kept"] / total["reappearances"] if total["reappearances"] else float("nan")
    result["jumps_kept_share"] = total["jumps_kept"] / total["jumps"] if total["jumps"] else float("nan")
    return result
