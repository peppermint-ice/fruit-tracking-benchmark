"""Step 4: the settings search.

Every method gets the same budget: `configurations_per_method` (20) settings combinations, fixed in advance
from config/search_space.yaml (nothing adapts to results, so leave-one-plant-out selection in step 5 stays fair):

  1. the author default
  2. one-setting-at-a-time variants of the default (if there are more than fit, a seeded random subset)
  3. random combinations of all settings until the budget is full (seeded)

Each configuration runs on all reference takes. The result files are scored in step 5.
"""
from __future__ import annotations

import itertools
import json
import random

from .config import default_settings, methods, search_space, work_dir
from .reference import reviewed_takes
from .runner import settings_id

SEARCH_RUN = "search"
DEFAULTS_RUN = "defaults"


def configurations(method: str) -> list[dict]:
    space = search_space()
    budget, seed = space["configurations_per_method"], space["seed"]
    settings = space["methods"][method]
    default = default_settings(method)
    rng = random.Random(f"{seed}:{method}")

    one_at_a_time = [{**default, name: value}
                     for name, spec in settings.items() for value in spec["values"] if value != spec["default"]]
    if len(one_at_a_time) > budget - 1:
        one_at_a_time = rng.sample(one_at_a_time, budget - 1)

    chosen, seen = [], set()
    for candidate in [default, *one_at_a_time]:
        if settings_id(candidate) not in seen:
            seen.add(settings_id(candidate))
            chosen.append(candidate)

    full_grid = 1
    for spec in settings.values():
        full_grid *= len(spec["values"])
    while len(chosen) < min(budget, full_grid):
        candidate = {name: rng.choice(spec["values"]) for name, spec in settings.items()}
        if settings_id(candidate) not in seen:
            seen.add(settings_id(candidate))
            chosen.append(candidate)
    return chosen


def write_plan() -> dict:
    """Write every method's configurations to <work>/search/configurations.json (the frozen search plan)."""
    plan = {method: configurations(method) for method in methods()}
    path = work_dir("search") / "configurations.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError(f"{path} exists and differs: the search plan must not change once results exist")
    path.write_text(json.dumps(plan, indent=1))
    return plan


def jobs(device: str) -> list[dict]:
    """One job per (method, configuration) for methods on `device`; each job covers all reference takes."""
    takes = [t.name for t in reviewed_takes()]
    plan = write_plan()
    result = []
    for method, info in methods().items():
        if info["device"] != device:
            continue
        for settings in plan[method]:
            result.append({"run": SEARCH_RUN, "method": method, "settings": settings, "takes": takes,
                           "device": "cuda" if device == "gpu" else "cpu", "production": False})
    return result


def default_jobs(method: str, takes: list[str], device: str) -> dict:
    """Author-default run of one method on given takes (used for pseudo-identities in step 3)."""
    return {"run": DEFAULTS_RUN, "method": method, "settings": default_settings(method), "takes": takes,
            "device": device, "production": False}


def grid_size(method: str) -> int:
    return len(list(itertools.product(*(s["values"] for s in search_space()["methods"][method].values()))))
