"""Step 4: the settings search — random start, then local search, without peeking at held-out plants.

Budget: at most `budget_per_method` runs per method (each run = one configuration on every reviewed take):
60 for CPU methods (free) and 20 for GPU methods (each run costs compute units).

  1. Start: the author default plus `start_points − 1` random configurations (seeded). Shared by all folds.
  2. Local search, in rounds. The 24 plants are split into the same 4 groups as in training (fold k holds
     out group k). Each fold looks only at its training plants:
       - its current best = the best configuration it may use (the shared start + what it proposed itself);
       - it proposes the first untried neighbour of its best (one setting moved one step; categorical
         settings: any other value).
     If another fold already ran that neighbour, the fold adopts it for free (it was run on every take).
     Proposals of all folds are run together, so folds that agree share the cost.
  3. A fold stops when its best has no untried neighbour (a local optimum). The search stops when all
     folds have stopped or the budget is used.

Why folds: a configuration that fold k uses was chosen and proposed with data from its training plants
only, so its score on group k is an honest estimate (step 5). Running every configuration on every take
keeps runs reusable across folds.

Methods with appearance weights (`weights`: author / fruit; all CPU methods) are searched twice, once per
weight set with the weights fixed, so the gain from fruit training is measured on tuned settings.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

from .config import default_settings, methods, search_space, work_dir
from .metrics import COUNTS, score_take
from .reference import load, reviewed_takes
from .runner import result_path, settings_id
from .training.folds import groups

SEARCH_RUN = "search"
DEFAULTS_RUN = "defaults"


# ----------------------------------------------------------------------------------------- the space

def search_lines(method: str) -> list[dict]:
    """Independent searches of a method: [{}], or one per fixed weight set."""
    space = search_space()["methods"][method]
    if "weights" in space:
        return [{"weights": w} for w in space["weights"]["values"]]
    return [{}]


def line_name(fixed: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(fixed.items())) or "all"


def free_settings(method: str, fixed: dict) -> dict:
    return {k: v for k, v in search_space()["methods"][method].items() if k not in fixed}


def neighbours(method: str, settings: dict, fixed: dict) -> list[dict]:
    """Configurations that differ from `settings` in one setting by one step (deterministic order)."""
    result = []
    for name, spec in free_settings(method, fixed).items():
        values = list(dict.fromkeys([spec["default"], *spec["values"]]))
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        if numeric:
            ordered = sorted(values)
            i = ordered.index(settings[name])
            steps = [ordered[j] for j in (i - 1, i + 1) if 0 <= j < len(ordered)]
        else:
            steps = [v for v in values if v != settings[name]]
        result += [{**settings, name: v} for v in steps]
    return result


def start_points(method: str, fixed: dict) -> list[dict]:
    space = search_space()
    rng = random.Random(f"{space['seed']}:{method}:{line_name(fixed)}")
    free = free_settings(method, fixed)
    chosen = [{**default_settings(method), **fixed}]
    grid = 1
    for spec in free.values():
        grid *= len(set(map(json.dumps, [spec["default"], *spec["values"]])))
    while len(chosen) < min(space["start_points"], grid):
        candidate = {**{k: rng.choice(s["values"]) for k, s in free.items()}, **fixed}
        if settings_id(candidate) not in {settings_id(c) for c in chosen}:
            chosen.append(candidate)
    return chosen


# ----------------------------------------------------------------------------------------- state and scores

class SearchLine:
    """One search (a method, or a method with fixed weights). State: <work>/search/<method>/<line>.json"""

    def __init__(self, method: str, fixed: dict):
        self.method, self.fixed = method, fixed
        self.path = work_dir("search", method) / f"{line_name(fixed)}.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            "configurations": [],        # [{"settings", "id", "used_by": ["shared"] or ["fold0", ...], "round"}]
            "stopped_folds": [], "round": 0, "finished": False}

    def save(self):
        self.path.write_text(json.dumps(self.state, indent=1))

    @property
    def configurations(self) -> list[dict]:
        return self.state["configurations"]

    def usable_by(self, fold: int) -> list[dict]:
        return [c for c in self.configurations if "shared" in c["used_by"] or f"fold{fold}" in c["used_by"]]

    def add(self, settings: dict, user: str) -> bool:
        """Register a configuration for a user; True if it is new (needs a run)."""
        sid = settings_id(settings)
        for c in self.configurations:
            if c["id"] == sid:
                if user not in c["used_by"]:
                    c["used_by"].append(user)
                return False
        self.configurations.append({"settings": settings, "id": sid, "used_by": [user], "round": self.state["round"]})
        return True


class Scores:
    """Counts of every finished (configuration, reviewed take), read from result files."""

    def __init__(self):
        self.references = {t.name: load(t) for t in reviewed_takes()}
        self.plant_of = {name: r.plant for name, r in self.references.items()}
        self.cache: dict[tuple[str, str, str], dict] = {}

    def take_counts(self, method: str, settings: dict) -> dict[str, dict] | None:
        """{take: counts}, or None if any reviewed take has no result yet."""
        result = {}
        for take, reference in self.references.items():
            key = (method, settings_id(settings), take)
            if key not in self.cache:
                path = result_path(SEARCH_RUN, method, settings, take)
                if not path.exists():
                    return None
                self.cache[key] = score_take(reference, json.loads(path.read_text())["identities"])
            result[take] = self.cache[key]
        return result

    def idf1(self, method: str, settings: dict, plants: set[int]) -> float:
        counts = self.take_counts(method, settings)
        total = {k: sum(c[k] for t, c in counts.items() if self.plant_of[t] in plants) for k in COUNTS}
        return 2 * total["idtp"] / max(1, total["n"] + total["n_predicted"])


def fold_plants() -> list[tuple[set[int], set[int]]]:
    """(training plants, held-out plants) for each of the 4 folds."""
    all_plants = {p for g in groups() for p in g}
    return [(all_plants - set(g), set(g)) for g in groups()]


def fold_best(line: SearchLine, fold: int, scores: Scores) -> dict:
    training, _ = fold_plants()[fold]
    usable = line.usable_by(fold)
    return max(usable, key=lambda c: (scores.idf1(line.method, c["settings"], training), -line.configurations.index(c)))


# ----------------------------------------------------------------------------------------- one round

def propose(line: SearchLine, scores: Scores) -> list[dict]:
    """Add the next configurations to run (empty if waiting for results or finished)."""
    budget = search_space()["budget_per_method"][methods()[line.method]["device"]]
    if not line.configurations:
        for settings in start_points(line.method, line.fixed):
            line.add(settings, "shared")
        line.save()
        return [c["settings"] for c in line.configurations]
    if line.state["finished"] or any(scores.take_counts(line.method, c["settings"]) is None for c in line.configurations):
        return []

    line.state["round"] += 1
    new = []
    for fold in range(len(groups())):
        user = f"fold{fold}"
        if user in line.state["stopped_folds"]:
            continue
        while True:
            best = fold_best(line, fold, scores)
            usable_ids = {c["id"] for c in line.usable_by(fold)}
            candidates = [n for n in neighbours(line.method, best["settings"], line.fixed) if settings_id(n) not in usable_ids]
            if not candidates:
                line.state["stopped_folds"].append(user)        # local optimum for this fold
                break
            settings = candidates[0]
            already_run = scores.take_counts(line.method, settings) is not None or any(
                c["id"] == settings_id(settings) for c in line.configurations)
            if already_run:
                line.add(settings, user)                          # adopt for free, then look again
                if scores.take_counts(line.method, settings) is None:
                    break                                         # proposed by another fold this round: wait for it
                continue
            if len(line.configurations) >= budget:
                line.state["stopped_folds"].append(user)        # budget used
                break
            line.add(settings, user)
            new.append(settings)
            break
    line.state["finished"] = len(line.state["stopped_folds"]) == len(groups())
    line.save()
    return new


def pending_jobs(device: str, scores: Scores) -> list[dict]:
    """Run one proposal round for every method on `device`; return jobs for configurations without results."""
    takes = list(scores.references)
    jobs = []
    for method, info in methods().items():
        if info["device"] != device:
            continue
        for fixed in search_lines(method):
            line = SearchLine(method, fixed)
            propose(line, scores)
            for c in line.configurations:
                if scores.take_counts(method, c["settings"]) is None:
                    jobs.append({"run": SEARCH_RUN, "method": method, "settings": c["settings"], "takes": takes,
                                 "device": "cuda" if device == "gpu" else "cpu", "production": False})
    return jobs


def run(device: str, run_jobs) -> None:
    """Alternate proposal rounds and runs until every search on `device` has finished.

    `run_jobs(jobs) -> failed jobs` runs a batch (locally in parallel, or one at a time on Colab).
    A failed job stops the search: its configuration would otherwise be silently missing.
    """
    while True:
        scores = Scores()
        jobs = pending_jobs(device, scores)
        if not jobs:
            unfinished = [(m, line_name(f)) for m, i in methods().items() if i["device"] == device
                          for f in search_lines(m) if not SearchLine(m, f).state["finished"]]
            if unfinished:
                raise RuntimeError(f"Nothing to run but searches not finished: {unfinished}")
            print("All searches finished.")
            return
        print(f"Round: {len(jobs)} configurations to run", flush=True)
        failed = run_jobs(jobs)
        if failed:
            raise RuntimeError(f"{len(failed)} jobs failed (see the job log); fix them and run the search again")


def default_jobs(method: str, takes: list[str], device: str) -> dict:
    """Author-default run of one method on given takes (pre-fill in step 2, pseudo-identities in step 3)."""
    return {"run": DEFAULTS_RUN, "method": method, "settings": default_settings(method), "takes": takes,
            "device": device, "production": False}


def summary() -> dict:
    """Per search line: configurations run, rounds, folds stopped."""
    result = {}
    for method in methods():
        for fixed in search_lines(method):
            s = SearchLine(method, fixed).state
            result[f"{method}[{line_name(fixed)}]"] = {"configurations": len(s["configurations"]), "rounds": s["round"],
                                                     "finished": s["finished"], "stopped_folds": s["stopped_folds"]}
    return result
