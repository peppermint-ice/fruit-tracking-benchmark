"""Step 2: choosing the 50 reference takes and pre-filling them for review.

Selection (frozen in config/reference_takes.json; this code reproduces it):
  reviewed     the 11 takes reviewed earlier
  random       one take per plant that has no reviewed take (seeded, uniform within the plant)
  event-rich   the takes with the most detection-only jump proxies (ties: reappearance proxies),
               at most 3 reference takes per plant

The proxies use detections only, no tracker, so the selection cannot favour any tracking method:
  jump proxy          a detection with no detection within 40 px in the previous frame, paired (Hungarian) with a
                      previous-frame detection that vanished, 40–130 px away
  reappearance proxy  such a new detection that has a detection within 30 px 2–6 frames earlier
On the first 11 reviewed takes the jump proxy found 14 of 21 jumps with no false jumps.

Pre-fill: three trackers (XMem, XMem++, Cutie, author defaults) each link consecutive detections of each identity.
A link is kept where at least 2 of the 3 agree; the connected detections form the pre-filled fruits.
Flagged for the reviewer: links the three disagree on, links a tracker of another family (Ultrack, ByteTrack,
NeSTCount, CoTracker3) disagrees with, every proxy event, every track start and end.
The reviewer corrects the pre-fill; the result is saved with reference.save().
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import CONFIG, default_settings
from .data import Take, TakeId, all_takes
from .runner import result_path
from .search import DEFAULTS_RUN

PROXY_MIN_SCORE = 0.55   # the proxy ignores weak detections so that flicker is not counted as an event
JUMP_MIN_PX, JUMP_MAX_PX = 40, 130
REAPPEAR_PX, REAPPEAR_FRAMES = 30, range(2, 7)
PREFILL = ("xmem", "xmempp", "cutie")
SECOND_OPINION = ("ultrack", "bytetrack", "nestcount", "cotracker3")


def event_proxies(take: TakeId) -> dict:
    with Take(take) as data:
        centres = [np.asarray([o["center"] for o in f["observations"] if o["score"] >= PROXY_MIN_SCORE]).reshape(-1, 2)
                   for f in data.frames]
    jumps = reappearances = 0
    for t in range(1, len(centres)):
        before, now = centres[t - 1], centres[t]
        if not len(before) or not len(now):
            continue
        distance = np.linalg.norm(before[:, None] - now[None], axis=2)
        vanished, new = distance.min(1) > JUMP_MIN_PX, distance.min(0) > JUMP_MIN_PX
        if vanished.any() and new.any():
            pairs = distance[np.ix_(vanished, new)]
            rows, cols = linear_sum_assignment(pairs)
            jumps += int(((pairs[rows, cols] > JUMP_MIN_PX) & (pairs[rows, cols] <= JUMP_MAX_PX)).sum())
        for point in now[new]:
            if any(t - k >= 0 and len(centres[t - k]) and np.linalg.norm(centres[t - k] - point, axis=1).min() <= REAPPEAR_PX
                   for k in REAPPEAR_FRAMES):
                reappearances += 1
    return {"take": take.name, "frames": len(centres), "jump_proxy": jumps, "reappearance_proxy": reappearances}


def select(already_reviewed: list[str], event_count: int = 21, per_plant: int = 3, seed: int = 20261221,
           excluded_plants: tuple[int, ...] = ()) -> dict:
    takes = all_takes()
    proxies = {t.name: event_proxies(t) for t in takes}
    chosen = {name: "reviewed" for name in already_reviewed}
    per_plant_count = defaultdict(int)
    for name in already_reviewed:
        per_plant_count[TakeId.parse(name).plant] += 1

    rng = random.Random(seed)
    by_plant = defaultdict(list)
    for t in takes:
        by_plant[t.plant].append(t.name)
    for plant in sorted(by_plant):
        if per_plant_count[plant] == 0:
            name = rng.choice(sorted(by_plant[plant]))
            chosen[name] = "random"
            per_plant_count[plant] += 1

    ranked = sorted(proxies.values(), key=lambda p: (-p["jump_proxy"], -p["reappearance_proxy"], p["take"]))
    for p in ranked:
        if sum(g == "event" for g in chosen.values()) == event_count:
            break
        plant = TakeId.parse(p["take"]).plant
        if p["take"] in chosen or plant in excluded_plants or per_plant_count[plant] >= per_plant:
            continue
        chosen[p["take"]] = "event"
        per_plant_count[plant] += 1
    return {"seed": seed, "takes": [{**proxies[n], "group": g} for n, g in chosen.items()]}


def frozen_selection() -> list[dict]:
    return json.loads((CONFIG / "reference_takes.json").read_text())["takes"]


# ---------------------------------------------------------------------------------------------- pre-fill

def _links(identities: dict[str, str | None], frame_of: dict[str, int]) -> set[tuple[str, str]]:
    """Consecutive detections of the same identity, as (earlier key, later key)."""
    by_identity = defaultdict(list)
    for key, identity in identities.items():
        if identity is not None:
            by_identity[identity].append(key)
    links = set()
    for keys in by_identity.values():
        keys.sort(key=frame_of.get)
        links |= set(zip(keys, keys[1:]))
    return links


def prefill(take: TakeId) -> dict:
    """Pre-filled fruit labels and review flags for one take, from the default runs of the trackers above."""
    with Take(take) as data:
        frame_of = {o["key"]: f["frame"] for f in data.frames for o in f["observations"]}

    def links_of(method):
        path = result_path(DEFAULTS_RUN, method, default_settings(method), take.name)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run {method} at defaults on the reference takes first")
        return _links(json.loads(path.read_text())["identities"], frame_of)

    votes = defaultdict(int)
    for method in PREFILL:
        for link in links_of(method):
            votes[link] += 1
    kept = {link for link, n in votes.items() if n >= 2}
    disputed = {link for link, n in votes.items() if n < len(PREFILL)}
    other = {m: links_of(m) for m in SECOND_OPINION}
    disputed_by_other = {link for link in kept if any(link not in links for links in other.values())}

    # Connected components of kept links = pre-filled fruits (union–find).
    parent = {k: k for k in frame_of}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in kept:
        parent[root(a)] = root(b)
    components = defaultdict(list)
    for k in frame_of:
        components[root(k)].append(k)
    labels, conflicts = {}, []
    for number, keys in enumerate(sorted(components.values(), key=lambda ks: min(frame_of[k] for k in ks))):
        frames = [frame_of[k] for k in keys]
        if len(frames) != len(set(frames)):
            conflicts.append(sorted(keys))     # two detections of one "fruit" in the same frame: reviewer decides
        for k in keys:
            labels[k] = f"F{number + 1}"

    starts_ends = set()
    for keys in components.values():
        keys.sort(key=frame_of.get)
        starts_ends |= {keys[0], keys[-1]}
    return {"take": take.name, "labels": labels,
            "flags": {"three_disagree": sorted(map(list, disputed)), "other_family_disagrees": sorted(map(list, disputed_by_other)),
                      "same_frame_conflicts": conflicts, "track_starts_and_ends": sorted(starts_ends)}}
