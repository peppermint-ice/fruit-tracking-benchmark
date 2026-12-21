"""Family F4: association that looks at the whole take, not only the previous frame.

AFLink   runs SORT online, then links the resulting tracklets with a small learned network that only sees
         positions and times (Du et al. 2023). The linker was trained on pedestrians; `weights` switches to ours.
Ultrack  chooses, in one integer linear program over the whole take, which detections (or unions of two
         touching detections) to keep and how to link them across up to `max_gap` frames
         (Bragantini et al. 2025). The link score is our explicit fruit heuristic (geometry + colour).
"""
from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import author_code
from .base import TakeInfo, Tracker
from .box_motion import Sort


class AFLink(Tracker):

    def __init__(self, settings, take: TakeInfo):
        super().__init__(settings, take)
        # The SORT underneath keeps SORT's author defaults, so the gain from linking is measured on a fixed base.
        self.base = Sort({"max_age": 1, "min_hits": 3, "iou_threshold": 0.3}, take)
        author_code.source("aflink")
        import torch
        from AFLink.AppFreeLink import AFLink as AuthorLinker
        from AFLink.dataset import LinkData
        from AFLink.model import PostLinker
        self.model = PostLinker().cpu().eval()
        self.model.load_state_dict(torch.load(self._checkpoint(), map_location="cpu", weights_only=True))
        self.Linker, self.dataset = AuthorLinker, LinkData("", "")
        self.rows: list[list[float]] = []     # MOT format: frame, id, x, y, w, h, score, -1, -1, -1
        self.record = {"linker": str(self._checkpoint())}

    def _checkpoint(self) -> Path:
        if self.settings["weights"] == "author":
            return author_code.weights("aflink")["checkpoint"]
        from ..training.folds import fruit_checkpoint
        return fruit_checkpoint("aflink", self.take.plant, self.take.production)

    def update(self, frame, image, masks):
        result = self.base.update(frame, image, masks)
        for j, identity in result.items():
            x1, y1, x2, y2 = frame["observations"][j]["bbox"]
            self.rows.append([frame["seq"] + 1, int(identity), x1, y1, x2 - x1, y2 - y1,
                              frame["observations"][j]["score"], -1, -1, -1])
        return result

    def finish(self) -> dict[str, str]:
        """Run the author's linker on the take's tracklets; return {old identity: linked identity}."""
        if not self.rows:
            return {}
        import torch
        s = self.settings
        renamed: dict[str, str] = {}
        with tempfile.TemporaryDirectory(prefix="aflink-") as folder:
            folder = Path(folder)
            np.savetxt(folder / "input.txt", self.rows, delimiter=",")
            linker = self.Linker(str(folder / "input.txt"), str(folder / "linked.txt"), self.model, self.dataset,
                                 thrT=(0, s["time_window"]), thrS=s["distance_gate_px"], thrP=s["min_probability"])
            linker.track = np.asarray(linker.track).reshape(-1, 10)   # a single row would otherwise lose its shape
            deduplicate = linker.deduplicate

            def capture(result):          # record the renaming the author code applies
                for before, after in zip(linker.track, result):
                    renamed[str(int(before[1]))] = str(int(after[1]))
                return deduplicate(result)

            linker.deduplicate = capture
            with torch.inference_mode():
                linker.link()
        return renamed


@dataclass
class Proposal:
    """One way to explain detections in a frame: a single detection, or the union of two touching ones."""
    id: int
    time: int
    keys: tuple
    center: tuple
    radius: float
    appearance: tuple
    kind: str = "original"


class Ultrack(Tracker):
    offline = True

    def track_all(self, frames: list[dict]) -> dict[str, str]:
        """{observation key: identity} for every detection of the take."""
        s = self.settings
        nodes = self.proposals(frames, s["unions"])
        links = self.links(nodes, s["max_gap"], s["gate_scale"])
        identities, self.record = self.solve(nodes, links, s["appear_disappear_cost"])
        result = {}
        for p in nodes:
            if p.id in identities:
                for key in p.keys:
                    result[key] = str(identities[p.id])
        return result

    @staticmethod
    def proposals(frames, unions: bool) -> list[Proposal]:
        nodes = []
        for t, frame in enumerate(frames):
            single = []
            for o in frame["observations"]:
                p = Proposal(len(nodes), t, (o["key"],), tuple(o["center"]), o["radius_px"], tuple(o.get("appearance") or []))
                nodes.append(p)
                single.append(p)
            if not unions:
                continue
            for i, a in enumerate(single):
                for b in single[i + 1:]:
                    if math.dist(a.center, b.center) > 1.35 * (a.radius + b.radius):
                        continue
                    wa, wb = a.radius ** 2, b.radius ** 2
                    center = tuple((wa * x + wb * y) / (wa + wb) for x, y in zip(a.center, b.center))
                    appearance = tuple((wa * x + wb * y) / (wa + wb) for x, y in zip(a.appearance, b.appearance))
                    nodes.append(Proposal(len(nodes), t, a.keys + b.keys, center, math.sqrt(wa + wb), appearance, "union"))
        return nodes

    @staticmethod
    def link_score(a: Proposal, b: Proposal, gap: int, gate_scale: float):
        """Heuristic link score (not a probability): close, similar size, similar colour, short gap."""
        distance = math.dist(a.center, b.center)
        scale = max(8.0, a.radius + b.radius)
        if distance > gate_scale * max(45.0, 2.5 * scale) * math.sqrt(gap):
            return None
        size_ratio = max(a.radius, b.radius) / max(1.0, min(a.radius, b.radius))
        if size_ratio > 2:
            return None
        ca, cb = np.asarray(a.appearance), np.asarray(b.appearance)
        colour = float(np.sqrt(ca * cb).sum()) if ca.size and ca.shape == cb.shape else 0.5   # Bhattacharyya coefficient
        return 1.4 * math.exp(-0.5 * (distance / scale) ** 2) + 0.5 * colour - 0.8 * abs(math.log(size_ratio)) - 0.12 * (gap - 1)

    @classmethod
    def links(cls, nodes, max_gap: int, gate_scale: float):
        by_time = defaultdict(list)
        for p in nodes:
            by_time[p.time].append(p)
        edges = []
        for a in nodes:
            for gap in range(1, max_gap + 1):
                for b in by_time[a.time + gap]:
                    score = cls.link_score(a, b, gap, gate_scale)
                    if score is not None and score > 0:
                        edges.append((a.id, b.id, score))
        return edges

    @staticmethod
    def solve(nodes, links, appear_disappear_cost: float):
        """Ultrack's own MIP solver (CBC): every detection explained exactly once, no divisions."""
        import mip
        from ultrack.config.config import TrackingConfig
        from ultrack.core.solve.solver.mip_solver import MIPSolver
        from ..config import compute
        if not nodes:
            return {}, {"status": "empty"}
        limits = compute()["ultrack"]
        config = TrackingConfig(solver_name="CBC", n_threads=1, link_function="identity",
                                appear_weight=appear_disappear_cost, disappear_weight=appear_disappear_cost,
                                division_weight=0.0, solution_gap=0.0, time_limit=limits["solver_seconds"])
        solver = MIPSolver(config)
        ids = np.array([p.id for p in nodes], dtype=int)
        first, last = min(p.time for p in nodes), max(p.time for p in nodes)
        union_penalty = np.array([-0.28 if p.kind == "union" else 0.0 for p in nodes])   # unions need temporal support
        solver.add_nodes(ids, np.array([p.time == first for p in nodes]), np.array([p.time == last for p in nodes]),
                         nodes_prob=union_penalty)
        solver.add_edges(np.array([e[0] for e in links], dtype=int), np.array([e[1] for e in links], dtype=int),
                         np.array([e[2] for e in links], dtype=float))
        solver.set_standard_constraints()
        solver.enforce_nodes_solution_value(ids, variable="division", value=False)
        covering = defaultdict(list)
        for p in nodes:
            for key in p.keys:
                covering[key].append(p.id)
        for candidates in covering.values():
            solver.set_nodes_sum(np.array(candidates, dtype=int), total_sum=1)
        objective = solver.optimize()
        status = solver._model.status
        if status not in (mip.OptimizationStatus.OPTIMAL, mip.OptimizationStatus.FEASIBLE):
            raise RuntimeError(f"Ultrack found no solution: {status}")
        chosen = {p.id for p, v in zip(nodes, solver._nodes) if v.x > 0.5}
        parent = {int(b): int(a) for (a, b, _), v in zip(links, solver._edges) if v.x > 0.5}
        identities = {}
        for p in sorted(nodes, key=lambda p: (p.time, p.id)):
            if p.id in chosen:
                identities[p.id] = identities.get(parent.get(p.id), p.id)
        return identities, {"status": str(status), "objective": objective, "selected": len(chosen),
                            "unions": sum(p.kind == "union" and p.id in chosen for p in nodes), "links": len(parent)}
