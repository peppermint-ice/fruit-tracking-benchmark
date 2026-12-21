"""Family F3: methods that match the whole configuration of fruits between frames.

NeSTCount matches shape-context descriptors of the fruit layout (built for fruit counting).
BCPD and DET register the 2D point set of fruit centres from one frame onto the next
(DET also uses each fruit's colour histogram); correspondence probabilities decide identities.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .. import author_code
from ..matching import NewIdentities, assign
from .base import Tracker


class NeSTCount(Tracker):
    """Nested shape-context fruit association (Guan et al. 2026)."""

    def __init__(self, settings, take):
        super().__init__(settings, take)
        source = author_code.source("nestcount")
        import sys
        sys.path.insert(0, str(source / "fruit_counter"))
        import fruit_counter_v3 as v3
        s = self.settings
        # The author code reads these module constants at call time.
        v3.SC_KNN_K = s["knn_k"]
        v3.GATE_POS = s["gate_pos"]
        v3.W_EGO_PASS2 = s["w_ego_pass2"]
        # `unmatched_cost` is a default argument bound at import, so the function is wrapped instead.
        if not hasattr(v3, "_author_hungarian"):
            v3._author_hungarian = v3.hungarian
        v3.hungarian = lambda cost, uc=s["unmatched_cost"]: v3._author_hungarian(cost, uc)
        dormant = v3.DormantParams(max_frames=s["dormant_max_frames"])

        class Counter(v3.FruitCounter):
            """The author counter, reading boxes from our frames instead of YOLO text files."""

            def __init__(self, width, height):
                self.W, self.H = width, height
                self.dp = dormant
                self.registry, self.next_gid, self.results = {}, 0, []
                self.total_count, self.conservation_failures, self.current = 0, [], None

            def _load(self, index):
                frame = self.current
                boxes = [v3.Box(j, 0, (x1 + x2) / 2 / self.W, (y1 + y2) / 2 / self.H, (x2 - x1) / self.W, (y2 - y1) / self.H)
                         for j, o in enumerate(frame["observations"]) for x1, y1, x2, y2 in [o["bbox"]]]
                features, _ = v3.build_fingerprints(boxes, self.W, self.H)
                return frame["image"], "", boxes, features, self.W, self.H

        self.counter = Counter(take.width, take.height)
        self.index = 0

    def update(self, frame, image, masks):
        self.counter.current = frame
        if self.index == 0:
            self.counter._proc0()
        else:
            self.counter._proc(self.index)
        self.index += 1
        result = self.counter.results[-1]
        if not result.conservation_ok:
            raise RuntimeError("NeSTCount conservation check failed (author consistency check)")
        return {j: str(gid) for j, gid in result.box_gid.items()}


class Registration(Tracker):
    """BCPD / DET: register the previous frame's fruit centres onto the current frame.

    Centres are scaled by the image width. With fewer than 3 detections the registration is undefined
    (the binary needs more points than dimensions), so those frames are left unassigned. If the binary
    stops on a numerical check, that frame pair has no correspondence and every detection starts a new track;
    the reason is recorded.
    """

    def __init__(self, settings, take, kind: str):
        super().__init__(settings, take)
        self.kind = kind
        self.binary = author_code.weights(kind)["binary"]
        self.previous = None            # (centres, observations, identities)
        self.new = NewIdentities()
        self.failures: dict[str, int] = {}
        self.record = {"binary": str(self.binary), "failures": self.failures}

    def options(self) -> list[str]:
        s = self.settings
        result = ["-N1", "-n100", f"-w{s['outlier_w']}", "-sP"]
        if s.get("lambda") is not None:
            result.append(f"-l{s['lambda']}")
        if s.get("beta") is not None:
            result.append(f"-b{s['beta']}")
        return result

    def update(self, frame, image, masks):
        observations = frame["observations"]
        centres = np.asarray([o["center"] for o in observations], float).reshape(-1, 2) / frame["width"]
        if len(observations) < 3:
            self.previous = None
            return {}
        assigned: dict[int, str] = {}
        if self.previous is not None:
            probability, failure = self._correspondence(centres, observations)
            if failure:
                self.failures[failure] = self.failures.get(failure, 0) + 1
            else:
                old_ids = self.previous[2]
                assigned = {i: old_ids[j] for i, j in assign(probability, self.settings["min_posterior"]).items()}
        assigned, _ = self.new.fill(assigned, len(observations))
        self.previous = (centres, observations, [assigned[i] for i in range(len(observations))])
        return assigned

    def _correspondence(self, centres, observations):
        old_centres, old_observations, _ = self.previous
        probability = np.zeros((len(observations), len(old_centres)))
        with tempfile.TemporaryDirectory(prefix="registration-") as folder:
            folder = Path(folder)
            np.savetxt(folder / "X.txt", centres)
            np.savetxt(folder / "Y.txt", old_centres)
            command = [str(self.binary), "-x", str(folder / "X.txt"), "-y", str(folder / "Y.txt"),
                       *self.options(), "-o", str(folder / "result_")]
            if self.kind == "det":
                fx = np.asarray([o["appearance"] for o in observations], float)
                fy = np.asarray([o["appearance"] for o in old_observations], float)
                # A colour bin that is constant within a frame has zero scale in DET's normalisation (NaN).
                varying = (fx.std(0) > 1e-6) & (fy.std(0) > 1e-6)
                if not varying.any():
                    return probability, "no_varying_colour_features"
                np.savetxt(folder / "Fx.txt", fx[:, varying])
                np.savetxt(folder / "Fy.txt", fy[:, varying])
                command += ["-X", str(folder / "Fx.txt"), "-Y", str(folder / "Fy.txt")]
            environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            run = subprocess.run(command, cwd=folder, env=environment, capture_output=True, text=True, timeout=90)
            text = run.stdout + run.stderr
            if run.returncode:
                if "Invalid residual scales" in text:
                    return probability, "diverged" if "nan" in text else "degenerate_residual_scale"
                if "LU decomp" in text:
                    return probability, "singular_rigid_update"
                raise RuntimeError(f"{self.kind} binary failed: {text[-2000:]}")
            for line in (folder / "result_P.txt").read_text().splitlines():
                fields = line.split()
                if len(fields) != 3:
                    continue
                try:
                    n, m, p = int(fields[0]) - 1, int(fields[1]) - 1, float(fields[2])
                except ValueError:
                    continue
                if 0 <= n < len(observations) and 0 <= m < len(old_centres):
                    probability[n, m] = p
        return probability, None
