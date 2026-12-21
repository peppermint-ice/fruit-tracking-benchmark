"""Family F6: point tracking. Points are seeded inside each fruit's mask, tracked into the next frame,
and a detection inherits the identity whose points land inside its mask (vote share ≥ `vote`, Hungarian).
Unmatched detections start new fruits.

Lucas–Kanade   classical pyramidal optical flow with a forward–backward check (OpenCV).
CoTracker3     learned joint tracking of many points over a window of frames (Karaev et al. 2024).
               window = 2 tracks adjacent frame pairs; larger windows let a fruit that vanished for up to
               window − 2 frames be found again from its last detection.
TAPNext++      learned recurrent point tracking; each group of points seeded in the same frame (a cohort)
               keeps its own recurrent state for the rest of the take (Jung, Zholus et al. 2026).
"""
from __future__ import annotations

import numpy as np

from .. import author_code
from ..matching import NewIdentities, assign, point_votes, seed_points
from .base import Tracker, torch_device


class LucasKanade(Tracker):
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        self.previous_gray = None
        self.points: list[np.ndarray] = []      # per previous detection
        self.identities: list[str] = []
        self.new = NewIdentities()

    def update(self, frame, image, masks):
        import cv2
        s = self.settings
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        window = (s["window_px"], s["window_px"])
        assigned: dict[int, str] = {}
        if self.previous_gray is not None and self.points:
            start = np.concatenate(self.points).astype(np.float32).reshape(-1, 1, 2)
            if len(start):
                moved, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, start, None, winSize=window, maxLevel=s["pyramid_levels"])
                if moved is not None:
                    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, moved, None, winSize=window, maxLevel=s["pyramid_levels"])
                    if back is not None:
                        good = (ok.ravel() > 0) & (ok_back.ravel() > 0) & (np.linalg.norm(back - start, axis=2).ravel() < s["fb_error_px"])
                        votes = np.zeros((len(masks), len(self.identities)))
                        offset = 0
                        for j, group in enumerate(self.points):
                            count = len(group)
                            landed = moved[offset:offset + count, 0][good[offset:offset + count]]
                            offset += count
                            if not len(landed):
                                continue
                            xy = np.rint(landed).astype(int)
                            for i, mask in enumerate(masks):
                                inside = (xy[:, 0] >= 0) & (xy[:, 0] < mask.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < mask.shape[0])
                                hits = xy[inside]
                                votes[i, j] = mask[hits[:, 1], hits[:, 0]].sum() / max(1, count)
                        assigned = {i: self.identities[j] for i, j in assign(votes, s["vote"]).items()}
        assigned, _ = self.new.fill(assigned, len(masks))

        # Seed fresh points in every current detection for the next frame.
        self.points, self.identities = [], []
        for i, mask in enumerate(masks):
            corners = cv2.goodFeaturesToTrack(gray, maxCorners=s["points_per_fruit"], qualityLevel=0.005, minDistance=2,
                                              mask=mask.astype(np.uint8), blockSize=3)
            if corners is None:   # textureless fruit: spread points evenly over the mask
                ys, xs = np.nonzero(mask)
                pick = np.linspace(0, len(xs) - 1, min(s["points_per_fruit"], len(xs)), dtype=int)
                corners = np.column_stack((xs[pick], ys[pick])).astype(np.float32)
            self.points.append(corners.reshape(-1, 2))
            self.identities.append(assigned[i])
        self.previous_gray = gray
        return assigned


class CoTracker3(Tracker):
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        import torch
        self.torch = torch
        self.device = torch_device(take.device)
        author_code.source("cotracker3")
        from cotracker.predictor import CoTrackerPredictor
        checkpoint = author_code.weights("cotracker3")["checkpoint"]
        self.model = CoTrackerPredictor(checkpoint=str(checkpoint), v2=False, offline=True).to(self.device).eval()
        self.window = int(self.settings["window"])
        self.images: list[np.ndarray] = []                 # last `window − 1` RGB frames
        self.last_seen: dict[str, tuple[int, np.ndarray]] = {}   # identity -> (frame index, mask)
        self.index = 0
        self.new = NewIdentities()
        self.record = {"checkpoint": str(checkpoint), "mode": "adjacent pairs" if self.window == 2 else f"window of {self.window} frames"}

    def update(self, frame, image, masks):
        torch = self.torch
        rgb = image[..., ::-1].copy()
        first = self.index - len(self.images)               # frame index of the oldest buffered image
        queries, owners = [], []
        for identity, (seen, mask) in self.last_seen.items():
            if seen < first:
                continue                                    # fell out of the window
            for x, y in seed_points(mask, self.settings["points_per_fruit"]):
                queries.append((seen - first, x, y))
                owners.append(identity)
        points = np.empty((0, 2))
        visible = np.empty(0, bool)
        if queries:
            video = np.stack(self.images + [rgb])
            video = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(self.device)
            query = torch.tensor(queries, dtype=torch.float32)[None].to(self.device)   # (time, x, y)
            with torch.inference_mode():
                tracks, visibility = self.model(video, queries=query, backward_tracking=False)
            points = tracks[0, -1].cpu().numpy()
            visible = visibility[0, -1].cpu().numpy().astype(bool)
        identities, votes = point_votes(points, owners, visible, masks)
        assigned = {j: identities[i] for i, j in assign(votes, self.settings["vote"]).items()}
        assigned, _ = self.new.fill(assigned, len(masks))

        for j, mask in enumerate(masks):
            self.last_seen[assigned[j]] = (self.index, mask)
        self.images = (self.images + [rgb])[-(self.window - 1):]
        self.index += 1
        return assigned


class TapNextPP(Tracker):
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        import torch
        self.torch = torch
        self.device = torch_device(take.device)
        author_code.source("tapnextpp")
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP as Model
        checkpoint = author_code.weights("tapnextpp")["checkpoint"]
        self.model = Model.from_checkpoint(checkpoint, device=str(self.device), half_precision=False, compile_model=False)
        self.model.eval()
        self.cohorts: list[dict] = []
        self.new = NewIdentities()
        self.record = {"checkpoint": str(checkpoint), "mode": "recurrent state per birth cohort"}

    def update(self, frame, image, masks):
        points, owners, visible = [], [], []
        with self.torch.inference_mode():
            for cohort in self.cohorts:
                xy, vis, cohort["state"] = self.model.track_frame(image, state=cohort["state"], autocast=False)
                points.extend(np.asarray(xy).reshape(-1, 2))
                owners.extend(cohort["owners"])
                visible.extend(np.asarray(vis).reshape(-1))
            identities, votes = point_votes(np.asarray(points).reshape(-1, 2), owners, np.asarray(visible, bool), masks)
            assigned = {j: identities[i] for i, j in assign(votes, self.settings["vote"]).items()}
            assigned, births = self.new.fill(assigned, len(masks))
            seeds, seed_owners = [], []
            for j in births:
                p = seed_points(masks[j], self.settings["points_per_fruit"])
                seeds.extend(p)
                seed_owners.extend([assigned[j]] * len(p))
            if seeds:
                _, _, state = self.model.track_frame(image, query_points_xy=np.asarray(seeds, np.float32), autocast=False)
                self.cohorts.append({"owners": seed_owners, "state": state})
        return assigned
