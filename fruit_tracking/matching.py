"""Shared building blocks that turn a tracker's output into an identity for each detection.

Trackers produce different things: boxes (SORT family), label images (video segmentation)
or point positions (point trackers). These functions map each of them back to the detections,
always with an optimal one-to-one assignment (Hungarian), so one detection gets at most one identity
and one identity is given to at most one detection per frame.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(scores: np.ndarray, minimum: float) -> dict[int, int]:
    """One-to-one assignment maximising the total score; pairs below `minimum` are not assigned.

    Each row also gets a private "no match" option worth just under `minimum`, so a rejected pair
    never blocks a valid alternative.
    """
    scores = np.asarray(scores, float)
    if scores.size == 0:
        return {}
    rows, cols = scores.shape
    no_match = np.full((rows, rows), minimum - 1e-8)
    chosen_rows, chosen_cols = linear_sum_assignment(-np.concatenate([scores, no_match], axis=1))
    return {int(i): int(j) for i, j in zip(chosen_rows, chosen_cols) if j < cols and scores[i, j] >= minimum}


def box_iou(a, b) -> np.ndarray:
    """IoU between every box in `a` and every box in `b` (x1, y1, x2, y2)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)[:, None]
    area_b = (b[:, 2:] - b[:, :2]).prod(1)[None, :]
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def boxes_to_detections(observations: list[dict], tracks: list[tuple], minimum_iou: float = 0.1) -> dict[int, str]:
    """Map tracker output boxes [(box, identity), ...] to detection indices."""
    tracks = list(tracks)
    if not observations or not tracks:
        return {}
    iou = box_iou([o["bbox"] for o in observations], [t[0] for t in tracks])
    return {i: str(tracks[j][1]) for i, j in assign(iou, minimum_iou).items()}


def labels_to_detections(masks: list[np.ndarray], labels: np.ndarray, minimum_iou: float) -> dict[int, str]:
    """Map a label image (0 = background, k = object k) to detection masks by mask IoU."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if not masks or not len(ids):
        return {}
    scores = np.zeros((len(masks), len(ids)))
    for j, ident in enumerate(ids):
        region = labels == ident
        area = region.sum()
        for i, mask in enumerate(masks):
            intersection = np.count_nonzero(mask & region)
            scores[i, j] = intersection / max(1, mask.sum() + area - intersection)
    return {i: str(int(ids[j])) for i, j in assign(scores, minimum_iou).items()}


def point_votes(points: np.ndarray, owners: list[str], visible: np.ndarray, masks: list[np.ndarray]):
    """For every identity, the share of its points (visible or not) that land inside each detection mask.

    Returns (identities, scores[identity, detection]).
    """
    identities = list(dict.fromkeys(owners))
    scores = np.zeros((len(identities), len(masks)))
    points = np.asarray(points, float).reshape(-1, 2)
    if not len(points):
        return identities, scores
    finite = np.isfinite(points).all(1)
    good = np.asarray(visible, bool).reshape(-1) & finite
    xy = np.floor(np.where(np.isfinite(points), points, -1)).astype(int)
    owners = np.asarray(owners)
    for i, ident in enumerate(identities):
        own = owners == ident
        usable = own & good
        for j, mask in enumerate(masks):
            h, w = mask.shape
            inside = usable & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            index = np.flatnonzero(inside)
            scores[i, j] = np.count_nonzero(mask[xy[index, 1], xy[index, 0]]) / max(1, own.sum())
    return identities, scores


def seed_points(mask: np.ndarray, maximum: int) -> np.ndarray:
    """Up to `maximum` well-spread points inside a mask (farthest-point sampling from the centre).

    Points are taken from the inner part of the mask (distance to the edge ≥ 25% of the maximum),
    so they stay on the fruit when the mask edge is noisy.
    """
    import cv2
    mask = np.asarray(mask, np.uint8)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.empty((0, 2), np.float32)
    candidates = np.column_stack((xs, ys)).astype(np.float32)
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)[ys, xs]
    inner = candidates[depth >= max(1.0, depth.max() * 0.25)]
    if len(inner):
        candidates = inner
    centre = candidates.mean(0)
    chosen = [int(np.argmin(((candidates - centre) ** 2).sum(1)))]
    distance = ((candidates - candidates[chosen[0]]) ** 2).sum(1)
    for _ in range(min(maximum, len(candidates)) - 1):
        i = int(distance.argmax())
        if distance[i] <= 0:
            break
        chosen.append(i)
        distance = np.minimum(distance, ((candidates - candidates[i]) ** 2).sum(1))
    return candidates[chosen]


class NewIdentities:
    """Hands out new identities 1, 2, 3, ... to detections that were not matched."""

    def __init__(self):
        self.next = 1

    def fill(self, assigned: dict[int, str], count: int) -> tuple[dict[int, str], list[int]]:
        births = []
        for j in range(count):
            if j not in assigned:
                assigned[j] = str(self.next)
                self.next += 1
                births.append(j)
        return assigned, births
