"""Which YOLO detections are ripe fruit: the colour rules, and the per-detection features the trackers read.

YOLO detects every tomato (green, turning, red, yellow). Trackers receive only ripe fruit. A detection is ripe when
its mask holds a coherent patch of ripe colour:

  red          the original rule (OpenCV hue <= 9 or >= 170, s >= 55, v >= 28, LAB a* >= 138, R-G >= 12)
  red_shade    red + dim saturated red-orange pixels (hue <= 14 or >= 170, s >= 140, 12 <= v < 80): red fruit in shade
  yellow       ripe yellow-orange fruit of the yellow cultivar (hue <= 22 or >= 170, s >= 130, b* >= 140; or
               lemon hue 23-26, s >= 175, b* >= 165; v >= 30), and the ripe colour must dominate the mask
  combined     red_shade or yellow on every plant (used 2026-12-22 to 2026-12-24)
  by_plant     yellow on the yellow-fruited plants (YELLOW_PLANTS), red_shade on all others (the rule in use)

On red-fruited plants the yellow part of `combined` mostly adds orange, turning fruit, which the reviewer rejects as
unripe (tomato_uncovered ANALYSIS_DIARY.md, 2026-12-24); hence `by_plant`. After the colour rule, a detection is dropped when its mask has fewer
than 12 pixels or overlaps an already kept mask of the same frame with IoU >= 0.85 (duplicate instance).
Features (centre, radius, colour histogram, contour, corner points) are computed exactly as in the earlier
within-view databases so that the original rule reproduces the earlier inputs.
"""
from __future__ import annotations

import cv2
import numpy as np

RULES = ("red", "red_shade", "yellow", "combined", "by_plant")
YELLOW_PLANTS = (8, 21)          # yellow-fruited cultivar; every other plant in the corpus has red fruit
DUPLICATE_IOU = .85
MIN_MASK_PIXELS = 12


def rule_for_plant(rule, plant):
    """The colour rule to apply to one plant (resolves `by_plant`)."""
    if rule != "by_plant":
        return rule
    return "yellow" if plant in YELLOW_PLANTS else "red_shade"


def _patch(mask, pixels, min_px, patch_min, core_min, patch_alone):
    area = int(mask.sum())
    if not area:
        return False, 0, 0., 0.
    pixels = mask & pixels
    _, _, stats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8), connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    core = distance >= max(1.0, .45 * float(distance.max()))
    core_share = float(pixels[core].mean()) if core.any() else 0.
    patch = largest / area
    ok = largest >= min_px and patch >= patch_min and (core_share >= core_min or (patch_alone is not None and patch >= patch_alone))
    return bool(ok), largest, patch, core_share


def colour_evidence(mask, hsv, lab, red_excess, rule="combined"):
    """Evidence dict with 'red' (True = ripe, the key name kept from the earlier inputs) for one mask crop."""
    if rule not in RULES or rule == "by_plant":
        raise ValueError(f"unknown or unresolved colour rule {rule!r}")
    h, s, v = cv2.split(hsv)
    a, b = lab[:, :, 1], lab[:, :, 2]
    bright = ((h <= 9) | (h >= 170)) & (s >= 55) & (v >= 28) & (a >= 138) & (red_excess >= 12)
    out = {}
    if rule in ("red", "red_shade", "combined"):
        red_pixels = bright
        if rule != "red":
            red_pixels = bright | (((h <= 14) | (h >= 170)) & (s >= 140) & (v >= 12) & (v < 80))
        ok, largest, patch, core = _patch(mask, red_pixels, 12, .10, .12, .18)
        out.update(red=ok, red_pixels=largest, patch_fraction=patch, core_red_fraction=core)
        if rule == "red":
            return out
        out["rule_red"] = ok
    if rule in ("yellow", "combined"):
        orange = ((h <= 22) | (h >= 170)) & (s >= 130) & (b >= 140)
        lemon = (h > 22) & (h <= 26) & (s >= 175) & (b >= 165)
        ok, largest, patch, core = _patch(mask, (orange | lemon) & (v >= 30), 12, .30, .55, None)
        out.update(rule_yellow=ok, yellow_pixels=largest, yellow_patch_fraction=patch, core_yellow_fraction=core)
        out["red"] = bool(out.get("rule_red")) or ok if rule == "combined" else ok
    out["rule"] = rule
    return out


def duplicate_mask_overlap(origin_a, mask_a, origin_b, mask_b):
    """Mask IoU in original image coordinates."""
    ax, ay = origin_a
    bx, by = origin_b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + mask_a.shape[1], bx + mask_b.shape[1]), min(ay + mask_a.shape[0], by + mask_b.shape[0])
    if x2 <= x1 or y2 <= y1:
        return 0.
    intersection = int(np.logical_and(mask_a[y1 - ay:y2 - ay, x1 - ax:x2 - ax], mask_b[y1 - by:y2 - by, x1 - bx:x2 - bx]).sum())
    union = int(np.count_nonzero(mask_a)) + int(np.count_nonzero(mask_b)) - intersection
    return intersection / max(union, 1)


def select(frame_key, boxes, masks, image, rule="combined"):
    """Ripe-fruit observations of one frame. masks: iterable of (detection index, full-resolution bool mask).
    Returns (observations, rejected) where rejected lists (index, reason)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    red_excess = image[:, :, 2].astype(np.int16) - image[:, :, 1]
    h, w = image.shape[:2]
    observations, rejected, kept = [], [], []
    for index, mask in masks:
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        box = boxes[index]
        x1, y1 = np.maximum(np.floor(box[:2]).astype(int) - 3, 0)
        x2, y2 = np.minimum(np.ceil(box[2:]).astype(int) + 4, [w, h])
        crop = np.s_[y1:y2, x1:x2]
        m = mask[crop]
        colour = colour_evidence(m, hsv[crop], lab[crop], red_excess[crop], rule)
        colour.update(prior_label=None, prior_red_fraction=None)
        if not colour["red"]:
            rejected.append((index, "no_ripe_colour_patch"))
            continue
        ys, xs = np.nonzero(m)
        if len(xs) < MIN_MASK_PIXELS:
            rejected.append((index, "mask_too_small"))
            continue
        if any(duplicate_mask_overlap((int(x1), int(y1)), m, origin, other) >= DUPLICATE_IOU for _, origin, other in kept):
            rejected.append((index, "duplicate_instance_mask"))
            continue
        kept.append((index, (int(x1), int(y1)), m.copy()))
        center = [float(np.mean(xs) + x1), float(np.mean(ys) + y1)]
        radius = max(3., float(np.sqrt(len(xs) / np.pi)))
        contours, _ = cv2.findContours(m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else np.empty((0, 1, 2))
        contour = cv2.approxPolyDP(contour, 1.3, True).reshape(-1, 2) + [x1, y1] if len(contour) else np.empty((0, 2))
        hist = cv2.calcHist([hsv[crop]], [0, 1], m.astype("uint8"), [12, 4], [0, 180, 0, 256]).reshape(-1)
        hist = (hist / max(float(hist.sum()), 1)).astype(float).tolist()
        corners = cv2.goodFeaturesToTrack(gray[crop], maxCorners=20, qualityLevel=.005, minDistance=2,
                                          mask=m.astype("uint8"), blockSize=3)
        points = (corners.reshape(-1, 2) + [x1, y1]).tolist() if corners is not None else []
        if len(points) < 6:
            inds = np.linspace(0, len(xs) - 1, min(16, len(xs)), dtype=int)
            points = np.column_stack((xs[inds] + x1, ys[inds] + y1)).astype(float).tolist()
        observations.append({"key": f"{frame_key}:D{index}", "index": int(index), "center": center,
                             "bbox": [float(x) for x in box], "radius_px": radius, "colour": colour,
                             "xyz": None, "sigma_m": None, "appearance": hist,
                             "contour": contour.astype(float).tolist(), "points": points,
                             "depth_reason": "not_computed"})
    return observations, rejected
