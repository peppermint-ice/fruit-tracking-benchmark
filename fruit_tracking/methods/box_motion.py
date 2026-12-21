"""Family F1: online box trackers that link detections by predicted motion and box overlap.

SORT, OC-SORT, SFSORT, ByteTrack, BoT-SORT, BoostTrack, BoostTrack++.
All run the authors' code (ByteTrack and BoT-SORT through the maintained Ultralytics port).
Each tracker returns boxes with track ids; those boxes are mapped back to their own detections by IoU ≥ 0.1.
"""
from __future__ import annotations

import inspect
import types

import numpy as np

from .. import author_code
from ..matching import boxes_to_detections
from .base import TakeInfo, Tracker, detections_array


class Sort(Tracker):
    """Kalman filter + IoU Hungarian matching (Bewley et al. 2016)."""

    def __init__(self, settings, take: TakeInfo):
        super().__init__(settings, take)
        author_code.source("sort")
        from sort import Sort as AuthorSort
        s = self.settings
        self.tracker = AuthorSort(max_age=s["max_age"], min_hits=s["min_hits"], iou_threshold=s["iou_threshold"])

    def update(self, frame, image, masks):
        out = self.tracker.update(detections_array(frame))
        return boxes_to_detections(frame["observations"], [(r[:4], int(r[4])) for r in out])


class OcSort(Tracker):
    """SORT with observation-centric re-update and motion-direction consistency (Cao et al. 2023)."""

    def __init__(self, settings, take):
        super().__init__(settings, take)
        author_code.source("ocsort")
        from trackers.ocsort_tracker.ocsort import OCSort
        s = self.settings
        self.tracker = OCSort(det_thresh=s["det_thresh"], max_age=s["max_age"], min_hits=s["min_hits"],
                              iou_threshold=s["iou_threshold"], delta_t=s["delta_t"], asso_func=s["asso_func"],
                              inertia=s["inertia"], use_byte=s["use_byte"])

    def update(self, frame, image, masks):
        size = (frame["height"], frame["width"])
        out = self.tracker.update(detections_array(frame), size, size)   # no rescaling: image size = input size
        return boxes_to_detections(frame["observations"], [(r[:4], int(r[4])) for r in out])


class SfSort(Tracker):
    """Detection-score-gated SORT without a Kalman filter (Morsali et al. 2024)."""

    def __init__(self, settings, take):
        super().__init__(settings, take)
        author_code.source("sfsort")
        from SFSORT import SFSORT
        s = self.settings
        self.tracker = SFSORT({
            "frame_width": take.width, "frame_height": take.height,
            "high_th": s["high_th"], "new_track_th": s["new_track_th"],
            "match_th_first": s["match_th_first"], "match_th_second": s["match_th_second"],
            "central_timeout": s["central_timeout"], "marginal_timeout": s["marginal_timeout"],
        })

    def update(self, frame, image, masks):
        detections = detections_array(frame)
        self.tracker.update(detections[:, :4], detections[:, 4])
        tracks = [(t.bbox, t.track_id) for t in self.tracker.active_tracks]
        return boxes_to_detections(frame["observations"], tracks)


class Ultralytics(Tracker):
    """ByteTrack and BoT-SORT from the Ultralytics package. Each output row carries its detection index."""

    def __init__(self, settings, take, kind: str):
        super().__init__(settings, take)
        import ultralytics
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML
        from pathlib import Path

        config = YAML.load(Path(ultralytics.__file__).parent / "cfg/trackers" / f"{kind}.yaml")
        config.update({k: v for k, v in settings.items() if k in config})
        self.kind = kind
        self.needs_image = kind == "botsort"
        cls = BOTSORT if kind == "botsort" else BYTETracker
        # frame_rate=30 keeps `track_buffer` in frames (the buffer is scaled by frame_rate / 30).
        extra = {"frame_rate": 30} if "frame_rate" in inspect.signature(cls).parameters else {}
        self.tracker = cls(types.SimpleNamespace(**config), **extra)
        self.record = {"ultralytics_version": ultralytics.__version__, "config": config}

    def update(self, frame, image, masks):
        from ultralytics.engine.results import Boxes
        rows = [[*o["bbox"], o["score"], 0] for o in frame["observations"]]
        boxes = Boxes(np.asarray(rows, np.float32).reshape(-1, 6), (frame["height"], frame["width"]))
        out = self.tracker.update(boxes, image)
        n = len(frame["observations"])
        return {int(r[-1]): str(int(r[4])) for r in out if 0 <= int(r[-1]) < n}


CUE_WEIGHTS = {   # IoU, Mahalanobis, shape
    "author": (0.5, 0.25, 0.25),
    "motion": (0.2, 0.6, 0.2),
    "shape": (0.2, 0.2, 0.6),
}


def configure_boosttrack(settings: dict, plus_plus: bool, use_embedding: bool):
    """Set BoostTrack's global settings tables from our settings and return the tracker class.

    BoostTrack keeps its settings in class-level dictionaries. Each run is its own process,
    so setting them here affects only this run.
    """
    author_code.source("boosttrack")
    from default_settings import BoostTrackPlusPlusSettings, BoostTrackSettings, GeneralSettings
    # 'fruit' is not a known dataset, so no MOT17-specific overrides apply; MOT17's effective
    # values are written explicitly below as our defaults (det_thresh 0.6, dlo_boost_coef 0.65).
    GeneralSettings.values.update(
        dataset="fruit", use_embedding=use_embedding, det_thresh=settings["det_thresh"],
        min_hits=settings["min_hits"], iou_threshold=settings["iou_threshold"], use_ecc=settings["use_ecc"])
    iou, mhd, shape = CUE_WEIGHTS[settings["cue_weights"]]
    boost = settings.get("confidence_boost", True)
    BoostTrackSettings.values.update(lambda_iou=iou, lambda_mhd=mhd, lambda_shape=shape,
                                     use_dlo_boost=boost, use_duo_boost=boost, dlo_boost_coef=0.65)
    if plus_plus:
        BoostTrackPlusPlusSettings.values.update(use_rich_s=settings.get("use_rich_s", True),
                                                 use_sb=settings.get("use_sb", True),
                                                 use_vt=settings.get("use_vt", True))
    else:
        BoostTrackPlusPlusSettings.values.update(use_rich_s=False, use_sb=False, use_vt=False)
    from tracker.boost_track import BoostTrack
    return BoostTrack, {"GeneralSettings": dict(GeneralSettings.values),
                        "BoostTrackSettings": dict(BoostTrackSettings.values),
                        "BoostTrackPlusPlusSettings": dict(BoostTrackPlusPlusSettings.values)}


class BoostTrackBoxes(Tracker):
    """BoostTrack / BoostTrack++ without appearance (Stanojević & Todorović 2024)."""
    needs_image = True     # camera-motion compensation (ECC) reads the image

    def __init__(self, settings, take, plus_plus: bool):
        super().__init__(settings, take)
        cls, self.record = configure_boosttrack(self.settings, plus_plus, use_embedding=False)
        self.tracker = cls(video_name=take.name)
        self.tracker.max_age = self.settings["max_age"]   # the author derives it from a MOT frame-rate table

    def update(self, frame, image, masks):
        shape = types.SimpleNamespace(shape=(1, 3, frame["height"], frame["width"]))   # no rescaling
        out = self.tracker.update(detections_array(frame), shape, image, str(frame["frame"]))
        return boxes_to_detections(frame["observations"], [(r[:4], int(r[4])) for r in out])
