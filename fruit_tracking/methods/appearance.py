"""Family F2: box trackers that add an appearance (re-identification) feature to motion.

DeepSORT and StrongSORT use MARS-small128; BoostTrack re-ID, BoostTrack++ re-ID and CropTrack use
OSNet-AIN. All appearance networks were trained on people; the `weights` setting switches between the
author weights and our fruit-trained weights.
"""
from __future__ import annotations

import importlib.util
import sys
import types

import numpy as np

from .. import author_code
from ..matching import boxes_to_detections
from ..models.encoders import make_encoder
from .base import TakeInfo, Tracker, detections_array
from .box_motion import configure_boosttrack


def _encoder(model: str, settings: dict, take: TakeInfo):
    return make_encoder(model, settings["weights"], take.name, take.plant, take.production, take.device)


class DeepSort(Tracker):
    """Kalman motion + MARS appearance with a cosine gallery (Wojke et al. 2017)."""
    needs_image = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        author_code.source("deepsort")
        from deep_sort import nn_matching
        from deep_sort.detection import Detection
        from deep_sort.tracker import Tracker as AuthorTracker
        s = self.settings
        metric = nn_matching.NearestNeighborDistanceMetric("cosine", s["max_cosine_distance"], s["nn_budget"])
        self.tracker = AuthorTracker(metric, max_iou_distance=s["max_iou_distance"], max_age=s["max_age"], n_init=s["n_init"])
        self.Detection = Detection
        self.encoder = _encoder("mars", s, take)
        self.record = {"encoder": str(self.encoder.checkpoint)}

    def update(self, frame, image, masks):
        observations = frame["observations"]
        features = self.encoder.features(image, observations)
        detections = [self.Detection([x1, y1, x2 - x1, y2 - y1], o["score"], f)
                      for o, f in zip(observations, features) for x1, y1, x2, y2 in [o["bbox"]]]
        self.tracker.predict()
        self.tracker.update(detections)
        # Output: confirmed tracks updated in this frame (author convention for written results).
        tracks = [(t.to_tlbr(), t.track_id) for t in self.tracker.tracks if t.is_confirmed() and t.time_since_update <= 1]
        return boxes_to_detections(observations, tracks)

    def close(self):
        self.encoder.save()


class StrongSort(Tracker):
    """DeepSORT with EMA features, NSA Kalman, appearance–motion mixing and ECC (Du et al. 2023)."""
    needs_image = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        source = author_code.source("strongsort")
        s = self.settings
        # StrongSORT reads its options from a module called `opts`.
        self.options = types.SimpleNamespace(EMA=True, EMA_alpha=s["ema_alpha"], NSA=s["nsa"], MC=True,
                                             MC_lambda=s["mc_lambda"], woC=False, ECC=s["ecc"], ecc={"view": {}})
        sys.modules["opts"] = types.SimpleNamespace(opt=self.options)
        spec = importlib.util.spec_from_file_location("strongsort_ecc", source / "others/ecc.py")
        ecc_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ecc_module)
        self.ecc = ecc_module.ECC
        from deep_sort import nn_matching
        from deep_sort.detection import Detection
        from deep_sort.tracker import Tracker as AuthorTracker
        metric = nn_matching.NearestNeighborDistanceMetric("cosine", s["max_cosine_distance"], 1)   # author: budget 1 with EMA
        self.tracker = AuthorTracker(metric, max_age=s["max_age"], n_init=s["n_init"])
        self.Detection = Detection
        self.encoder = _encoder("mars", s, take)
        self.previous = None
        self.record = {"encoder": str(self.encoder.checkpoint)}

    def update(self, frame, image, masks):
        import cv2
        observations = frame["observations"]
        features = self.encoder.features(image, observations)
        detections = [self.Detection([x1, y1, x2 - x1, y2 - y1], o["score"], f)
                      for o, f in zip(observations, features) for x1, y1, x2, y2 in [o["bbox"]]]
        if self.settings["ecc"] and self.previous is not None:
            try:
                warp, _ = self.ecc(self.previous, image)
                if warp.shape == (2, 3):
                    warp = np.vstack((warp, [0, 0, 1]))
            except cv2.error:            # ECC did not converge: assume no camera motion
                warp = np.eye(3)
            self.options.ecc["view"] = {str(frame["seq"]): warp}
            self.tracker.camera_update("view", frame["seq"])
        self.tracker.predict()
        self.tracker.update(detections)
        self.previous = image.copy()
        tracks = [(t.to_tlbr(), t.track_id) for t in self.tracker.tracks if t.is_confirmed() and t.time_since_update <= 1]
        return boxes_to_detections(observations, tracks)

    def close(self):
        self.encoder.save()


class _BoxEmbedder:
    """Gives BoostTrack the embedding interface it expects (compute_embedding(image, boxes, tag)).

    BoostTrack passes boxes, not detections; boxes are matched back to the frame's detections by their exact
    coordinates so the feature cache (keyed by detection) can be used.
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self.observations: list[dict] = []

    def compute_embedding(self, image, boxes, tag):
        chosen = []
        for box in np.asarray(boxes, float).reshape(-1, 4):
            match = next(o for o in self.observations if np.allclose(o["bbox"], box, atol=1e-3))
            chosen.append(match)
        return self.encoder.features(image, chosen)


class BoostTrackReid(Tracker):
    """BoostTrack / BoostTrack++ with OSNet-AIN appearance."""
    needs_image = True

    def __init__(self, settings, take, plus_plus: bool):
        super().__init__(settings, take)
        # Built without the author embedder (which would load its own pedestrian model),
        # then given ours; the tracker uses whatever `embedder` holds.
        cls, self.record = configure_boosttrack(self.settings, plus_plus, use_embedding=False)
        self.tracker = cls(video_name=take.name)
        self.tracker.max_age = self.settings["max_age"]
        self.encoder = _encoder("osnet_ain", self.settings, take)
        self.embedder = _BoxEmbedder(self.encoder)
        self.tracker.embedder = self.embedder
        self.record["encoder"] = str(self.encoder.checkpoint)

    def update(self, frame, image, masks):
        self.embedder.observations = frame["observations"]
        shape = types.SimpleNamespace(shape=(1, 3, frame["height"], frame["width"]))
        out = self.tracker.update(detections_array(frame), shape, image, str(frame["frame"]))
        return boxes_to_detections(frame["observations"], [(r[:4], int(r[4])) for r in out])

    def close(self):
        self.encoder.save()


CROPTRACK_ALPHA = {"author": [0.5, 0.9, 0.1], "appearance": [0.3, 1.0, 0.1], "motion": [0.8, 0.5, 0.1]}


class CropTrack(Tracker):
    """ByteTrack-style association with spatial and appearance cues for crop rows (Al Muzaddid et al. 2025).

    The authors' PHA appearance model is unreleased; OSNet-AIN takes its place (recorded with every run).
    """
    needs_image = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        source = author_code.source("croptrack")
        sys.path.insert(0, str(source / "src"))
        from tracker.croptrack import CropTrack as AuthorCropTrack
        s = self.settings
        args = types.SimpleNamespace(alpha=CROPTRACK_ALPHA[s["alpha"]], track_thresh=s["track_thresh"],
                                     track_buffer=s["track_buffer"], match_thresh=s["match_thresh"],
                                     min_box_area=100, mot20=False)   # min_box_area is not used by the tracker core
        self.tracker = AuthorCropTrack(args, frame_rate=30)            # buffer in frames
        self.encoder = _encoder("osnet_ain", s, take)
        self.record = {"encoder": str(self.encoder.checkpoint), "appearance": "OSNet-AIN in place of unreleased PHA",
                       "new_track_threshold": s["track_thresh"] + 0.1}

    def update(self, frame, image, masks):
        observations = frame["observations"]
        features = self.encoder.features(image, observations)
        size = [frame["height"], frame["width"]]
        tracks, _ = self.tracker.update(detections_array(frame).astype(np.float32), frame["image"], size, size, features)
        boxes = [([t.tlwh[0], t.tlwh[1], t.tlwh[0] + t.tlwh[2], t.tlwh[1] + t.tlwh[3]], int(t.track_id)) for t in tracks]
        return boxes_to_detections(observations, boxes)

    def close(self):
        self.encoder.save()
