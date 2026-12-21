"""The interface every tracking method implements.

A tracker sees the frames of one take in order. For each frame it receives the detections
(and, if it asks for them, the image and the detection masks) and returns an identity for
each detection it wants to label: {detection index: identity string}. Detections it leaves out
count as "unassigned". Identities only need to be unique within the take.

Offline methods (AFLink) may relabel identities at the end through `finish()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TakeInfo:
    """What a tracker may know about the take before it starts."""
    name: str
    width: int
    height: int
    frames: list[dict] = field(default_factory=list)   # frame payloads (no images), for offline methods
    device: str = "cpu"                                # "cpu" or "cuda"
    plant: int = 0
    production: bool = False   # True for full-corpus runs: fruit weights trained on all plants are used


class Tracker:
    needs_image = False
    needs_masks = False

    def __init__(self, settings: dict, take: TakeInfo):
        self.settings = dict(settings)
        self.take = take
        # Everything that defines this run beyond `settings` (author constants, patches, weights) goes here
        # and is stored next to the result.
        self.record: dict = {}

    def update(self, frame: dict, image: np.ndarray | None, masks: list[np.ndarray] | None) -> dict[int, str]:
        raise NotImplementedError

    def finish(self) -> dict[str, str]:
        """Identity renaming after the last frame ({old: new}); empty for online trackers."""
        return {}

    def close(self) -> None:
        pass


def detections_array(frame: dict) -> np.ndarray:
    """N × 5 array: x1, y1, x2, y2, score."""
    rows = [[*o["bbox"], o["score"]] for o in frame["observations"]]
    return np.asarray(rows, float).reshape(-1, 5)


def torch_device(name: str):
    """The requested torch device. CUDA is never replaced by CPU silently (or the other way round)."""
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if name != "cuda":
        raise ValueError(f"Unknown device {name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; refusing to fall back to CPU")
    # Strict float32 on GPU, the same numerics as on CPU.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda")
