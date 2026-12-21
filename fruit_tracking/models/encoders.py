"""Appearance encoders: a crop of each detection -> a unit-length feature vector.

  MARS-small128 (DeepSORT, StrongSORT): box widened to aspect 1:2, resized to 64×128, BGR uint8, 128-d.
      The author network is a TensorFlow graph; we use its PyTorch port (models/mars.py), whose features
      match the graph to 2.4e-7.
  OSNet-AIN x1.0 (BoostTrack re-ID, BoostTrack++ re-ID, CropTrack): box crop, RGB 128×256, ImageNet
      normalisation, 512-d.

`weights` is "author" (trained on people) or "fruit" (our training, step 3). Fruit weights are chosen per
plant so that a model never encodes a plant it was trained on (see training/folds.py).

Features are cached per take and weight file, because the settings search runs the same take many times.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from .. import author_code
from ..config import paths, work_dir

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def mars_crop(image: np.ndarray, box) -> np.ndarray:
    """The DeepSORT box encoder's crop: widen to width = height / 2 around the centre, clip, resize."""
    import cv2
    x1, y1, x2, y2 = map(float, box)
    width = (y2 - y1) * 0.5
    x1 -= (width - (x2 - x1)) / 2
    x2 = x1 + width
    x1, y1, x2, y2 = np.asarray([x1, y1, x2, y2]).astype(int)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Empty MARS crop for box {box}")
    return cv2.resize(image[y1:y2, x1:x2], (64, 128))


def osnet_crop(image: np.ndarray, box) -> np.ndarray:
    """BoostTrack's OSNet preprocessing: crop, RGB, 128 wide × 256 high, ImageNet normalisation, CHW."""
    import cv2
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.round(box).astype(int)
    x1, x2 = np.clip([x1, x2], 0, w)
    y1, y2 = np.clip([y1, y2], 0, h)
    crop = image[y1:y2, x1:x2]
    if not crop.size:
        raise ValueError(f"Empty OSNet crop for box {box}")
    rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (128, 256)).astype(np.float32) / 255
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def load_osnet_architecture():
    """The OSNet-AIN definition shipped with the author checkpoint (deep-person-reid)."""
    file = author_code.weights("boosttrack")["architecture"]
    spec = importlib.util.spec_from_file_location("osnet_ain", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoder:
    """Shared logic: crop, run the network in small batches, normalise, cache by observation key."""

    dimension = 0

    def __init__(self, checkpoint: Path, take_name: str, device: str = "cpu"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint)
        tag = hashlib.sha256(str(self.checkpoint.resolve()).encode()).hexdigest()[:12]
        self.cache_file = work_dir("cache", "embeddings", type(self).__name__, tag) / f"{take_name}.npz"
        self.cache: dict[str, np.ndarray] = {}
        if self.cache_file.exists():
            with np.load(self.cache_file) as stored:
                self.cache = {k: stored[k] for k in stored.files}
        self.changed = False
        self.net = None   # loaded lazily: a fully cached take never loads the network

    def features(self, image: np.ndarray, observations: list[dict]) -> np.ndarray:
        missing = [o for o in observations if o["key"] not in self.cache]
        if missing:
            if self.net is None:
                self.net = self.load().to(self.device).eval()
            with self.torch.inference_mode():
                for start in range(0, len(missing), 32):
                    chunk = missing[start:start + 32]
                    vectors = self.encode(image, [o["bbox"] for o in chunk])
                    for o, v in zip(chunk, vectors):
                        self.cache[o["key"]] = v
            self.changed = True
        return np.asarray([self.cache[o["key"]] for o in observations], np.float32).reshape(-1, self.dimension)

    def save(self) -> None:
        if self.changed:
            np.savez(self.cache_file, **self.cache)

    def load(self):
        raise NotImplementedError

    def encode(self, image, boxes) -> np.ndarray:
        raise NotImplementedError


class MarsEncoder(Encoder):
    dimension = 128

    def load(self):
        from .mars import MarsNet
        net = MarsNet()
        net.load_state_dict(self.torch.load(self.checkpoint, map_location="cpu", weights_only=False)["state_dict"])
        return net

    def encode(self, image, boxes):
        crops = np.asarray([mars_crop(image, b) for b in boxes], np.uint8)
        return self.net(self.torch.from_numpy(crops).to(self.device)).cpu().numpy()


class OsnetEncoder(Encoder):
    dimension = 512

    def load(self):
        net = load_osnet_architecture().osnet_ain_x1_0(num_classes=2510, loss="softmax", pretrained=False)
        state = self.torch.load(self.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        return net

    def encode(self, image, boxes):
        batch = np.stack([osnet_crop(image, b) for b in boxes])
        out = self.net(self.torch.from_numpy(batch).to(self.device)).float()
        return self.torch.nn.functional.normalize(out, dim=-1).cpu().numpy()


AUTHOR_CHECKPOINTS = {
    "mars": lambda: paths()["checkpoints"] / "mars-small128_torch.pt",
    "osnet_ain": lambda: author_code.weights("boosttrack")["checkpoint"],
}


def checkpoint(model: str, weights: str, plant: int, production: bool) -> Path:
    """The weight file for a model: author, or the fruit model that has not seen this plant."""
    if weights == "author":
        return AUTHOR_CHECKPOINTS[model]()
    if weights == "fruit":
        from ..training.folds import fruit_checkpoint
        return fruit_checkpoint(model, plant, production)
    raise ValueError(f"weights must be 'author' or 'fruit', not {weights!r}")


def make_encoder(model: str, weights: str, take_name: str, plant: int, production: bool, device: str) -> Encoder:
    cls = {"mars": MarsEncoder, "osnet_ain": OsnetEncoder}[model]
    return cls(checkpoint(model, weights, plant, production), take_name, device)
