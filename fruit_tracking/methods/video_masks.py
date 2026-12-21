"""Family F5: video object segmentation with memory (XMem, XMem++, Cutie, DEVA).

These networks propagate object masks from frame to frame using a memory of earlier frames. They were
trained for general video segmentation. Our adapter around them, identical for all four:

  1. propagate the known fruits into the new frame (a preview that does not change the memory),
  2. match each detection to a propagated mask by mask IoU ≥ `mask_iou` (Hungarian) -> keeps its identity,
  3. unmatched detections become new fruits ("births"),
  4. feed the frame to the memory with the detection masks as the correct answer for this frame.

DEVA has its own detection-integration step, so steps 1–4 are its native `incorporate_detection`.
Frames are resized so the shorter side is `shorter_side` pixels (author default 480).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .. import author_code
from ..config import paths
from ..matching import NewIdentities, labels_to_detections
from .base import Tracker, torch_device


def resize_for_network(image: np.ndarray, masks: list[np.ndarray], shorter_side: int):
    import cv2
    h, w = image.shape[:2]
    scale = shorter_side / min(h, w) if shorter_side else 1.0
    size = (round(w * scale), round(h * scale))
    rgb = cv2.resize(image[..., ::-1], size, interpolation=cv2.INTER_LINEAR).copy()
    small = [cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks]
    return rgb, small


def _group_safe_removal(self, max_size: int):
    """XMem's long-term memory clean-up, extended to several object groups.

    Upstream raises NotImplementedError when objects appear after the first frame (several groups), which is
    the normal case for us. Group g stores values for its most recent keys only, so the key survival mask is
    applied to that suffix of each group. With a single group this is exactly the upstream code.
    """
    import torch
    usage = self.get_usage().flatten()
    values, _ = torch.topk(usage, k=(self.size - max_size), largest=False, sorted=True)
    survived = usage > values[-1]
    n = self.size
    self.k = self.k[:, :, survived]
    self.s = self.s[:, :, survived] if self.s is not None else None
    self.e = self.e[:, :, survived] if self.e is not None else None
    for g in range(self.num_groups):
        keep = survived[n - self.v[g].shape[-1]:]
        if not bool(keep.any()):
            raise RuntimeError("Long-term memory clean-up would empty an object group")
        self.v[g] = self.v[g][:, :, keep]
    self.use_count = self.use_count[:, :, survived]
    self.life_count = self.life_count[:, :, survived]


class XMem(Tracker):
    """XMem (Cheng & Schwing 2022) and XMem++ (Bekuzarov et al. 2023, permanent memory for birth frames)."""
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take, plus_plus: bool = False):
        super().__init__(settings, take)
        import torch
        self.torch = torch
        self.plus_plus = plus_plus
        self.device = torch_device(take.device)
        author_code.source("xmempp" if plus_plus else "xmem")
        from inference.inference_core import InferenceCore
        from inference.kv_memory_store import KeyValueMemoryStore
        from model.network import XMem as Network
        KeyValueMemoryStore.remove_obsolete_features = _group_safe_removal
        s = self.settings
        self.config = {"key_dim": 64, "value_dim": 512, "hidden_dim": 64, "top_k": s["top_k"], "mem_every": s["mem_every"],
                       "deep_update_every": -1, "enable_long_term": True, "enable_long_term_count_usage": True,
                       "max_mid_term_frames": 10, "min_mid_term_frames": 5, "max_long_term_elements": 10000,
                       "num_prototypes": 128}
        checkpoint = author_code.weights("xmempp" if plus_plus else "xmem")["checkpoint"]
        network = Network(self.config, model_path=str(checkpoint), map_location="cpu").to(self.device).eval()
        self.core = InferenceCore(network, self.config)
        self.new = NewIdentities()
        self.record = {"config": self.config, "checkpoint": str(checkpoint),
                       "memory_cleanup": "upstream rule extended to several object groups"}

    def _normalise(self, rgb):
        torch = self.torch
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return ((tensor - mean) / std).to(self.device)

    def _preview(self, tensor) -> np.ndarray:
        """Propagate the memory into this frame without counting it as a memory access."""
        from util.tensor_util import pad_divide_by, unpad
        padded, pad = pad_divide_by(tensor, 16)
        key, _, selection, f16, f8, f4 = self.core.network.encode_key(padded[None], need_ek=True, need_sk=False)
        memory = self.core.memory
        stores = [getattr(memory, n) for n in ("work_mem", "temporary_work_mem", "permanent_work_mem", "long_mem") if hasattr(memory, n)]
        saved = [(store, [(n, getattr(store, n).clone()) for n in ("use_count", "life_count") if getattr(store, n, None) is not None])
                 for store in stores]
        try:
            readout = memory.match_memory(key, selection).unsqueeze(0)
            _, _, probability = self.core.network.segment((f16, f8, f4), readout, memory.get_hidden(), h_out=False, strip_bg=False)
            return unpad(probability[0], pad).argmax(0).cpu().numpy()
        finally:
            for store, counts in saved:
                for name, value in counts:
                    setattr(store, name, value)

    def update(self, frame, image, masks):
        torch = self.torch
        rgb, small = resize_for_network(image, masks, self.settings["shorter_side"])
        tensor = self._normalise(rgb)
        height, width = rgb.shape[:2]
        with torch.inference_mode():
            predicted = self._preview(tensor) if self.new.next > 1 else np.zeros((height, width), np.int64)
            assigned = labels_to_detections(small, predicted, self.settings["mask_iou"])
            assigned, births = self.new.fill(assigned, len(small))
            if self.new.next > 1:
                labels = list(range(1, self.new.next))
                self.core.set_all_labels(labels)
                prompt = torch.zeros((len(labels), height, width), device=self.device)
                for j, mask in enumerate(small):
                    prompt[int(assigned[j]) - 1] = torch.from_numpy(mask).to(self.device)
                extra = {"manually_curated_masks": bool(births)} if self.plus_plus else {}
                # A frame without detections is propagated without a prompt.
                self.core.step(tensor, mask=prompt if small else None,
                               valid_labels=[int(v) for v in assigned.values()] if small else None, **extra)
        return assigned


class Cutie(Tracker):
    """Cutie (Cheng et al. 2024): object-level memory reading."""
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        import torch
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf, open_dict
        self.torch = torch
        self.device = torch_device(take.device)
        source = author_code.source("cutie")
        from cutie.inference.inference_core import InferenceCore
        from cutie.model.cutie import CUTIE
        with initialize_config_dir(version_base="1.3.2", config_dir=str(source / "cutie/config")):
            config = compose(config_name="eval_config")
        with open_dict(config):
            config.use_long_term = True
            config.mem_every = self.settings["mem_every"]
            config.top_k = self.settings["top_k"]
            config.chunk_size = 1
            config.max_internal_size = -1          # we resize ourselves to `shorter_side`
        weights = _checked_checkpoint("cutie-base-mega.pth")
        network = CUTIE(config).to(self.device).eval()
        network.load_weights(torch.load(weights, map_location="cpu", weights_only=True))
        self.core = InferenceCore(network, config)
        self.new = NewIdentities()
        self.record = {"config": OmegaConf.to_container(config, resolve=True), "checkpoint": str(weights)}

    def update(self, frame, image, masks):
        torch = self.torch
        from cutie.utils.tensor_utils import pad_divide_by, unpad
        import cv2
        h, w = image.shape[:2]
        side = self.settings["shorter_side"]
        tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float() / 255
        if side and min(h, w) > side:     # Cutie normalises internally; resize exactly like its own core
            size = (int(h / min(h, w) * side), int(w / min(h, w) * side))
            tensor = torch.nn.functional.interpolate(tensor[None], size=size, mode="bilinear", align_corners=False)[0]
        height, width = tensor.shape[-2:]
        small = [cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks]
        with torch.inference_mode():
            predicted = np.zeros((height, width), np.int64)
            if self.core.object_manager.num_obj:
                padded, pad = pad_divide_by(tensor.to(self.device), 16)
                index = self.core.curr_ti + 1
                features, pixels = self.core.image_feature_store.get_features(index, padded.unsqueeze(0))
                key, _, selection = self.core.image_feature_store.get_key(index, padded.unsqueeze(0))
                probability = self.core._segment(key, selection, pixels, features, update_sensory=False)
                predicted = self.core.output_prob_to_mask(unpad(probability, pad)).cpu().numpy()
            assigned = labels_to_detections(small, predicted, self.settings["mask_iou"])
            assigned, _ = self.new.fill(assigned, len(small))
            labels = predicted.copy()
            for j, mask in enumerate(small):
                labels[mask] = int(assigned[j])
            objects = sorted(set(self.core.object_manager.all_obj_ids) | {int(v) for v in assigned.values()})
            if objects:
                self.core.step(tensor.to(self.device), torch.from_numpy(labels).to(self.device), objects=objects)
        return assigned


class Deva(Tracker):
    """DEVA (Cheng et al. 2023): decoupled propagation with its own detection integration."""
    needs_image = True
    needs_masks = True

    def __init__(self, settings, take):
        super().__init__(settings, take)
        import torch
        self.torch = torch
        self.device = torch_device(take.device)
        author_code.source("deva")
        from deva.inference.inference_core import DEVAInferenceCore
        from deva.model.network import DEVA as Network
        s = self.settings
        self.config = {"key_dim": 64, "value_dim": 512, "pix_feat_dim": 512, "enable_long_term": True,
                       "enable_long_term_count_usage": True, "max_mid_term_frames": 10, "min_mid_term_frames": 5,
                       "max_long_term_elements": 10000, "num_prototypes": 128, "top_k": 30, "mem_every": s["mem_every"],
                       "chunk_size": 1, "max_missed_detection_count": s["max_missed_detection_count"], "max_num_objects": -1}
        weights = _checked_checkpoint("DEVA-propagation.pth")
        network = Network(self.config).to(self.device).eval()
        network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.core = DEVAInferenceCore(network, self.config)
        self.core.enabled_long_id()
        self.record = {"config": self.config, "checkpoint": str(weights)}

    def update(self, frame, image, masks):
        torch = self.torch
        import cv2
        from deva.dataset.utils import im_normalization
        from deva.inference.object_info import ObjectInfo
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import resize
        tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float() / 255
        tensor = im_normalization(tensor)                     # as the author's video reader
        if self.settings["shorter_side"]:
            tensor = resize(tensor, self.settings["shorter_side"], interpolation=InterpolationMode.BILINEAR, antialias=True)
        height, width = tensor.shape[-2:]
        small = [cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks]
        with torch.inference_mode():
            labels = np.zeros((height, width), np.int64)
            for i, mask in enumerate(small, 1):
                labels[mask] = i
            info = [ObjectInfo(i + 1, category_id=1, isthing=True, score=o["score"]) for i, o in enumerate(frame["observations"])]
            if not info and self.core.object_manager.num_obj == 0:
                return {}
            probability = self.core.incorporate_detection(tensor.to(self.device), torch.from_numpy(labels).to(self.device), info)
            result = self.core.object_manager.tmp_to_obj_cls(probability.argmax(0)).cpu().numpy()
        return labels_to_detections(small, result, self.settings["mask_iou"])


def _checked_checkpoint(name: str):
    """A checkpoint from the shared folder, verified against the library's recorded SHA-256."""
    path = paths()["checkpoints"] / name
    manifest = json.loads((paths()["checkpoints"].parent.parent / "checkpoints.json").read_text())
    expected = next(x for x in manifest if x["name"] == name)["sha256"]
    if author_code.sha256(path) != expected:
        raise ValueError(f"Checkpoint changed: {path}")
    return path
