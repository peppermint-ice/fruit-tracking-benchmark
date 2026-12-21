"""Fine-tune MARS-small128 and OSNet-AIN on fruit pseudo-identities (contrastive InfoNCE).

The network and its inference preprocessing stay exactly as the trackers use them (models/encoders.py);
only the weights change, so a tracker switches between author and fruit weights with one setting.

Batch: a few frames; in each frame several fruits (anchors), each paired with the same fruit in another frame
(positive). The other positives in the batch act as negatives, but only where they are known to be a different
fruit: another fruit seen in the anchor's own frame, or a fruit of another plant. Fruits of the same plant in
other frames are masked out (they might be the same fruit under a different pseudo-identity).

Validation: frame-to-frame fruit matching accuracy (Hungarian on cosine similarity) at gaps of 20, 60 and
150 frames on the validation plants. The checkpoint with the best mean accuracy is kept. It must beat the
author weights and a randomly initialised network of the same architecture; otherwise that is reported and
the fold falls back to author weights (never silently).
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict

import numpy as np

from ..config import read_config
from ..models.encoders import AUTHOR_CHECKPOINTS, load_osnet_architecture, mars_crop, osnet_crop
from .dataset import Crops
from .folds import MODEL_FILES, model_dir, split


def load_network(model: str, random_init: bool = False):
    """(network returning features, module whose state_dict is saved)."""
    import torch
    if model == "mars":
        from ..models.mars import MarsNet
        net = MarsNet(dropout=0.1)
        if not random_init:
            net.load_state_dict(torch.load(AUTHOR_CHECKPOINTS["mars"](), map_location="cpu", weights_only=False)["state_dict"])
        return net, net
    net = load_osnet_architecture().osnet_ain_x1_0(num_classes=2510, loss="softmax", pretrained=False)
    if not random_init:
        state = torch.load(AUTHOR_CHECKPOINTS["osnet_ain"](), map_location="cpu", weights_only=False)["state_dict"]
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})

    class Features(torch.nn.Module):
        """OSNet returns class logits in training mode; this is the feature path used at inference."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            v = self.inner.global_avgpool(self.inner.featuremaps(x)).flatten(1)
            return self.inner.fc(v) if self.inner.fc is not None else v

    return Features(net), net


def _jitter(box, rng, amount=0.08):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2 + rng.uniform(-amount, amount) * w
    cy = (y1 + y2) / 2 + rng.uniform(-amount, amount) * h
    s = 1 + rng.uniform(-amount, amount)
    return cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2


class Batcher:
    """Turns crop indices into a network input batch with the tracker's exact preprocessing."""

    def __init__(self, model: str, crops: Crops, device):
        self.model, self.crops, self.device = model, crops, device

    def __call__(self, net, indices, rng=None):
        import torch
        out = []
        for i in indices:
            r = self.crops.rows[i]
            image = self.crops.image(i)
            box = (r["cx1"], r["cy1"], r["cx2"], r["cy2"])
            if rng is not None:                          # augmentation: box jitter, brightness, mirror
                box = _jitter(box, rng)
                image = np.clip(image.astype(np.float32) * (1 + rng.uniform(-0.15, 0.15)) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
                if rng.random() < 0.5:
                    image = image[:, ::-1].copy()
                    w = image.shape[1]
                    box = (w - box[2], box[1], w - box[0], box[3])
            out.append(mars_crop(image, box) if self.model == "mars" else osnet_crop(image, box))
        x = torch.from_numpy(np.stack(out)).to(self.device)
        return torch.nn.functional.normalize(net(x).float(), dim=-1)


class FrameSampler:
    def __init__(self, crops: Crops, indices: list[int], seed: int):
        self.crops, self.rng = crops, random.Random(seed)
        self.by_frame, self.by_pid = defaultdict(list), defaultdict(list)
        for i in indices:
            r = crops.rows[i]
            self.by_frame[(r["plant"], r["view"], r["take"], r["seq"])].append(i)
            self.by_pid[r["pid"]].append(i)
        self.frames = [k for k, v in self.by_frame.items() if sum(len(self.by_pid[crops.rows[i]["pid"]]) > 1 for i in v) >= 2]

    def batch(self, frames: int, per_frame: int):
        anchors, positives = [], []
        for key in self.rng.sample(self.frames, min(frames, len(self.frames))):
            items = [i for i in self.by_frame[key] if len(self.by_pid[self.crops.rows[i]["pid"]]) > 1]
            self.rng.shuffle(items)
            for i in items[:per_frame]:
                others = [j for j in self.by_pid[self.crops.rows[i]["pid"]] if self.crops.rows[j]["seq"] != self.crops.rows[i]["seq"]]
                if others:
                    anchors.append(i)
                    positives.append(self.rng.choice(others))
        return anchors, positives


def negative_mask(crops: Crops, anchors, positives):
    """valid[i, j]: positive j may be compared with anchor i (it is i's positive, or certainly another fruit)."""
    import torch
    a = [crops.rows[i] for i in anchors]
    p = [crops.rows[j] for j in positives]
    valid = np.zeros((len(a), len(a)), bool)
    for i in range(len(a)):
        for j in range(len(a)):
            same_frame = (a[i]["plant"], a[i]["view"], a[i]["take"], a[i]["seq"]) == (a[j]["plant"], a[j]["view"], a[j]["take"], a[j]["seq"])
            valid[i, j] = i == j or (a[i]["pid"] != p[j]["pid"] and (a[i]["plant"] != p[j]["plant"] or same_frame))
    return torch.from_numpy(valid)


def info_nce(fa, fp, valid, temperature):
    import torch
    import torch.nn.functional as F
    target = torch.arange(len(fa), device=fa.device)
    forward = (fa @ fp.T / temperature).masked_fill(~valid.to(fa.device), -1e4)
    backward = (fp @ fa.T / temperature).masked_fill(~valid.T.to(fa.device), -1e4)
    return (F.cross_entropy(forward, target) + F.cross_entropy(backward, target)) / 2


def matching_accuracy(net, batcher: Batcher, indices, gaps, max_pairs=300, seed=1) -> dict:
    """Share of fruits matched correctly between two frames `gap` apart (same take), Hungarian on cosine."""
    import torch
    from scipy.optimize import linear_sum_assignment
    crops, rng = batcher.crops, random.Random(seed)
    by_take = defaultdict(lambda: defaultdict(list))
    for i in indices:
        r = crops.rows[i]
        by_take[(r["plant"], r["view"], r["take"])][r["seq"]].append(i)
    net.eval()
    result = {}
    with torch.no_grad():
        for gap in gaps:
            pairs = [(f[s], f[s + gap]) for f in by_take.values() for s in f if s + gap in f]
            rng.shuffle(pairs)
            correct = total = 0
            for a, b in pairs[:max_pairs]:
                common = {crops.rows[i]["pid"] for i in a} & {crops.rows[i]["pid"] for i in b}
                if len(common) < 2:
                    continue
                rows, cols = linear_sum_assignment(-(batcher(net, a) @ batcher(net, b).T).cpu().numpy())
                for x, y in zip(rows, cols):
                    if crops.rows[a[x]]["pid"] in common:
                        total += 1
                        correct += crops.rows[a[x]]["pid"] == crops.rows[b[y]]["pid"]
            result[f"gap{gap}"] = correct / max(total, 1)
            result[f"gap{gap}_pairs"] = total
    net.train()
    return result


def train(model: str, fold: int | None, learning_rate: float, device: str = "cuda", log=print) -> dict:
    """Train one model for one fold; writes the checkpoint (if it passes) and a summary JSON."""
    import torch
    settings = read_config("training.yaml")["appearance"]
    plants = split(fold)
    crops = Crops()
    train_idx, val_idx = crops.of_plants(plants["train"]), crops.of_plants(plants["validation"])
    seed = 0
    torch.manual_seed(seed)
    rng = random.Random(seed)
    batcher = Batcher(model, crops, torch.device(device))
    gaps = settings["validation_gaps"]
    score = lambda h: float(np.mean([h[f"gap{g}"] for g in gaps]))

    floor_net, _ = load_network(model, random_init=True)
    floor = matching_accuracy(floor_net.to(device), batcher, val_idx, gaps)
    del floor_net
    net, saved_module = load_network(model)
    net = net.to(device).train()
    author = matching_accuracy(net, batcher, val_idx, gaps)
    log(f"{model} fold {fold}: random {score(floor):.3f}, author {score(author):.3f}")

    per_frame = settings["osnet_fruits_per_frame"] if model == "osnet_ain" else settings["fruits_per_frame"]
    amp = settings["mixed_precision"][model] and device == "cuda"
    optimiser = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=learning_rate, total_steps=settings["steps"], pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = FrameSampler(crops, train_idx, seed)
    best, best_step, history, started = score(author), 0, [{"step": 0, **author}], time.time()
    best_state = None
    for step in range(1, settings["steps"] + 1):
        anchors, positives = sampler.batch(settings["frames_per_batch"], per_frame)
        if len(anchors) < 4:
            continue
        with torch.autocast("cuda", enabled=amp):
            loss = info_nce(batcher(net, anchors, rng), batcher(net, positives, rng),
                            negative_mask(crops, anchors, positives), settings["temperature"])
        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        if step % settings["evaluate_every"] == 0 or step == settings["steps"]:
            h = {"step": step, "loss": float(loss), **matching_accuracy(net, batcher, val_idx, gaps)}
            history.append(h)
            log(f"{model} fold {fold} step {step}: loss {float(loss):.3f}, validation {score(h):.3f} ({time.time() - started:.0f} s)")
            if score(h) > best:
                best, best_step = score(h), step
                best_state = {k: v.detach().cpu().clone() for k, v in saved_module.state_dict().items()}

    passed = best_state is not None and best > score(floor)
    folder = model_dir(fold)
    summary = {"model": model, "fold": fold, "plants": plants, "learning_rate": learning_rate, "passed": passed,
               "best_step": best_step, "best": best, "author": score(author), "random_init": score(floor),
               "random_init_detail": floor, "history": history, "amp": amp}
    if passed:
        torch.save({"state_dict": best_state, "fruit_training": {k: v for k, v in summary.items() if k != "history"}},
                   folder / f"{model}_lr{learning_rate:g}.candidate")
    else:
        log(f"{model} fold {fold}: fruit training did NOT beat author and random weights; no fruit checkpoint written")
    (folder / f"{model}_summary_lr{learning_rate:g}.json").write_text(json.dumps(summary, indent=1))
    return summary


def choose(model: str, fold: int | None, learning_rate: float) -> bool:
    """Make the candidate trained with `learning_rate` the fold's fruit model. False if it did not pass."""
    import shutil
    folder = model_dir(fold)
    candidate = folder / f"{model}_lr{learning_rate:g}.candidate"
    if not candidate.exists():
        return False
    shutil.copyfile(candidate, folder / MODEL_FILES[model])
    return True


def best_learning_rate(model: str) -> float:
    """The learning rate with the best validation score on fold 0 (chosen once, used for every fold)."""
    folder = model_dir(0)
    summaries = [json.loads(p.read_text()) for p in folder.glob(f"{model}_summary_lr*.json")]
    if not summaries:
        raise FileNotFoundError(f"No fold-0 trainings of {model}: train the learning-rate candidates first")
    return max(summaries, key=lambda s: s["best"])["learning_rate"]
