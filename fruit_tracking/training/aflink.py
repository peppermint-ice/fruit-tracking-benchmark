"""Fine-tune the AFLink tracklet linker on fruit pseudo-tracklets.

AFLink decides whether two tracklets (positions and times only, no image) are the same object. The author
model learned pedestrian motion. Training keeps the author's pair construction, loss, optimiser and schedule,
starting from the author weights, and adds one real negative per sample: the first part of tracklet A joined
with the rest of a different fruit B that was visible in the same frame as A (so certainly different) and that
starts within the linker's own gates (0–30 frames, 75 px) after A ends.

Validation: macro F1 on the validation plants' tracklets, plus how often real negatives are rejected.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

import numpy as np

from .. import author_code
from ..config import read_config, work_dir
from .folds import MODEL_FILES, model_dir, split


def load_tracklets(plants: list[int]) -> dict[tuple, np.ndarray]:
    """{(take, pid): rows [frame, x, y, w, h] sorted by frame} for takes of the given plants."""
    chosen, result = set(plants), {}
    for file in sorted((work_dir("training", "data") / "tracklets").glob("p*.txt")):
        if int(file.stem[1:4]) not in chosen or file.stat().st_size == 0:
            continue
        rows = np.loadtxt(file, delimiter=",", ndmin=2)
        for pid in np.unique(rows[:, 1]):
            t = rows[rows[:, 1] == pid]
            result[(file.stem, int(pid))] = t[np.argsort(t[:, 0])][:, [0, 2, 3, 4, 5]]
    return result


def make_dataset(link_data_class, tracks, training: bool, min_length: int, seed: int = 0):
    import torch

    class FruitLinkData(torch.utils.data.Dataset):
        def __init__(self):
            self.author = link_data_class("", "")
            self.author.minLen = min_length
            self.tracks = {k: v for k, v in tracks.items() if len(v) >= min_length}
            self.keys = list(self.tracks)
            self.rng = random.Random(seed)
            self.frames = {k: set(v[:, 0].astype(int)) for k, v in tracks.items()}
            self.by_take = defaultdict(list)
            for k in self.tracks:
                self.by_take[k[0]].append(k)

        def __len__(self):
            return len(self.keys)

        def real_negative(self, key, cut_frame, end_xy):
            candidates = []
            for other in self.by_take[key[0]]:
                if other == key or not (self.frames[other] & self.frames[key]):
                    continue
                t = self.tracks[other]
                after = t[(t[:, 0] > cut_frame) & (t[:, 0] <= cut_frame + 30)]
                if len(after) >= 3 and np.hypot(*(after[0, 1:3] + after[0, 3:5] / 2 - end_xy)) <= 75:
                    candidates.append(t[t[:, 0] > cut_frame])
            return self.rng.choice(candidates) if candidates else None

        def __getitem__(self, item):
            rng = self.rng if training else random.Random(item)
            info = self.tracks[self.keys[item]]
            n, m = len(info), min_length
            # Author pair construction: cut the tracklet, then make one positive and three synthetic negatives.
            cut = rng.randint(m // 3, n - m // 3) if training else n // 2
            i1 = max(1, cut + (int(rng.normalvariate(-5, 3)) if training else 0))
            i2 = min(n - 1, max(i1, cut + (int(rng.normalvariate(5, 3)) if training else 0)))
            first, second = info[:i1], info[i2:] if i2 < n else info[-1:]
            shifted_time = second.copy()
            shifted_time[:, 0] += (-1) ** rng.randint(1, 2) * rng.randint(30, 100)
            shifted_space = second.copy()
            shifted_space[:, 1] += (-1) ** rng.randint(1, 2) * rng.randint(100, 500)
            shifted_space[:, 2] += (-1) ** rng.randint(1, 2) * rng.randint(100, 500)
            real = self.real_negative(self.keys[item], first[-1, 0], first[-1, 1:3] + first[-1, 3:5] / 2)
            t = self.author.transform
            return (t(first, second), t(second, first), t(first, shifted_time), t(first, shifted_space),
                    t(first, real if real is not None else shifted_space), (1, 0, 0, 0, 0))

    return FruitLinkData()


def train(fold: int | None, device: str = "cuda", log=print) -> dict:
    import torch
    from sklearn.metrics import f1_score
    settings = read_config("training.yaml")["aflink"]
    author_code.source("aflink")
    from AFLink.dataset import LinkData
    from AFLink.model import PostLinker, TemporalBlock
    # The author's batch-norm writes slices in place, which current PyTorch autograd rejects during training.
    # The same computation done out of place gives identical outputs; inference code is untouched.
    TemporalBlock.bn = lambda self, x: torch.stack(
        (self.bnf(x[:, :, :, 0]), self.bnx(x[:, :, :, 1]), self.bny(x[:, :, :, 2])), dim=3)

    plants = split(fold)
    train_set = make_dataset(LinkData, load_tracklets(plants["train"]), True, settings["min_tracklet_length"])
    val_set = make_dataset(LinkData, load_tracklets(plants["validation"]), False, settings["min_tracklet_length"])
    model = PostLinker()
    model.load_state_dict(torch.load(author_code.weights("aflink")["checkpoint"], map_location="cpu", weights_only=True))
    model.to(device)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=settings["batch_size"], shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=32, shuffle=False)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=settings["epochs"], eta_min=1e-5)
    loss_function = torch.nn.CrossEntropyLoss()

    def stack(batch):
        *pairs, labels = batch
        return (torch.cat([p[0] for p in pairs]).to(device), torch.cat([p[1] for p in pairs]).to(device),
                torch.cat(labels).to(device))

    @torch.no_grad()
    def evaluate():
        model.eval()
        truth, predicted = [], []
        for batch in val_loader:
            x1, x2, y = stack(batch)
            truth += y.tolist()
            predicted += model(x1, x2).argmax(1).tolist()
        model.train()
        truth, predicted = np.array(truth), np.array(predicted)
        return {"macro_f1": float(f1_score(truth, predicted, average="macro")),
                "positive_recall": float((predicted[truth == 1] == 1).mean())}

    history = [{"epoch": 0, **evaluate()}]
    best, best_state = history[0]["macro_f1"], None
    log(f"AFLink fold {fold}: author weights {best:.3f}")
    model.train()
    for epoch in range(1, settings["epochs"] + 1):
        total = 0.0
        for batch in train_loader:
            x1, x2, y = stack(batch)
            loss = loss_function(model(x1, x2), y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss)
        schedule.step()
        h = {"epoch": epoch, "loss": total / max(1, len(train_loader)), **evaluate()}
        history.append(h)
        log(f"AFLink fold {fold} epoch {epoch}: {h}")
        if h["macro_f1"] > best:
            best, best_state = h["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    passed = best_state is not None
    folder = model_dir(fold)
    if passed:
        torch.save(best_state, folder / MODEL_FILES["aflink"])
    else:
        log(f"AFLink fold {fold}: training did NOT beat the author weights; no fruit checkpoint written")
    summary = {"fold": fold, "plants": plants, "passed": passed, "best_macro_f1": best,
               "author_macro_f1": history[0]["macro_f1"], "train_tracklets": len(train_set),
               "validation_tracklets": len(val_set), "history": history}
    (folder / "aflink_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
