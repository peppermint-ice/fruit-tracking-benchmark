"""Which fingerprint tells tomatoes apart best? Offline matching test, no tracking.

For two frames `gap` apart in one take, every fruit seen in both is matched by the Hungarian method on a cost, and
the share matched to its own pseudo-identity (Cutie x Ultrack agreement) is the accuracy. Evaluated on the
held-out plants of each of the 4 plant folds, with that fold's fruit-trained models (never trained or selected on
those plants), so all 24 plants are covered once.

    python scripts/compare_embedders.py [--dino dinov2_vits14 dinov2_vitb14] [--gaps 10 20 40] [--pairs 500]

Writes work/training/embedder_comparison.json and prints a table.
"""
import argparse
import json
import random
import time
from collections import defaultdict

import numpy as np

import _setup  # noqa: F401
from fruit_tracking.config import work_dir
from fruit_tracking.data import Take, TakeId
from fruit_tracking.models.encoders import mars_crop, osnet_crop
from fruit_tracking.training.appearance import load_network
from fruit_tracking.training.dataset import Crops
from fruit_tracking.training.folds import MODEL_FILES, groups, model_dir

parser = argparse.ArgumentParser()
parser.add_argument("--dino", nargs="*", default=["dinov2_vits14", "dinov2_vitb14"],
                    help="torch.hub names (facebookresearch/dinov2) or Hugging Face ids (facebook/dinov3-...)")
parser.add_argument("--gaps", nargs="+", type=int, default=[10, 20, 40])
parser.add_argument("--pairs", type=int, default=500, help="frame pairs per gap and fold")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

import torch  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

device = torch.device(args.device)
crops = Crops()
rows = crops.rows


def normalise(x):
    return torch.nn.functional.normalize(torch.as_tensor(x).float(), dim=-1).cpu().numpy()


# ------------------------------------------------------------------ masks of the crops (context-crop coordinates)
def crop_masks(indices):
    """Boolean mask of each crop's own detection, cut to the stored context crop."""
    by_take = defaultdict(list)
    for i in indices:
        r = rows[i]
        by_take[(r["plant"], r["view"], r["take"], r["file"].split(":")[0])].append(i)
    out = {}
    for (plant, view, take, archive), items in by_take.items():
        name = archive.split("/")[-1].removesuffix(".zip")
        with Take(TakeId.parse(name)) as t:
            frames = {f["frame"]: f for f in t.frames}
            by_frame = defaultdict(list)
            for i in items:
                by_frame[rows[i]["frame"]].append(i)
            for frame_no, its in by_frame.items():
                masks = t.masks(frames[frame_no])
                for i in its:
                    r = rows[i]
                    h, w = crops.image(i).shape[:2]
                    left, top = int(round(r["x1"] - r["cx1"])), int(round(r["y1"] - r["cy1"]))
                    out[i] = masks[r["det"]][top:top + h, left:left + w]
    return out


# ------------------------------------------------------------------ fingerprints
def tracker_features(model, weights, fold, indices):
    net, saved = load_network(model)
    if weights == "fruit":
        state = torch.load(model_dir(fold) / MODEL_FILES[model], map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        saved.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    net = net.to(device).eval()
    feats = []
    with torch.inference_mode():
        for s in range(0, len(indices), 256):
            batch = []
            for i in indices[s:s + 256]:
                r = rows[i]
                box = (r["cx1"], r["cy1"], r["cx2"], r["cy2"])
                batch.append(mars_crop(crops.image(i), box) if model == "mars" else osnet_crop(crops.image(i), box))
            feats.append(net(torch.from_numpy(np.stack(batch)).to(device)).float().cpu())
    return normalise(torch.cat(feats))


MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def load_dino(name):
    if name.startswith("facebook/"):
        from transformers import AutoModel
        model = AutoModel.from_pretrained(name).to(device).eval()
        patch = model.config.patch_size
        registers = getattr(model.config, "num_register_tokens", 0)

        def run(x):
            hidden = model(pixel_values=x).last_hidden_state
            return hidden[:, 0], hidden[:, 1 + registers:]
        return run, patch
    model = torch.hub.load("facebookresearch/dinov2", name).to(device).eval()

    def run(x):
        out = model.forward_features(x)
        return out["x_norm_clstoken"], out["x_norm_patchtokens"]
    return run, 14


def dino_features(name, indices, masks, size=224):
    """Three fingerprints per crop: box crop (CLS), context crop (CLS), context crop pooled over the fruit mask."""
    import cv2
    run, patch = load_dino(name)
    grid = size // patch
    side = grid * patch
    box_f, ctx_f, mask_f = [], [], []

    def tensor(images):
        x = np.stack([(cv2.resize(im[:, :, ::-1], (side, side), interpolation=cv2.INTER_AREA) / 255.0 - MEAN) / STD
                      for im in images]).transpose(0, 3, 1, 2)
        return torch.from_numpy(x).float().to(device)

    with torch.inference_mode():
        for s in range(0, len(indices), 128):
            idx = indices[s:s + 128]
            images = [crops.image(i) for i in idx]
            boxes = []
            for i, im in zip(idx, images):
                r = rows[i]
                x1, y1 = max(0, int(r["cx1"])), max(0, int(r["cy1"]))
                x2, y2 = min(im.shape[1], int(np.ceil(r["cx2"]))), min(im.shape[0], int(np.ceil(r["cy2"])))
                boxes.append(im[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)])
            box_f.append(run(tensor(boxes))[0].float().cpu())
            cls, tokens = run(tensor(images))
            ctx_f.append(cls.float().cpu())
            weights = []
            for i, im in zip(idx, images):
                m = masks.get(i)
                if m is None or not m.any():          # fall back to the box when the mask is missing
                    m = np.zeros(im.shape[:2], bool)
                    r = rows[i]
                    m[int(r["cy1"]):int(np.ceil(r["cy2"])), int(r["cx1"]):int(np.ceil(r["cx2"]))] = True
                small = cv2.resize(m.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA).reshape(-1)
                weights.append(small / max(small.sum(), 1e-6))
            w = torch.from_numpy(np.stack(weights)).float().to(device)
            mask_f.append(torch.einsum("bp,bpd->bd", w, tokens.float()).cpu())
    return {"box": normalise(torch.cat(box_f)), "context": normalise(torch.cat(ctx_f)),
            "context, mask-pooled": normalise(torch.cat(mask_f))}


# ------------------------------------------------------------------ matching test
def frame_pairs(indices, gap, limit, seed):
    by_take = defaultdict(lambda: defaultdict(list))
    for i in indices:
        r = rows[i]
        by_take[(r["plant"], r["view"], r["take"])][r["seq"]].append(i)
    pairs = []
    for frames in by_take.values():
        for s, a in frames.items():
            b = frames.get(s + gap)
            if b and len({rows[i]["pid"] for i in a} & {rows[i]["pid"] for i in b}) >= 2:
                pairs.append((a, b))
    random.Random(seed).shuffle(pairs)
    return pairs[:limit]


def centre(i):
    r = rows[i]
    return np.array([(r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2])


def accuracy(pairs, cost_of):
    correct = total = 0
    for a, b in pairs:
        common = {rows[i]["pid"] for i in a} & {rows[i]["pid"] for i in b}
        rr, cc = linear_sum_assignment(cost_of(a, b))
        for x, y in zip(rr, cc):
            if rows[a[x]]["pid"] in common:
                total += 1
                correct += rows[a[x]]["pid"] == rows[b[y]]["pid"]
    return correct, total


def position_cost(a, b):
    return np.linalg.norm(np.stack([centre(i) for i in a])[:, None] - np.stack([centre(j) for j in b])[None], axis=-1)


def appearance_cost(feat, where):
    def cost(a, b):
        return 1 - feat[[where[i] for i in a]] @ feat[[where[j] for j in b]].T
    return cost


def combined_cost(feat, where):
    """Equal weight of appearance and position, each divided by its median in the pair (nothing tuned)."""
    app = appearance_cost(feat, where)

    def cost(a, b):
        c1, c2 = app(a, b), position_cost(a, b)
        return c1 / max(np.median(c1), 1e-6) + c2 / max(np.median(c2), 1e-6)
    return cost


results = defaultdict(lambda: defaultdict(lambda: [0, 0]))
timing = {}
for fold, plants in enumerate(groups()):
    indices = crops.of_plants(plants)
    pairs = {g: frame_pairs(indices, g, args.pairs, seed=fold * 100 + g) for g in args.gaps}
    used = sorted({i for g in args.gaps for a, b in pairs[g] for i in (*a, *b)})
    where = {i: k for k, i in enumerate(used)}
    print(f"fold {fold}: held-out plants {plants}, {len(used)} crops, pairs " +
          ", ".join(f"gap {g}: {len(pairs[g])}" for g in args.gaps), flush=True)
    fingerprints = {}
    for model in ("mars", "osnet_ain"):
        for weights in ("author", "fruit"):
            t = time.time()
            fingerprints[f"{model} {weights} (box)"] = tracker_features(model, weights, fold, used)
            timing[f"{model} {weights}"] = timing.get(f"{model} {weights}", 0) + time.time() - t
    masks = crop_masks(used) if args.dino else {}
    for name in args.dino:
        t = time.time()
        for kind, feat in dino_features(name, used, masks).items():
            fingerprints[f"{name.split('/')[-1]} ({kind})"] = feat
        timing[name] = timing.get(name, 0) + time.time() - t
    for g in args.gaps:
        c, n = accuracy(pairs[g], position_cost)
        results["position only"][g][0] += c
        results["position only"][g][1] += n
        for label, feat in fingerprints.items():
            for name, cost in ((label, appearance_cost(feat, where)), (label + " + position", combined_cost(feat, where))):
                c, n = accuracy(pairs[g], cost)
                results[name][g][0] += c
                results[name][g][1] += n
    torch.cuda.empty_cache()

table = {name: {f"gap{g}": {"accuracy": c / max(n, 1), "fruits": n} for g, (c, n) in sorted(by_gap.items())}
         for name, by_gap in results.items()}
out = work_dir("training") / "embedder_comparison.json"
out.write_text(json.dumps({"gaps": args.gaps, "pairs_per_gap_and_fold": args.pairs, "seconds": timing,
                           "evaluation": "held-out plants of each fold, that fold's fruit models", "results": table}, indent=1))
width = max(map(len, table))
print("\n" + "fingerprint".ljust(width) + "".join(f"  gap {g:>3}" for g in args.gaps) + "   (share of fruits matched correctly)")
for name in sorted(table, key=lambda k: -np.mean([table[k][f"gap{g}"]["accuracy"] for g in args.gaps])):
    print(name.ljust(width) + "".join(f"  {table[name][f'gap{g}']['accuracy']:7.3f}" for g in args.gaps))
print("fruits per gap:", {g: table["position only"][f"gap{g}"]["fruits"] for g in args.gaps})
print(f"written to {out}")
