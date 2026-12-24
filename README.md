# Fruit tracking benchmark

Which tracker keeps the identity of each tomato correctly while a rod moves the canopy?

We film a plant from fixed views while a person pushes leaves aside with a rod. A YOLO model detects the
fruits in every frame; we keep the red (ripe) ones, the fruits that can be harvested. The detections are good; the hard part is **identity**: knowing that a fruit in
frame 30 is the same fruit as in frame 12, after it was hidden for a while or jumped 100 px when the rod
hit its branch. Wrong identities make wrong labels for the movement-selection model built on top (part 2
of the project).

This repository takes **24 published tracking methods**, gives each the **same frozen detections**, gets
the best out of each one, and measures which keeps fruit identities best on plants it was never tuned on.

## Data

| | |
|---|---|
| Plants / views / takes | 24 / 193 / 1,107 |
| Frames | 41,960 RGB, 720 × 1280, 5–9 fps (median 6.6), irregular |
| Detections | ripe fruits only: YOLO detections (score ≥ 0.25, with masks) whose mask has a coherent ripe patch: red or red in shade; on the yellow-fruited plants P008 and P021, ripe yellow |
| Reference tracks | 50 takes (2,048 frames) where a person reviewed every fruit identity |

What makes it hard, measured on the first reviewed takes: a fruit disappears for 2 frames (median),
5 (90th percentile) or up to 19, then comes back; the rod moves fruits 40–128 px between consecutive
frames while fruit boxes are only 15–30 px, so boxes before and after a jump never overlap.

## The 24 methods

Six families (details, papers and weights: `config/methods.yaml`):

| Family | Idea | Methods |
|---|---|---|
| F1 motion + overlap | predict where each box goes, match by overlap | SORT, OC-SORT, SFSORT, ByteTrack, BoT-SORT, BoostTrack, BoostTrack++ |
| F2 + appearance | add a learned look-alike feature | DeepSORT, StrongSORT, BoostTrack re-ID, BoostTrack++ re-ID, CropTrack |
| F3 configuration | match the whole layout of fruits | NeSTCount, BCPD, DET |
| F4 global | decide over the whole take, not frame by frame | AFLink, Ultrack |
| F5 mask memory | video segmentation with a memory of earlier frames | XMem, XMem++, Cutie, DEVA |
| F6 points | track points on each fruit | Lucas–Kanade, CoTracker3, TAPNext++ |

## The plan in seven steps

| Step | What | Where it runs | Code |
|---|---|---|---|
| 0 | Freeze the input of every take (frames, detections, masks) | local | `scripts/00_prepare_inputs.py` |
| 1 | Audit: is every method used as its authors intended? | reading code | [AUDIT.md](AUDIT.md) |
| 2 | 50 reference takes: choose, pre-fill with 3 trackers, a person corrects | Colab + local + review | `scripts/02_reference_takes.py` |
| 3 | Retrain the 3 person-trained networks (MARS, OSNet-AIN, AFLink) on fruit, without plant leakage | Colab | `scripts/03_train.py` |
| 4 | Settings search: random start, then local search per plant fold (≤ 60 runs per CPU method, ≤ 20 per GPU method) | local (18) + Colab (6) | `scripts/04_search.py` |
| 5 | Plant-fold cross-validation, confidence intervals, paired comparisons, selection | local, reads results | `scripts/05_evaluate.py` |
| 6 | Full-corpus run of every method with its selected settings | local + Colab | `scripts/06_full_run.py` |
| 7 | Export fruit identities for every detection (input to part 2) | local | `scripts/07_export.py` |

Step details, run counts and compute cost: [docs/PLAN.md](docs/PLAN.md).

### How "best" is measured

Only detections with a reviewed fruit identity are scored. Detections are identical for all methods, so the
numbers measure identity assignment alone.

- **IDF1** (deciding metric): share of detections that carry the identity optimally matched to their fruit.
- Also reported: identity switches, merges (one identity covering several fruits), detections left without
  identity, **reappearances kept** (same identity before and after a gap), **jumps kept** (same identity
  across a > 40 px move).

Counts are summed over takes before ratios are taken, so a take with many fruits weighs more.

### How settings are searched without fooling ourselves

The 24 plants are split into 4 folds of 6 (the same folds as the fruit training). The search starts from the
author default plus 7 random configurations. Then each fold, looking only at its own 18 training plants, moves
one setting one step from its current best; folds that propose the same configuration share the run. A fold
stops at a local optimum; the search stops when all folds have stopped or the budget is used (60 runs per CPU
method, which are free; 20 per GPU method, which cost compute units).

Each fold's chosen configuration is then scored on its 6 held-out plants, which played no part in proposing or
choosing it. The pooled held-out score is the method's accuracy on plants its settings never saw. Intervals come
from a bootstrap over plants; differences between methods from a paired bootstrap (same plants resampled for both).

## Repository layout

```
config/
  paths.yaml          where data lives (override in paths.local.yaml, not in git)
  methods.yaml        the 24 methods: family, device, author code, paper, weights
  search_space.yaml   per method: author default, values tried, and why
  training.yaml       step 3 settings (pseudo-identities, folds, optimiser)
  compute.yaml        resource limits (local cores/RAM, Colab GPU)
  reference_takes.json  the frozen list of 50 reference takes
fruit_tracking/
  data.py             read one take (frames, detections, masks)
  inputs.py           step 0: build the frozen input of a take
  reference.py        reviewed identities and the events derived from them
  metrics.py          IDF1 and event counts
  matching.py         shared building blocks: Hungarian assignment, box/mask/point → detection
  author_code.py      unpack pinned author code (SHA-256 checked) and apply documented patches
  methods/            one adapter per method family (the 24 methods)
  models/             appearance networks (MARS PyTorch port, OSNet-AIN) with the trackers' preprocessing
  runner.py           run a job (method × settings × takes) within resource limits; resumable
  reference_takes.py  step 2: selection by detection-only event proxies, pre-fill, review flags
  training/           step 3: plant folds, pseudo-identity data, MARS/OSNet and AFLink training
  search.py           step 4: random start + local search per plant fold
  evaluation.py       step 5: plant-fold cross-validation, bootstrap, paired comparisons
  production.py       steps 6–7: full runs, consistency check, export
scripts/              00–07: one script per step, plus the Colab bundle and Drive backup
notebooks/colab_gpu_worker.ipynb   runs one GPU queue (or training) on a Colab T4
tests/                unit tests without data (python -m unittest discover tests)
```

## Rules the code keeps

- **Same input for everyone.** No method filters detections; no method sees another's output.
- **Budget per method, rules fixed in advance.** At most 60 runs per CPU method and 20 per GPU method. The search
  follows a fixed rule (seeded random start, then one-step moves from each fold's best), and no fold ever sees
  the scores of the plants it is tested on.
- **No leakage.** Fruit-trained weights used on a reference take were trained without that take's plant
  (4 plant groups); the reference takes are never used for training.
- **Nothing silent.** A failed job, a missing result, a fruit model that did not beat the author weights,
  or a registration that did not converge is reported and stored, never replaced by something else.
- **Author code, pinned.** Each method runs its authors' code from an archive checked by SHA-256; every
  change to it is a listed patch with a reason (`author_code.PATCHES`).
- **Resumable.** Every (method, settings, take) result is its own file, written atomically; a restarted
  run skips finished takes.
- **Resource limits.** Local: at most 8 cores, 2 GiB RAM always free, single-threaded jobs at low priority,
  inside a memory-capped systemd unit. Colab: the existing subscription only (T4), one session and one job
  at a time, results copied to Drive after every job, never restarted automatically.

## Running

Environments: `requirements-cpu.txt` (17 CPU methods), `requirements-ultrack.txt` (Ultrack),
`requirements-gpu.txt` (Colab; the notebook installs it). BCPD/DET need the compiled `bcpd` binary
(path in the model-assets file of `config/paths.yaml`).

```bash
python scripts/00_prepare_inputs.py
python scripts/02_reference_takes.py defaults      # then run the GPU queue on Colab
python scripts/02_reference_takes.py prefill       # then review the takes
python scripts/03_train.py defaults && python scripts/03_train.py dataset
python scripts/make_colab_bundle.py --training     # train on Colab
python scripts/04_search.py cpu ; python scripts/04_search.py gpu
python scripts/05_evaluate.py
python scripts/06_full_run.py cpu ; python scripts/06_full_run.py gpu ; python scripts/06_full_run.py check
python scripts/07_export.py
```

For each GPU queue: `python scripts/make_colab_bundle.py <queue>`, upload the tar with the printed rclone
command, open `notebooks/colab_gpu_worker.ipynb` in Colab, set `BUNDLE`, run all cells.
