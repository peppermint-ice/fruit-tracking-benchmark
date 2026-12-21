# Plan: runs, data and compute per step

GPU = Colab T4 on the existing subscription (≈ 1.7 compute units per GPU-hour; nothing is bought).
Seconds per frame measured earlier on the same data: GPU (T4, fp32) XMem 1.62, XMem++ 1.21, Cutie 1.5,
DEVA 1.07, CoTracker3 0.43 (adjacent pairs), TAPNext++ 1.7; CPU (one core) CropTrack 1.43, BoostTrack re-ID ≈ 1.3,
Lucas–Kanade 0.19, DeepSORT/StrongSORT 0.13, Ultrack 0.12, all others < 0.06.

| Step | Runs | Data | Where | Cost |
|---|---|---|---|---|
| 0 Inputs | 1 per take | 1,107 takes | local | minutes per plant |
| 2 Pre-fill | XMem, XMem++, Cutie, CoTracker3 at defaults; Ultrack, ByteTrack, NeSTCount at defaults | 50 reference takes, 2,048 frames | Colab + local | ≈ 2.7 GPU-h ≈ 5 CU; review by a person |
| 3 Training data | Cutie (Colab) and Ultrack (local) at defaults | 1 take per view: 193 takes, ≈ 7,300 frames | Colab + local | ≈ 3 GPU-h ≈ 5 CU |
| 3 Training | MARS, OSNet-AIN: 3 learning rates on fold 0, then 3 folds + final; AFLink: 4 folds + final | pseudo-identities | Colab | ≈ 6–8 GPU-h ≈ 10–14 CU |
| 4 Search | random start (8) + local search per plant fold; ≤ 60 runs per CPU method (≈ 540 expected), ≤ 20 per GPU method (≈ 13–18 expected; TAPNext++ ≤ 9) | 50 reference takes | local (18) + Colab (6) | CPU ≈ 1–2 days on 8 cores; GPU ≈ 60–100 GPU-h ≈ 100–170 CU |
| 5 Evaluation | none (reads results) | | local | minutes |
| 6 Full run | 24 (selected configuration each) | 1,107 takes, 41,960 frames | local (18) + Colab (6) | CPU ≈ 10 h on 6–8 cores; GPU ≈ 88 GPU-h ≈ 150 CU |
| 7 Export | none (reads results) | | local | minutes |

Total GPU ≈ 270–345 compute units. If a larger image size (shorter side 720) wins for the mask-memory
methods, step 6 costs more; that is known after step 5, before step 6 starts.

Why GPU configurations cannot be shortcut: in XMem, Cutie, DEVA and the point trackers, the matching
settings decide which detections become new objects, and those are fed back into the network's memory.
So every configuration is a full network run; network outputs cannot be cached and re-matched. That is why the
GPU budget is 20 runs and the search spends them where the scores point instead of at fixed random points.
On simulated score surfaces the local search found the best configuration of XMem, XMem++, Cutie and TAPNext++ in
every trial, where 20 random picks out of XMem's 54 combinations contain it 37% of the time.
CPU appearance methods cache their crop features per take, so extra configurations cost little.

## Order and what each step needs

```
0 inputs ─► 2 reference takes (pre-fill ─► review) ─► 4 search ─► 5 evaluation ─► 6 full run ─► 7 export
             3 training data ─► 3 training ──────────┘
```

- Step 4 starts once all 50 reference takes are reviewed: the search decides from scores, so the set of takes
  must not change while it runs.
- The six methods with `weights` need step 3 before their `fruit` configurations can run.
- Step 5 runs only when every search has finished, and reports which have not.

## Checks built into the steps

| Check | Step |
|---|---|
| Recomputed selection equals the frozen list of reference takes | 2 (`select`) |
| Pre-fill same-frame conflicts and tracker disagreements are flagged for the reviewer | 2 |
| Each fruit model must beat both the author weights and a random network on validation plants; otherwise no fruit model for that fold (reported) | 3 |
| A fold only uses configurations from the shared start or its own proposals; every proposal is stored with the round and fold that made it | 4 |
| Full-run output on the reference takes equals the search output of the same configuration | 6 (`check`) |
| Every take of every method is accounted for (missing takes listed) | 7 |
