# Step 1 — Audit: is each method used the way its authors intended?

Every method receives the same frozen YOLO detections, so only identity assignment is compared. Before any
tuning, each method was checked against its authors' code for four things:

1. **Score thresholds.** Our inputs contain every detection with score ≥ 0.25. In the reviewed takes, 80% of
   detections below 0.55 and 98% between 0.55 and 0.7 are real fruits. Any method threshold above 0.25
   therefore throws away real fruits.
2. **Time settings.** Author defaults assume 25–30 fps video. Ours is 5–9 fps (median 6.6) and irregular.
   A fruit disappears for 2 frames (median), 5 (90th percentile) or up to 19 frames, then comes back.
3. **Motion settings.** The rod moves fruits 40–128 px between consecutive frames (median 58 px). Fruit
   boxes are 15–30 px, so before and after a jump the boxes never overlap.
4. **Hidden behaviour.** Pedestrian-specific filters, dataset-specific overrides, camera-motion models,
   settings that exist only in run scripts, and settings read in places other than the constructor.

Fixed in the code (`fruit_tracking/methods/`) means the method now behaves as its authors' code would on
a correctly described dataset. Searched in step 4 (`config/search_space.yaml`) means the range is tried.

| Method | Finding in the author code | What we do |
|---|---|---|
| SORT | `max_age=1`: a track dies after one missed frame. IoU gate 0.3 cannot follow a jump | max_age, IoU gate searched |
| OC-SORT | `det_thresh` 0.5 discards real fruits; `max_age` 30 | det_thresh 0.25 searched; association function (IoU, GIoU, centre distance) searched |
| SFSORT | `high_th` 0.6 and `new_track_th` 0.7: 20% of real fruits can never start a track. Both timeouts 0: a track cannot survive any gap | thresholds and timeouts searched down to 0.25 and up to 20 frames |
| ByteTrack | Ultralytics port; thresholds 0.25 = our input floor (fine). Buffer scaled by frame_rate/30 | frame_rate fixed at 30 so `track_buffer` is in frames; buffer and match threshold searched |
| BoT-SORT | As ByteTrack plus camera-motion compensation (sparse optical flow). Our camera is static: the estimated "camera motion" comes from the moving canopy | `gmc_method` none vs author searched |
| BoostTrack (+ ++) | Settings are class-level dictionaries; dataset "mot17" overrides `det_thresh` to 0.6; `max_age` comes from a MOT frame-rate table (default 30), not from the constructor. `min_box_area`, `aspect_ratio_thresh` exist only in the run script (not applied by the tracker) | dataset set to a neutral name, values written explicitly, `max_age` set on the tracker after construction; det_thresh, cue weights, ECC searched |
| BoostTrack re-ID (+ ++) | As above; appearance net OSNet-AIN trained on people | our embedder injected (feature cache per take); `weights` author/fruit searched |
| DeepSORT | `max_iou_distance` 0.7, `max_age` 30, `n_init` 3; MARS net trained on people (TensorFlow graph) | PyTorch port of MARS (features equal to 2.4e-7); weights author/fruit and gates searched |
| StrongSORT | EMA 0.9, budget 1, NSA Kalman, ECC camera motion; options read from a global `opts` module | `opts` provided per run; ECC on/off searched; ECC failure = identity warp, recorded |
| CropTrack | New-track threshold is `track_thresh + 0.1` = 0.7; buffer scaled by frame_rate/30; `min_box_area` unused by the tracker core. Author PHA appearance model unreleased | OSNet-AIN replaces PHA (recorded in every result); track_thresh down to 0.15 searched; frame_rate 30 |
| AFLink | Linker trained on pedestrian tracklets; gates 30 frames / 75 px; `.cuda()` hard-coded | patched to CPU; time window, distance gate, probability searched; weights author/fruit |
| NeSTCount | Settings are module constants; the unmatched cost is a default argument bound at import | constants set per run; Hungarian wrapped to use our unmatched cost |
| BCPD / DET | Registration needs ≥ 3 points; numerical stops on degenerate frames; DET colour features with zero spread give NaN | frames with < 3 detections unassigned; failures counted per reason (never silent); constant colour bins removed |
| Ultrack | Our link score (heuristic, not learned). Gate ≈ 57 px < jumps up to 128 px; size ratio > 2 rejected; max gap 3 frames | gate scale, max gap, appear/disappear cost, unions searched |
| XMem / XMem++ | Internal size: shorter side 480 shrinks fruits to ~15 px. Upstream memory clean-up raises for more than one object group | shorter side 480/720 searched; clean-up extended to several groups (same rule for one group); preview does not count memory use |
| Cutie | As XMem (shorter side 480) | shorter side, memory interval, top-k searched |
| DEVA | Own detection integration; `max_missed_detection_count` deletes fruits that are not re-detected | native integration kept; missed-detection count, shorter side searched |
| Lucas–Kanade | Window 21 px vs jumps up to 128 px | window, pyramid levels, forward–backward error searched |
| CoTracker3 | Earlier adapter used only adjacent frame pairs, which cannot recover a fruit after a gap | window 2/8/16 frames searched (≥ 8 lets a fruit return after up to 6 missing frames) |
| TAPNext++ | Recurrent state per group of points seeded in the same frame | points per fruit and vote threshold searched (full grid: 9) |

Shared rules for all methods:
- every input detection is used; this repository never filters by score;
- every take is tracked from an empty state;
- box trackers' output boxes are mapped back to their own detections by IoU ≥ 0.1 (the output box is the
  tracker's update of that same detection, so this mapping does not decide identities);
- the same search rule for every method (random start, then local search per plant fold), with at most 60 runs per
  CPU method and 20 per GPU method.
