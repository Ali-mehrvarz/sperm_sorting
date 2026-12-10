# sperm_sorting — evaluation on synthetic stage4 samples

**Repo:** `Ali-mehrvarz/sperm_sorting`, baseline `91da64a`, fixes committed as `e6ff9fd` on branch `fix/stage4-eval-findings` (not pushed).
**Data:** `morphology_class_grid/outputs/stage4_preview` — 8 synthetic videos, 512×512, 60 FPS, 3 s, 0.5 µm/px; 121 ground-truth sperm tracks, 105 with an observed motility label; head boxes on every frame.
**Date:** 2026-12-10. All data is synthetic; nothing here is clinical evidence.

---

## 1. Summary

* **Out of the box the repo detected and classified nothing** on these videos: 0 detections, 0 tracks, 0 shots.
* After training the detector, five code defects and two configuration problems were found and fixed.
* **With the fixes, motility grading matches the labels for 101–105 of 105 sperm** (depending on flow source), and every progressive sperm is found.
* **Not yet covered:** morphology (head/acrosome/vacuole/tail) and the shot ACCEPT/REJECT decision. The system therefore cannot yet decide whether a sperm is fully *eligible*.

---

## 2. Changes made

### 2.1 Committed fixes (`e6ff9fd`, 10 files, +164/−20; all repo tests pass)

| # | Fault | Cause | Fix |
|---|---|---|---|
| 1 | Trained detector checkpoints would not load at run time | `build_detector` ignored the `arch_kwargs` saved by `train_detector.py` (width 16 vs runtime default 32) | Factory rebuilds the network from the checkpoint's `arch_kwargs` |
| 2 | No sperm ever counted, no shot ever decided, on any replayed video | Counting gate sized from the simulator's 1920 px width → line at x=1632 on a 512 px frame | Gate placed from the first real frame |
| 3 | Tracks shattered: 1,971 tracks for 121 sperm | IoU linking fails on 8×5 px heads moving ~6 px/frame | `tracking.association_min_box_px = 24` (association only) → 122 tracks |
| 4 | Half of progressive sperm graded non-progressive (27 of 55 missed) | `min_lin_for_progressive = 0.35`; LIN drops with normal head movement and frame rate | Progression judged on STR ≥ 0.5 (code default and `configs/default.yaml`) |
| 5 | **Safety:** with a real detector, 7 of 7 drifting dead sperm graded progressive | Flow estimated from 2-frame velocities; detector jitter → flow under-estimated ~45 % | Tracer velocity measured over 0.25 s → flow within ~10 %, 0 of 7 progressive |
| 6 | Tracks ending at shutdown or on sparse frames left UNDETERMINED (also 13 of 237 tracks in the repo's own synthetic run) | `flush()` passed no flow; estimator returned none with < 8 tracers | Last estimate reused for up to 1 s and at flush |

Configuration recommended for these 60 FPS / 0.5 µm/px videos (not changed as defaults, since they depend on the camera):
`motion.thresholds.immotile_vcl_um_s=5`, `motion.vap_window_ms=183`, and `motion.flow_correction.robust_min_tracks=4` when fewer than 8 sperm are in view.

### 2.2 Morphology work in progress (uncommitted)

* `datasets/adapters/spermfactory.py` (new): loads the dataset factory's morphology stills for `training/train_morphology.py --source spermfactory`. Uses a still only when all four aspects are observed (no invented labels), crops with the runtime `CropExtractor` so training and pipeline inputs match, and splits 70/15/15 by a stable hash of `scene_family_id`.
* `CropExtractor.crop_box()` (new public method) and the `spermfactory` source registration.
* **2,000 balanced morphology stills generated** with the factory (`configs/morph_train.yaml`, output `outputs/morph_train`, 0.12 µm/px).
* **Training has not been run yet**, so no morphology results exist.

---

## 3. How it was tested

Each stage was isolated so errors could be attributed:

| Test | Detector | Tracker | Flow | Isolates |
|---|---|---|---|---|
| Out-of-box CLI `run --video` | repo default (untrained) | ByteTrack | robust | shipped behaviour |
| Perfect tracks | GT trajectories | none | GT | kinematics + grading rule |
| GT boxes | GT head boxes | ByteTrack | GT / robust | tracking |
| Full pipeline | GT boxes via real `Application` | ByteTrack | robust | gate, shots, flush |
| Learned detector | P2Net trained with repo's `train_detector.py` (6 train / vid-3 valid / vid-2 test) | ByteTrack | robust | full chain |

---

## 4. Results on the samples

### 4.1 Detection (P2Net, 15 epochs, CPU, 19 min)

| Split | AP50 | Recall | Precision | Centre ≤5 px P / R |
|---|---|---|---|---|
| Validation (vid-000003) | 0.96 | — | — | 0.996 / 0.966 |
| Test (vid-000002, oscillating cross-flow) | 0.67 | 0.70 | 0.68 | 0.73 / 0.75 |

Single test video — indicative only. AP75 is low (0.08) because 0.75 IoU on an 8×5 px box allows ~1 px error.

### 4.2 Tracking (ground-truth boxes)

| | Tracks for 121 sperm | Sperm split | ID switches |
|---|---|---|---|
| Before | 1,971 | 64 | 3,498 |
| After | 122 | 11 | 19 |

### 4.3 Motility classification (ground-truth boxes, per sperm)

The repo's VSL/VCL/LIN matched the dataset's values within ~1–2 %; all errors came from the grading rules.

| Setting | 4-class accuracy | Progressive found | False progressive |
|---|---|---|---|
| Original repo, true flow | 59/105 (0.56) | 27/55 | 0 |
| Fixed defaults (STR rule) | 0.78 | 50/55 | 0 |
| + immotile 5 µm/s + VAP 183 ms, true flow | **105/105** | **55/55** | 0 |
| Same, flow estimated from the video | 0.96 | 54/55 | 3 (all in counter-flow clip) |

### 4.4 Full chain with the trained detector (2 videos, 15 sperm)

* vid-000003: all progressive sperm found; the 7 drifting dead sperm graded NP (was PR_SLOW before fix 5).
* vid-000002: 4 of 5 correct with `robust_min_tracks=4` (all UNDETERMINED at the default of 8).
* No non-progressive sperm was passed as progressive.

### 4.5 End-to-end pipeline

* Before: gate at x=1632 px → 0 of 121 sperm gated, 0 shots.
* After: gate at 435 px; 4 crossings (expected — clips have no +x channel flow); the 2 previously UNDETERMINED tracks now grade PR_FAST.

---

## 5. What this covers and what it does not

**Covered**
* Detection of sperm heads (trained on 6 synthetic videos).
* Tracking with persistent IDs.
* Flow correction and motility grading (PR_FAST / PR_SLOW / NP / IM) — i.e. finding non-progressive and immotile ("bad by motility") sperm.

**Not covered**
* **Morphology.** No trained model yet; the video labels leave morphology empty by design (head ≈ 8×5 px). Training on the 2,000 new stills is the next step. The **tail** aspect is expected to be weak: the runtime crop shows only the head and the start of the tail.
* **Shot ACCEPT/REJECT decision.** Clips have 10–14 sperm and no channel flow, so every shot is INDETERMINATE by design. Needs device-profile videos (1920×1200, 160 FPS, 0.0345 µm/px, flow along +x, ~25 sperm/s).
* **Counter-flow scenes.** The robust flow estimator treats sperm swimming upstream as passive drift (vid-000001: flow ≈ 0 instead of (4.8, 20.5) px/s → 3 false progressives). Fix options: use floating debris as tracers, or a calibrated fixed vector / flow map.
* **Detector generalisation.** Only 6 training videos; weak on oscillating cross-flow.
* **Immotile vs NP with a real detector.** Detector jitter inflates VCL; does not affect eligibility.
* **Real microscopy.** Everything here is synthetic.

---

## 6. Next steps

1. Train and evaluate the morphology model on the 2,000 stills; commit the adapter.
2. Generate device-profile videos to test shots and decisions.
3. More varied detector training videos, held out by video.
4. Replace or supplement the robust flow estimator for counter-flow.

## Files

* `sperm_sorting_fixes.patch` — the committed fixes (duplicate of `e6ff9fd`).
* `eval_harness/` — evaluation scripts and trained detector `best.pt`.
