# On-device action quality assessment for rehabilitation exercises: draft report

*Draft for the final-year project report (Felicia Sia Xin Rou; supervisor Wai Lam Hoo, UM). Numbers come from the files named in each section; the commands to reproduce them are in the appendix. Last updated 4 Dec 2026.*

## Abstract

The project builds a phone app that watches a rehabilitation exercise through the camera and says, after each repetition, whether it was done correctly and what to fix. All processing stays on the phone. A shared preprocessing pipeline turns Kinect, motion-capture and camera (BlazePose / ML Kit) skeletons into one 100-frame representation per repetition.

On UI-PRMD's 23 published cross-subject folds (E1), a size-capped tree model that runs on the phone reaches **87.3%** mean accuracy and **72.2%** on inline lunge. Both are above the best published result (LITEMV, 78.8% / 71.3%). A larger tree model reaches 90.1% but does not fit the 80k size budget.

On REHAB24-6 (E2), going from motion capture to camera landmarks costs 1–5 points for squat and abduction. A model trained only on UI-PRMD does not transfer to REHAB24-6's definition of an incorrect repetition.

End to end on two held-out people (E3), the app pipeline counts repetitions almost perfectly (F1 0.97–1.00). It judges shoulder abduction correctly 95% of the time, but squat and lunge only 54–55%.

## 1. Data

| Dataset | Use | Exercises | People | Reps |
|---|---|---|---|---|
| UI-PRMD (DeepRehabPile release) | E1, training | squat, inline lunge, sit-to-stand, shoulder abduction | 10 | 576 (50% incorrect per person) |
| REHAB24-6 | E2, E3, training | squat (Ex6), lunge (Ex5), abduction (Ex1) | 10 | 547 annotated reps |

- REHAB24-6 people 5 and 7 were chosen as the E3 hold-out before any REHAB24-6 model was trained, and they are left out of all model and threshold choices.
- REHAB24-6 landmarks come from MediaPipe PoseLandmarker 1.2.3 (full model, video mode) on 62 videos, using the camera that matches the app's placement advice: side view for squat and lunge, front view for abduction. The phone uses ML Kit, which runs the same BlazePose model family.

## 2. Methods

### 2.1 Shared preprocessing (Python `ml/rehab/preprocess.py`, Dart `lib/core/aqa/preprocess.dart`)

Each repetition goes through the same steps:
1. Take 12 joints (shoulders, elbows, wrists, hips, knees, ankles) and convert them to a right-handed, y-up frame.
2. Apply quality gating, and fill gaps of up to 5 frames.
3. Resample to 30 Hz and apply a causal 4th-order Butterworth filter (6 Hz) with a 15-frame warm-up.
4. Express the joints in a body frame: pelvis origin, torso-length scale, rotation from the first 10 frames.
5. Resample to 100 frames.

The output is 36 position channels plus 9 joint angles. Python and Dart agree to within 1e-4 on shared fixtures.

Two camera-specific fixes were found on REHAB24-6 (`scripts/22_blazepose_quality.py`, `24_fit_z_scale.py`):
- **Per-exercise quality gating.** Rejecting a frame when *any* of the 12 joints has visibility below 0.5 discarded 100% of side-view reps, because the far arm is always hidden. Each exercise now lists the joints it needs, for example one whole leg for squats. The side-view reject rate fell to 0%.
- **Depth scale.** BlazePose image-landmark depth is on a much larger scale than x and y: a straight standing knee read 125° in 3D but 176° in 2D. Scaling z by 0.25 halved the mean angle error against motion capture, from 22.6° to 10.8°. The angles that drive each exercise then follow motion capture closely (knees and hips: r = 0.97–0.99, 6–10° error).

### 2.2 Models

- **Canonical side.** Lunges are mirrored so the front leg is always the right one, and abduction so the moving arm is always on the same side.
- **Per-rep features.** 10 statistics (min, max, range, mean, SD, time of max and min, 10th, 50th and 90th percentiles) for each channel and its velocity. They are taken from the raw signal ("stats") or from the change relative to the rep's own start pose ("delta").
- **Shipped model: size-capped trees.** 100 extra-trees or random-forest trees of depth ≤ 8, so at most 51,100 nodes, within the 80k budget. They run in Dart from JSON (`lib/core/aqa/tree_model.dart`, matching sklearn to within 1e-4).
- **Compared models:**
  - rules;
  - random forest on 9 angles;
  - TCN v1 and v2 (depthwise-separable temporal CNN, 43k parameters, int8 TFLite);
  - full tree ensembles ("v3", not size-capped);
  - a distilled TCN: v3 as teacher, trained on out-of-fold soft labels grouped by person.
- **Nested cross-validation** inside each released outer fold. The inner split is by person, and the feature set and model type are chosen by inner accuracy. Test people are never used for tuning, thresholds, early stopping or z-scoring.

### 2.3 App (`rehab-aqa/lib`)

- **Pipeline.** Camera → ML Kit pose (about 24 fps) → rep segmenter → preprocessing → tree model → verdict and cue.
- **Rep segmenter.** A hysteresis state machine on the exercise's driving angle. It uses the visible side's knee or shoulder, a median-of-3 filter, and thresholds that adapt to the person's resting angle. The thresholds were tuned on REHAB24-6 with a Python twin (`scripts/31_segmenter_sim.py`).
- **Cues.** Each cue names the peak-angle feature furthest outside the range of correct reps (mean ± SD from REHAB24-6 BlazePose, or UI-PRMD for sit-to-stand), in English or Malay, and can be spoken.
- **Screens.**
  - Home: the exercise picker with camera placement and how-to text.
  - Live exercise: rep count, verdict and cue, and a "step back" hint when the needed joints are out of view.
  - Results: the reps with skeleton replay and "this verdict is wrong" feedback.
  - Progress: range-of-motion and correct-rate charts.
  - Settings: English / Malay, monitoring, JSON export and a latency benchmark.
- **Storage.** Everything is kept in on-device SQLite; no video is stored or sent.

## 3. Results

### 3.1 E1: UI-PRMD, 23 cross-subject folds (`ml/results/e1/final/e1_table.csv`)

Accuracy at threshold 0.5, mean over the folds of each exercise:

| Model | Squat | Lunge | Sit-to-stand | Abduction | Mean | Size |
|---|---|---|---|---|---|---|
| LITEMV, published | | 71.3 | | | 78.8 | 78k params |
| Rules | 75.0 | 61.1 | 77.0 | 85.7 | 74.7 | – |
| Random forest (9 angles) | 87.8 | 68.5 | 75.5 | 88.9 | 80.2 | unbounded |
| TCN v2 | 82.8 | 69.4 | 86.9 | 90.5 | 82.4 | 43k params |
| Distilled TCN | 87.8 | 62.5 | 83.6 | 88.9 | 80.7 | 43k params |
| **Small trees (shipped)** | **87.2** | **72.2** | **91.3** | **98.4** | **87.3** | ≤ 51k nodes (1.4–4.5k used) |
| v3 trees | 90.0 | 79.2 | 91.3 | 100.0 | 90.1 | unbounded |

Distillation helped only on squat (+5.0 points over TCN v2, matching the random forest). On the other three exercises the student did worse than the plain TCN (lunge −6.9, sit-to-stand −3.3, abduction −1.6), and its mean (80.7%) is below TCN v2 (82.4%). It seems to have learned the teacher's mistakes on the hardest exercise. The small trees beat both TCNs on every exercise except squat, so they are what the app ships.

**Uncertainty and significance** (`ml/results/e1/final_compare/`). The shipped trees' mean accuracy is 87.3% (95% bootstrap CI 82.5–93.2), sensitivity 0.902, specificity 0.850, AUROC 0.935. Over all 23 folds (Wilcoxon, Holm-corrected), they are more accurate than rules (p = 0.007), TCN v1 (0.002), TCN v2, the distilled TCN and the random forest (each 0.046). Their sensitivity is higher than rules (0.005), TCN v1 (0.005) and TCN v2 (0.038). The unbounded v3 trees are more accurate than the shipped ones (0.046).

At the nested-CV threshold, chosen to favour sensitivity as the proposal specifies, sensitivity rises to 0.949. Accuracy falls to 79.6% (CI 74.7–88.5), and inline lunge to 51.9%, because almost every lunge is then flagged. So the lunge target (> 71.3%) is met only at threshold 0.5.

**Caveat.** The design choices (mirroring, delta features) were explored on these same folds, so the tree results are somewhat optimistic. REHAB24-6 is the independent check.

### 3.2 E2: from depth sensor to camera, REHAB24-6 (`ml/results/e2/e2_summary.csv`)

These are leave-one-person-out accuracies over the 8 non-hold-out people at threshold 0.5. The tree rows use extra-trees on "stats" features.

| Condition | Squat | Lunge | Abduction |
|---|---|---|---|
| Motion capture, REHAB-trained (trees / TCN) | 82.6 / 83.9 | 62.0 / 73.6 | 77.4 / 64.2 |
| BlazePose 3D, REHAB-trained | 79.4 / 77.4 | 48.8 / 63.6 | 79.6 / 70.8 |
| BlazePose 2D | 80.0 / 78.7 | 45.7 / 62.8 | 73.7 / 63.5 |
| UI-PRMD model, zero-shot | 26.5 / 26.5 | 55.0 / 57.4 | 48.9 / 44.5 |
| UI-PRMD model + REHAB fine-tune (trees: pooled) | 77.4 / 75.5 | 48.8 / 68.2 | 76.6 / 67.2 |

- **Camera cost** (motion capture → BlazePose): 3.2 points for squat with trees (6.5 with the TCN). For abduction there is no cost: BlazePose is 2.2 points better than motion capture with trees and 6.6 points better with the TCN, not yet explained (one possibility is that the arm is fully visible in the front view while the mocap shoulder angle is noisier). The TCN trails the trees on abduction by 9–13 points in every condition. It is larger for lunge, where the trees reach only 49–62% even on motion capture.
- **2D vs 3D:** similar for squat; 3D is better for abduction once the depth scale is fixed.
- **Zero-shot transfer fails.** On squat it is far below chance (26.5%), so a UI-PRMD-trained model's verdicts are largely the reverse of REHAB24-6's labels. The two datasets define "incorrect" differently (UI-PRMD: one scripted error style per exercise; REHAB24-6: several error types), so the phone model is trained on REHAB24-6 camera data where it exists.

### 3.3 E3: end to end on the hold-out people (`ml/results/e3/e3_summary.csv`, `segmenter_sim_grid.csv`)

The hold-out people's whole videos go through the app's pipeline twin: rep segmenter, quality gating, preprocessing and the final shipped trees. The shipped model's training set was chosen by LOSO on the other people (`training_choice.csv`): REHAB-only for squat and abduction, UI-PRMD + REHAB for lunge.

| Exercise | Reps | Rep detection P / R | Rejected | End-to-end accuracy (sens. / spec.) | Accuracy with annotated windows |
|---|---|---|---|---|---|
| Squat | 40 | 0.98 / 1.00 | 0% | 52.5% (0.05 / 1.00) | 55.0% |
| Lunge | 45 | 1.00 / 0.93 | 2% | 53.7% (0.85 / 0.24) | 48.9% |
| Abduction | 41 | 0.95 / 1.00 | 0% | **95.1%** (0.95 / 0.95) | 90.2% |

- Before tuning, the segmenter's hand-set thresholds gave F1 0.81 / 0.92 / 0.98 on the hold-out people; the tuned ones give 1.00 / 0.97 / 0.98.
- End-to-end accuracy is close to the accuracy with annotated windows, so automatic segmentation costs little.
- The squat and lunge verdicts are the weak point. On these two people, squat errors are subtle and the model flags almost none, while lunge is close to chance even in LOSO (55%).

Squat uses the app's final verdict settings: threshold 0.6 and a depth rule (below). Before those changes it was 55.0% (0.10 / 1.00) end to end and 60.0% with annotated windows.

**Phone test (4 Dec 2026, `ml/results/phone/`).** One person did 10 good squats (deep, controlled) and 10 bad ones (too shallow, too fast), filmed by the iPhone mostly from the front. The first version of the app counted only 10 reps: the shallow ones never reached the counter's bottom threshold. Most of the bad reps went uncounted, and the model flagged 2 of the good ones (P = 0.52). The reason is that the two datasets disagree about what an incorrect squat is. In REHAB24-6 the incorrect squats are *deeper* than the correct ones (knee minimum median 64° vs 78°, AUROC 0.80; more trunk lean and heel movement). In UI-PRMD they are *shallower*. This is also why zero-shot transfer fails (26.5%). A model trained on REHAB24-6 therefore cannot flag a too-shallow squat. Three changes followed:
- **Shallow reps are counted** (`segmenter.shallow_deg` = 10°). A dip of at least 10° below the person's resting level that comes back up without reaching the bottom threshold is a repetition. Counting on REHAB24-6 squats: F1 0.99 → 0.97 (precision 0.93, recall 1.00); hold-out 0.99.
- **Depth rule** (`rules`: knee minimum > 130° is incorrect; cue "squat deeper"). Using only the 8 non-hold-out people, correct squats reach a knee minimum of at most 106.5° (app camera), 120.2° (camera 17) and 116.3° (camera 18), so the 130° limit does not depend on the hold-out people.
- **Squat threshold 0.6** (was 0.5). With the rule covering depth, the model flags only at high specificity: on REHAB24-6 LOSO, specificity is 0.97 at 0.6 (0.94 at 0.5).

Replaying the logged session through the pipeline twin (`scripts/45_replay_phone.py`) gives end-to-end accuracy **85%** (17/20; sensitivity 0.80, specificity 0.90). Every counted rep was judged correctly. 2 very small bobs were not counted, and 1 good rep was rejected because the ankles were lost at the bottom. There were 2 extra windows: one walking into place (rejected) and one after the set. Caveat: the threshold and the rule were set after seeing this session, so 85% is optimistic until a fresh session confirms it.

**On-phone latency (E3a)** comes from the app's benchmark (Settings › Developer › Run latency benchmark) and the live monitoring: ⟨to run on the iPhone⟩. The target is under 50 ms per rep. Tree inference over 100 small trees is expected to take well under 1 ms.

## 4. Limitations

- UI-PRMD and REHAB24-6 errors are deliberate errors by healthy volunteers, not patients.
- E2 and E3 cover 3 exercises; sit-to-stand is evaluated only on UI-PRMD.
- E3 has two people (126 reps), so its numbers are rough. The squat and lunge results show that these models are not yet reliable for new people.
- The E1 tree numbers are somewhat optimistic because the design choices were explored on the same folds.
- The ML Kit vs MediaPipe agreement on the same clips (item 3.10) is not yet measured. The depth scale of 0.25 was fitted on MediaPipe, and the phone's rep segmenter adapts its thresholds to the person to tolerate a different scale.
- Not done: the DeepRehabPile re-runs (LITEMV, MotionGRU, ST-GCN) needed for the sensitivity comparison, the E1 ablations, and the joint four-exercise TCN.

## Appendix: reproducing the numbers

All heavy runs: Mac mini, `~/felicia/rehablens-ml`, env `.venv`.

```
python scripts/10_run_e1.py --models small_trees --canonical --select accuracy --tag v5_small_trees   # E1 shipped model
python scripts/16_run_distill.py --exercises <ex> --tag v4_distill                                      # E1 distillation
python scripts/13_e1_figures.py                                                                         # E1 table + figures
python scripts/20_extract_blazepose.py --workers 6                                                      # REHAB24-6 landmarks (.venv-mp)
python scripts/22_blazepose_quality.py ; python scripts/24_fit_z_scale.py                              # quality, depth scale
python scripts/31_segmenter_sim.py                                                                      # segmenter tuning
python scripts/32_cue_ref.py --spec <app>/assets/models/preprocess_spec.json                            # cue ranges
python scripts/40_run_e2.py                                                                             # E2
python scripts/42_final_model_e3.py --out <app root> ; python scripts/35_tree_fixtures.py --out <app root>   # final model, E3b
```
