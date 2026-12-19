# On-device action quality assessment for rehabilitation exercises: draft report

*Draft for the final-year project report (Felicia Sia Xin Rou; supervisor Wai Lam Hoo, UM). Numbers come from the files named in each section; the commands to reproduce them are in the appendix. Last updated 14 Dec 2026. The models in the app changed on 14 Dec 2026: section 3.4 describes them, and sections 3.1–3.3 describe the earlier rounds.*

> **Superseded on 19 Dec 2026 by the final LaTeX report, `docs/report/main.pdf`** (source `docs/report/`). It has the final E1 table (revised nested CV: small trees 88.8%, lunge 78.2%; all three published models re-run with 5 runs per fold), the redesigned E2 (the same fitted models before and after fine-tuning: the camera costs the TCN 13.7 points; the E2 numbers below are from the first design) and the TCN's timing in the app. This draft is kept as a working record of the earlier rounds; where the two differ, the LaTeX report is right.

## Abstract

The project builds a phone app that watches a rehabilitation exercise through the camera and says, after each repetition, whether it was done correctly and what to fix. All processing stays on the phone. A shared preprocessing pipeline turns Kinect, motion-capture and camera (BlazePose / ML Kit) skeletons into one 100-frame representation per repetition.

On UI-PRMD's 23 published cross-subject folds (E1), a size-capped tree model small enough for the phone reaches **87.3%** mean accuracy and **72.2%** on inline lunge at threshold 0.5. Both are above the best published result (LITEMV, 78.8% / 71.3%). At the sensitivity-favouring threshold the lunge target is not met, and the gain in sensitivity over a re-run of LITEMV (0.902 vs 0.893) is not significant. This is a benchmark score on Kinect data; the models in the app are trained and scored separately on camera data.

On REHAB24-6 (E2), going from motion capture to camera landmarks costs 1–5 points for squat and abduction. A model trained only on UI-PRMD does not transfer to REHAB24-6's definition of an incorrect repetition.

For each exercise, trees and a temporal convolutional network (TCN) were compared by leave-one-person-out tests on camera data. End to end on two held-out people (E3), the app pipeline counts repetitions almost perfectly (F1 0.97–1.00) and judges abduction correctly 95.1% of the time (trees) and lunge 85.4% (TCN). These two people had been looked at in earlier rounds, so the scores are not a first look. Squat is the exception: the camera dataset labels deeper squats as the incorrect ones, the opposite of UI-PRMD's standard, and the camera-trained model (60.0% on the held-out people) marked every good deep squat in the author's phone recordings as incorrect. The app therefore judges squat by form rules taken from UI-PRMD's standard. They agree with 90.2% of the author's recorded squats, on which they were also set, but with only 50.0% of the held-out people's labels. Sit-to-stand has no camera data, so its accuracy on a camera is not known.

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
- **Size-capped trees** (the E1 model; in the app for abduction and sit-to-stand). 100 extra-trees or random-forest trees of depth ≤ 8, so at most 51,100 nodes, within the 80k budget. They run in Dart from JSON (`lib/core/aqa/tree_model.dart`, matching sklearn to within 1e-4).
- **Compared models:**
  - rules;
  - random forest on 9 angles;
  - TCN v1 and v2 (depthwise-separable temporal CNN, 43k parameters, int8 TFLite);
  - full tree ensembles ("v3", not size-capped);
  - a distilled TCN: v3 as teacher, trained on out-of-fold soft labels grouped by person.
- **Nested cross-validation** inside each released outer fold. The inner split is by person, and the feature set and model type are chosen by inner accuracy. Test people are never used for tuning, thresholds, early stopping or z-scoring.

### 2.3 App (`rehab-aqa/lib`)

- **Pipeline.** Camera → ML Kit pose (about 24 fps) → rep segmenter → preprocessing → the exercise's model (trees or int8 TCN) → verdict and cue. The model alone decides correct or incorrect, and joint angles choose the cue; squat is the exception and is judged by its form rules (since 14 Dec 2026, section 3.4).
- **Rep segmenter.** A hysteresis state machine on the exercise's driving angle. It uses the visible side's knee or shoulder, a median-of-3 filter, and thresholds that adapt to the person's resting angle. The thresholds were tuned on REHAB24-6 with a Python twin (`scripts/31_segmenter_sim.py`).
- **Cues.** Each cue names the peak-angle feature furthest outside the range of correct reps (mean ± SD from REHAB24-6 BlazePose, or UI-PRMD for sit-to-stand), in English or Malay, and can be spoken.
- **Screens.**
  - Home: the exercise picker with camera placement and how-to text.
  - Live exercise: rep count, verdict and cue, and a "step back" hint when the needed joints are out of view.
  - Results: the reps with skeleton replay, "this verdict is wrong" feedback, and a PDF report the user can choose to share with a therapist.
  - Progress: range-of-motion and correct-rate charts.
  - Settings: English / Malay, monitoring, JSON export and a latency benchmark.
- **Storage.** Everything is kept in on-device SQLite; no video is stored or sent.

## 3. Results

### 3.1 E1: UI-PRMD, 23 cross-subject folds (`ml/results/e1/final/e1_table.csv`)

Accuracy at threshold 0.5, mean over the folds of each exercise:

| Model | Squat | Lunge | Sit-to-stand | Abduction | Mean | Size |
|---|---|---|---|---|---|---|
| LITEMV, published | | 71.3 | | | 78.8 | 78k params |
| LITEMV, re-run (authors' code) | 75.6 | 55.1 | 83.0 | 92.1 | 76.4 | 78k params |
| MotionGRU, re-run | 75.0 | 65.3 | 79.6 | 84.1 | 76.0 | – |
| ST-GCN, re-run (1 run per fold) | 64.4 | 49.1 | 71.1 | 57.1 | 60.4 | – |
| Rules | 75.0 | 61.1 | 77.0 | 85.7 | 74.7 | – |
| Random forest (9 angles) | 87.8 | 68.5 | 75.5 | 88.9 | 80.2 | unbounded |
| TCN v2 | 82.8 | 69.4 | 86.9 | 90.5 | 82.4 | 43k params |
| Distilled TCN | 87.8 | 62.5 | 83.6 | 88.9 | 80.7 | 43k params |
| **Small trees (shipped)** | **87.2** | **72.2** | **91.3** | **98.4** | **87.3** | ≤ 51k nodes (1.4–4.5k used) |
| v3 trees | 90.0 | 79.2 | 91.3 | 100.0 | 90.1 | unbounded |

Distillation helped only on squat (+5.0 points over TCN v2, matching the random forest). On the other three exercises the student did worse than the plain TCN (lunge −6.9, sit-to-stand −3.3, abduction −1.6), and its mean (80.7%) is below TCN v2 (82.4%). It seems to have learned the teacher's mistakes on the hardest exercise. The small trees beat both TCNs on every exercise except squat, so they were what the app shipped at that point (section 3.4 has the current models).

**Uncertainty and significance** (`ml/results/e1/final_compare/`). The shipped trees' mean accuracy is 87.3% (95% bootstrap CI 82.5–93.2), sensitivity 0.902, specificity 0.850, AUROC 0.935. Over all 23 folds (Wilcoxon, Holm-corrected), they are more accurate than rules (p = 0.007), TCN v1 (0.002), TCN v2, the distilled TCN and the random forest (each 0.046). Their sensitivity is higher than rules (0.005), TCN v1 (0.005) and TCN v2 (0.038). The unbounded v3 trees are more accurate than the shipped ones (0.046). Against the published models re-run with the authors' code (DeepRehabPile, same folds), the shipped trees are more accurate than LITEMV (p = 0.039), MotionGRU (0.023) and ST-GCN (0.001). Their sensitivity (0.902) is above LITEMV's (0.893), the proposal's main measure, but not significantly (p = 0.86); it is significantly higher than ST-GCN's (0.045) but not MotionGRU's (0.085). The re-runs fall short of the published accuracies (LITEMV 76.4% vs 78.8%, lunge 55.1% vs 71.3%). ST-GCN was run once per fold instead of 5 times to save time, so its numbers are weaker than the authors'.

At the nested-CV threshold, chosen to favour sensitivity as the proposal specifies, sensitivity rises to 0.949. Accuracy falls to 79.6% (CI 74.7–88.5), and inline lunge to 51.9%, because almost every lunge is then flagged. So the lunge target (> 71.3%) is met only at threshold 0.5. In 5 of the 6 lunge folds the chosen threshold (0.18–0.23) flagged every test rep (specificity 0). The cause is the threshold rule, not the model, whose lunge AUROC is 0.73–1.0 per fold. On balanced classes, F2 is 0.833 for "everything is incorrect", so noisy inner predictions pick that rule. Lunge has ~5 training people per fold, so each threshold was tuned on inner models trained on ~3 people.

**Revised nested CV (after the first results; `ml/results/e1/v7_lopo/`).** Three changes, fixed before the run and applied to all four exercises:
1. The F2-best threshold is chosen only among thresholds that let at least half of the correct inner reps pass (`MIN_SPECIFICITY` in `rehab/evaluate.py`).
2. The inner split leaves one person out (`--inner-k 0`), so inner models are trained on nearly as many people as the final one.
3. 5 seeds instead of 2.

Results for the shipped small trees:
- **At the tuned threshold:** mean 85.1% (CI 79.5–91.8), lunge **67.1%** (pooled 65.7%, CI 55.6–77.5), sensitivity 0.935, specificity 0.775.
- **At 0.5:** mean 88.8% (CI 83.7–93.9), lunge **78.2%** (pooled 77.5%, CI 65.7–89.3).

The configs the nested CV chooses most often are unchanged, so the app's exported trees are the same. The lunge target is therefore met at threshold 0.5, the threshold the app uses for lunge. It is still not met at the sensitivity-favouring threshold, and with 6 lunge people the CIs are wide. Because this revision was made after seeing the first results, it is reported as such.

**All models under the revised nested CV (14 Dec 2026; `ml/results/e1/v8_compare/`).** The table at the start of this section uses the original protocol. The rules, the random forest and the TCN were therefore re-run with the revised one, so that every row below is chosen and tuned in the same way. The TCN also had a wider search: 24 or 48 filters, kernel 5, 7 or 9, dropout 0.3 or 0.5. Accuracy in %, mean over the folds of each exercise:

| Threshold | Model | Squat | Lunge | Sit-to-stand | Abduction | Mean (95% CI) | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | Rules | 75.0 | 64.8 | 75.7 | 87.3 | 75.7 (70.1–82.5) | 0.698 | 0.827 | 0.846 |
| | Random forest (9 angles) | 86.7 | 65.7 | 74.9 | 88.9 | 79.1 (72.5–87.1) | 0.891 | 0.695 | 0.935 |
| | TCN | 82.8 | 74.1 | 82.8 | 90.5 | 82.5 (77.2–88.6) | 0.791 | 0.866 | 0.911 |
| | **Small trees** | **87.8** | **78.2** | **90.7** | **98.4** | **88.8** (83.7–93.9) | 0.900 | 0.883 | 0.941 |
| Tuned | Rules | 68.3 | 59.3 | 67.3 | 74.6 | 67.4 (61.4–74.3) | 0.892 | 0.461 | 0.846 |
| | Random forest (9 angles) | 85.0 | 65.7 | 76.1 | 86.5 | 78.3 (72.5–86.3) | 0.931 | 0.639 | 0.935 |
| | TCN | 81.1 | 63.0 | 84.1 | 87.3 | 78.9 (73.4–86.7) | 0.877 | 0.701 | 0.911 |
| | **Small trees** | **86.7** | **67.1** | **88.2** | **98.4** | **85.1** (79.5–91.8) | 0.935 | 0.775 | 0.941 |

- **At 0.5** the small trees are more accurate than the TCN, the random forest (both p = 0.004) and the rules (p = 0.003) (Wilcoxon over 23 folds, Holm-corrected). Their sensitivity is higher than that of the TCN (p = 0.006) and the rules (p = 0.003), but not the random forest's (p = 0.68).
- **At the tuned threshold** they are more accurate than the TCN (p = 0.047) and the rules (p < 0.001). Against the random forest the difference is not significant (p = 0.059). No sensitivity difference is significant.
- **The TCN** reaches both accuracy targets of the proposal at 0.5: 82.5% on average (target 78.8%) and 74.1% on lunge (target 71.3%). At the tuned threshold its mean is just above the target (78.9%) and lunge is below it (63.0%). The wider search raised lunge from 69.4% to 74.1%, but not the mean (82.4% before). The inner folds chose 48 filters in 21 of 23 folds, and kernel 9 in 14, kernel 5 in 8 and kernel 7 in 1. The largest of these networks has 52,337 parameters, within the 80,000 limit.
- **Limits of the comparison.** The trees and the random forest average 5 seeds and the TCN 2, because of training time. The published models are not in this table: they were re-run with the authors' own settings, shown in the first table. ST-GCN is being re-run with 5 runs per fold.

This ranking holds for Kinect data. On camera data the order changes for lunge, where the TCN is better (section 3.4).

**Caveat.** The design choices (mirroring, delta features) were explored on these same folds, so the tree results are somewhat optimistic. REHAB24-6 is the independent check.

### 3.2 E2: from depth sensor to camera, REHAB24-6 (`ml/results/e2/e2_summary.csv`)

These are leave-one-person-out accuracies over the 8 non-hold-out people at threshold 0.5. The tree rows use extra-trees on "stats" features. The summary file also gives subject-bootstrap 95% CIs; with 6–7 people they are wide (for example 49.6–80.5% for the lunge TCN on BlazePose 3D).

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

### 3.3 E3, earlier rounds: end to end on the hold-out people (`ml/results/e3/round_2026-12-06/`, `segmenter_sim_grid.csv`)

*This section records the rounds up to 6 Dec 2026. The current models and scores are in section 3.4.*

The hold-out people's whole videos go through the app's pipeline twin: rep segmenter, quality gating, preprocessing and the final shipped trees. The shipped model's training set was chosen by LOSO on the other people (`training_choice.csv`): REHAB-only for squat and abduction, UI-PRMD + REHAB for lunge.

| Exercise | Reps | Rep detection P / R | Rejected | End-to-end accuracy (sens. / spec.) | Accuracy with annotated windows |
|---|---|---|---|---|---|
| Squat | 40 | 0.98 / 1.00 | 0% | 50.0% (1.00 / 0.00) | 42.5% |
| Lunge | 45 | 1.00 / 0.93 | 2% | 53.7% (0.85 / 0.24) | 48.9% |
| Abduction | 41 | 0.95 / 1.00 | 0% | 73.2% (1.00 / 0.45) | 63.4% |

- Before tuning, the segmenter's hand-set thresholds gave F1 0.81 / 0.92 / 0.98 on the hold-out people; the tuned ones give 1.00 / 0.97 / 0.98.
- End-to-end accuracy is close to the accuracy with annotated windows, so automatic segmentation costs little.
- These are with the UI-PRMD form rules (below), which REHAB24-6's correct squats and abductions largely fail. Without them, squat was 52.5% (0.05 / 1.00) and abduction **95.1%** (0.95 / 0.95), 90.2% with annotated windows. Lunge is unchanged.
- The squat and lunge verdicts are the weak point. On these two people, squat errors are subtle and the model flags almost none, while lunge is close to chance even in LOSO (55%).

Squat uses the app's final verdict settings: threshold 0.6 and a depth rule (below). Before those changes it was 55.0% (0.10 / 1.00) end to end and 60.0% with annotated windows.

**Phone test (4 Dec 2026, `ml/results/phone/`).** One person did 10 good squats (deep, controlled) and 10 bad ones (too shallow, too fast), filmed by the iPhone mostly from the front. The first version of the app counted only 10 reps: the shallow ones never reached the counter's bottom threshold. Most of the bad reps went uncounted, and the model flagged 2 of the good ones (P = 0.52). The reason is that the two datasets disagree about what an incorrect squat is. In REHAB24-6 the incorrect squats are *deeper* than the correct ones (knee minimum median 64° vs 78°, AUROC 0.80; more trunk lean and heel movement). In UI-PRMD they are *shallower*. This is also why zero-shot transfer fails (26.5%). A model trained on REHAB24-6 therefore cannot flag a too-shallow squat. Three changes followed:
- **Shallow reps are counted** (`segmenter.shallow_deg` = 10°). A dip of at least 10° below the person's resting level that comes back up without reaching the bottom threshold is a repetition. Counting on REHAB24-6 squats: F1 0.99 → 0.97 (precision 0.93, recall 1.00); hold-out 0.99.
- **Depth rule** (`rules`: knee minimum > 130° is incorrect; cue "squat deeper"). Using only the 8 non-hold-out people, correct squats reach a knee minimum of at most 106.5° (app camera), 120.2° (camera 17) and 116.3° (camera 18), so the 130° limit does not depend on the hold-out people.
- **Squat threshold 0.6** (was 0.5). With the rule covering depth, the model flags only at high specificity: on REHAB24-6 LOSO, specificity is 0.97 at 0.6 (0.94 at 0.5).

Replaying the logged session through the pipeline twin (`scripts/45_replay_phone.py`) gives end-to-end accuracy **85%** (17/20; sensitivity 0.80, specificity 0.90). Every counted rep was judged correctly. 2 very small bobs were not counted, and 1 good rep was rejected because the ankles were lost at the bottom. There were 2 extra windows: one walking into place (rejected) and one after the set. Caveat: the threshold and the rule were set after seeing this session, so 85% is optimistic until a fresh session confirms it.

**Second phone test (4 Dec 2026, 13:37).** One session of 5 deep squats, and one in which the person stood still without squatting. The app judged the squats correctly, but it counted 6 "shallow reps" in the still session: landmark jitter bent the knee signal by 10–20° while the body did not move. A shallow rep now counts only if the mid-hip also goes down by at least 0.10 torso lengths (`segmenter.shallow_min_hip_drop`). The real too-shallow squats of the first test lowered the hips by 0.18–0.26 torso lengths, and the jitter windows by −0.13 to +0.01. A shallow squat that passes this check is incorrect (rule `if_shallow`, cue "squat deeper"): none of the 195 annotated REHAB24-6 squats or the 15 good phone squats was shallow. The hip check also improves counting on REHAB24-6, from F1 0.963 to 0.994 on the training people and from 0.988 to 1.000 on the hold-out people, with no real rep lost. A third test (14:46–14:48: standing still, 5 too-shallow squats, 5 deep squats) confirmed these fixes. It also showed a new false count: steps while walking into place bend the knees too, and 4 such windows passed the hip check (hip drop 0.23–2.66). These windows moved sideways by 0.34–1.60 torso lengths, while real shallow squats moved 0.02–0.13. A shallow rep therefore also needs at most 0.25 torso lengths of sideways hip movement (`segmenter.shallow_max_sideways`). Over all seven phone sessions (35 labelled reps), every judged rep is right, nothing is counted while standing still or walking, and end-to-end accuracy is 88.6% (sensitivity 0.87, specificity 0.90). The 4 misses are 2 bobs too small to count and 2 reps rejected while stepping into view. A fourth test (15:11–15:12) found two more problems.
- **A pose on an object.** Before the person was in view, ML Kit found a "person" on an object, on and off at about 10 frames a second, and the app counted 5 squats. Two fixes:
  - Time without a pose now counts as missing frames: gaps over 1.5 frame periods are filled with missing frames (`expand_time_gaps`), as the proposal's 20% rule intends. The camera path delivers only frames in which a pose was found.
  - A window whose skeleton jumps more than 0.2 torso lengths per frame (median mid-hip move; `max_pose_jump`) is not counted. The object's skeleton jumped 0.41 per frame, the person's 0.01–0.06.
- **Shallow squats counted as full reps.** Some too-shallow squats passed the counter's bottom threshold and the 130° rule (knee minimum 112–125°). A new rule judges a squat incorrect when the knee's range of motion within the rep is under 55° (`knee_range`). Correct REHAB24-6 squats from the app's camera move at least 57.9°, the phone's good squats at least 77°, and its too-shallow ones at most 49°.

The user asked that an object never get a skeleton at all. ML Kit always fits one to something, so the app now checks each pose before drawing or using it (`PoseGate`, `lib/core/vision/pose_gate.dart`; twin `ml/rehab/pose_gate.py`). The gate locks on after 5 consecutive frames whose body scale is at least 6% of the image's long side, at most 150 ms apart, with the mid-hip moving less than 0.25 body scales and the scale changing less than 30% between frames. While locked, it follows a pose that comes within 0.5 s of the last, moves less than 0.5 reference scales and keeps 0.5–2 times the reference scale; anything else unlocks it. The body scale is the largest of torso length, shoulder width and mean shin length. A squat shortens the torso in the image (from about 90 to 23 px at the bottom of a deep squat), but not the shoulders or shins. On the object stretch of the fourth test, the gate accepted 0 of 69 poses, against all 643 of the person's poses that followed. Elsewhere it drops only the first few frames while it locks on. One rep that was previously rejected while the person stepped into view (13:37) is now not formed at all, so the app's output is the same, but the scoring no longer counts it.

At that point (nine sessions, 46 labelled reps, before the depth standard changed; see below), every judged rep was right, and nothing is judged while standing still, walking or with no person in view. End-to-end accuracy is 87.0% (sensitivity 0.86, specificity 0.88). REHAB24-6 counting and the E3 hold-out results are unchanged. These rules were added after seeing the sessions they are tested on.

**Fresh test after all fixes (5 Dec 2026, 16:23; not used for tuning).** Two sessions: about 14 s with the camera on the room before stepping in, then 10 half squats; then 5 deep squats.
- **Counting:** 15 of 15 squats were counted, and nothing was counted from the room or while stepping in. The person gate worked as intended.
- **Deep squats:** the 5 deep squats (knee minimum 24–35°) were judged correct.
- **Half squats:** the 10 half squats were also judged correct. They reached a knee minimum of 87–99° with 56–69° of knee motion.

The person exercising meant the half squats as too shallow. Under the depth standard the app used at the time, which came from REHAB24-6, they counted as correct.

**Depth standard changed to UI-PRMD's (5 Dec 2026).** The proposal names the four UI-PRMD exercises, and UI-PRMD defines the deep squat (Vakanski et al. 2018, Table 1). Correct: "Subject bends the knees to descend the body toward the floor with the heels on the floor, the knees aligned over the feet, the upper body remains aligned in the vertical plane". Non-optimal: "Subject does not maintain upright trunk posture, unable to squat past parallel, demonstrates knee valgus collapse or trunk flexion greater than 30°". The app now applies the depth part of this as a rule. A squat is incorrect (cue "squat deeper: hips below your knees") unless the hips go below the knees at the bottom of the rep. The measure is `hip_below_knee`: the maximum over the rep of mid-knee height minus mid-hip height, in torso lengths, in the normalised frame whose y axis is the standing trunk. All 90 correct UI-PRMD deep squats pass (0.51–0.94).

The rule replaces the three REHAB24-6-based depth rules, which it covers: a squat that never reaches parallel fails. The other parts of the definition are not used as rules:
- **Trunk flexion over 30°:** 49% of UI-PRMD's own correct squats exceed 30° by the app's trunk-lean measure, so the measures differ.
- **Knee valgus:** the knee-to-ankle width ratio does not separate correct from incorrect squats in either dataset.
- **Heels on the floor:** not an error in Table 1, and not measurable from the landmarks (see below).

The rule was checked on the phone sessions:
- **Fresh session:** the 10 half squats measure −0.46 to −0.41 (hips above the knees) and the 5 deep squats +0.16 to +0.37.
- **Relabelled squats:** four earlier squats labelled good do not go past parallel, so they were relabelled incorrect under this standard. Two were half squats (knee minimum 86–95°, hips 0.45–0.68 torso lengths above the knees), and two stopped exactly at parallel (−0.01 and 0.00). These labels follow the rule's own measure, which the replay result below should be read with.
- **Replay:** over all 11 phone sessions (61 labelled squats), the Dart pipeline and the Python twin agree. There are no false alarms, no missed incorrect squats and no reps counted without a squat. End-to-end accuracy is 90.2% (sensitivity 0.92, specificity 0.88).

The cost is REHAB24-6. Its correct squats are moderate: only 6–7% go past parallel, on motion capture as well as on camera landmarks. Under UI-PRMD's standard the app therefore marks nearly all of them incorrect. On the in-app clip test, squat accuracy against REHAB24-6's labels moves from 42.5% (sensitivity 0.10, specificity 0.75) to 40.0% (sensitivity 0.80, specificity 0.00). The two datasets define a correct squat in contradictory ways, so no single depth standard can satisfy both. The app follows the dataset the proposal is built on.

**All four exercises follow UI-PRMD's standard (5 Dec 2026; `ml/scripts/48_uiprmd_standard.py`, `ml/results/uiprmd_standard/`).** Lunge, sit-to-stand and abduction now get rules from UI-PRMD's Table 1 in the same way as the squat. Each criterion that the 12 joints can measure is set at the tightest round bound that every correct UI-PRMD rep passes. Bounds on trunk lean or tilt are also kept no tighter than REHAB24-6's correct camera reps allow (at least 91% pass), because a phone camera measures them less exactly than Kinect. The features are computed from the normalised positions (`rehab.cues.position_features`, `preprocess.dart positionPeaks`).

| Exercise | UI-PRMD: non-optimal when… | App rule (incorrect when broken) | Correct UI-PRMD reps |
|---|---|---|---|
| Deep squat | "unable to squat past parallel" | hips below the knees (`hip_below_knee` > 0) | 0.51–0.94 |
| | "trunk flexion greater than 30°" | trunk ≤ 65° from the standing trunk | ≤ 62.8° |
| Inline lunge | "unable to maintain upright trunk posture" | trunk lean ≤ 25°; sideways tilt ≤ 15° | ≤ 21.7°; ≤ 10.0° |
| | "lateral deviation in forward step" | front foot moves ≤ 1.15 torso lengths sideways | ≤ 0.86 |
| Sit-to-stand | "unable to maintain upright trunk posture" | trunk lean ≤ 40° | ≤ 38.9° |
| | "uses arms … to stand" | lower wrist ≥ 0.15 torso lengths above the pelvis, 10th percentile over the rep (not in the lap or pushing off; first set at 1.0 on the minimum, see below) | ≥ 1.10 |
| | "shifts weight to one leg" | mid-hip within 0.55 torso lengths of mid-ankle, sideways | ≤ 0.52 |
| Shoulder abduction | "less than 160° of abduction" | arm angle (elbow–shoulder–hip) ≥ 150° | ≥ 150.9° |
| | keeps "the elbow … straight" (description) | elbow ≥ 135° while the arm is raised (shoulder ≥ 120°; first measured over the whole rep, see below) | ≥ 148.7° |
| | "unable to maintain upright trunk posture" | trunk lean ≤ 20°; sideways tilt ≤ 10° | ≤ 7.4°; ≤ 3.9° |
| | "head in neutral position" | head tilts ≤ 27° sideways and ≤ 21° forward about the shoulders | ≤ 26.7°; ≤ 20.1° |

**Head and toes.** Step direction and head position need points beyond the 12 joints. ML Kit gives the nose and the toes (foot index); UI-PRMD's Kinect gives the head and toes, and REHAB24-6's BlazePose the same as ML Kit. They now go through the same gap filling, filter and body frame as the joints (`preprocess_rep(extra=)`, `preprocessRep(extra:)`), but they are not model input, so no model changes.
- **Reliability:** a point hidden in more than 20% of a rep's frames is not used, and its rules are skipped (for example, feet out of view).
- **Measuring change:** head and foot movements are measured as changes from the start of the rep, so it does not matter that ML Kit's nose and Kinect's head are different points on the head.
- **Tests:** a Dart test checks that extra points come out exactly where the joints do. The phone log now records them, so the next phone test can check these rules.

Criteria not used, or not used literally:
- **Knee valgus (squat, sit-to-stand):** the app films these from the side, where the knees moving inward cannot be seen. Even UI-PRMD's front-view Kinect does not separate correct from incorrect reps by the knee-to-ankle width ratio.
- **No separation of correct from incorrect UI-PRMD reps:** lunge rear knee to the floor (correct reps reach as low as incorrect ones), abduction arm out of its plane.
- **Squat trunk flexion at a literal 30°:** UI-PRMD's own correct squats bend the trunk up to 62.8° from the standing trunk (half exceed 30°), so the bound is 65°, the tightest they all pass. It is measured from the standing trunk rather than the camera's vertical, so camera tilt does not matter.
- **Sit-to-stand "pelvis rises 5° or more":** it is measurable on Kinect (correct reps ≤ 12.2°). From the app's side camera, though, the hip line lies along the noisy depth axis. Correct REHAB24-6 squats seen from the side reach 17° at the 95th percentile, so the rule would flag good reps.
- **Heels on the floor** (in UI-PRMD's description of a correct squat, not in its list of errors): first checked as the ankle rising ≤ 0.2 torso lengths above the toes (correct UI-PRMD ≤ 0.15), then removed after the 5 Dec phone test. The ankle rises above the toe as the shin tilts forward, so the measure grows with depth: on the phone, correct deep squats with the heels down reached 0.13–0.24 and shallow ones 0.04–0.06, and the rule flagged good deep squats. BlazePose's heel point does no better: heel above toe reaches 0.18 in correct REHAB24-6 squats and 0.18 in incorrect ones. The demo still shows "heels stay on the floor" as part of the correct form.
- **Abduction at a literal 160°:** a third of UI-PRMD's own correct reps measure below 160° with the app's angle, so the bound is 150°.

Effects:
- **UI-PRMD:** no correct rep fails any rule. The rules flag 13 / 90 incorrect squats, 27 / 51 lunges, 61 / 84 sit-to-stands and 59 / 63 abductions. The E1 model already flags all but one of them; the head rules catch one abduction it missed (abduction at threshold 0.5: 98.4% → 99.2%). Otherwise E1 accuracy is unchanged (85.1% tuned, 88.8% at 0.5). What the rules add is the explicit standard, and a cue that names the broken criterion:
  - "Step straight forward, feet in line";
  - "Keep your head straight";
  - "Keep your body upright";
  - "Don't lean to the side";
  - "Cross your arms on your chest; don't push off with your hands";
  - "Keep your weight on both legs";
  - "Raise your arm higher";
  - "Keep your elbow straight".
- **REHAB24-6 (camera, all people):**
  - Lunge: 77 / 78 correct reps pass, and 17 / 96 incorrect fail.
  - Abduction: only 14 / 90 correct reps pass, because its correct abductions are lower (median arm angle 139°; 21 / 90 reach 150°). This is the same disagreement between the datasets as for squat depth.
  - Effect on the hold-out people (E3, Python twin): abduction 95.1% → 73.2% (sensitivity 1.00, specificity 0.45), squat 52.5% → 50.0%, lunge 53.7% (56.1% with the lunge threshold of 0.65, below).
- **App how-to text:** it now states the standard, e.g. "squat down until your hips are below your knees" and "start seated with your arms crossed on your chest".
- **Demo before every exercise** (`lib/features/rehab/form_demo.dart`): the start screen shows the phone placement, an animated stick figure doing the exercise correctly with a checklist, and one animated figure per mistake the app checks, labelled with the words of its cue.
- **Rule-checking tests:** `test/core/aqa/cue_engine_test.dart` and `ml/tests/test_rules.py`.

**Phone test of all four exercises (5 Dec 2026, 20:59–21:14).** One person did each exercise once. Most errors came from how the person was framed, not from the verdicts:
- **Squat (21:10, 10 reps):** reps 1–3 and 9 were deep and judged correct. Reps 4–5 were done turned about 45° towards the phone and did not reach parallel; reps 8 and 10 were fast and stopped at about 80° of knee bend. Rep 6 was a false shallow rep while the person turned round (hip drop 0.14 torso lengths). The heel rule flagged two deep squats with the heels down (above).
- **Lunge (21:12, 5 reps):** 4 judged incorrect: one by the trunk rule (30°), three by the model with P = 0.57–0.62.
- **Sit-to-stand (21:13, 3 stands):** the wrists stayed at hip level (arms not crossed), so all were flagged "cross your arms", correctly by the standard. The ankles were tracked at confidence 0.4–0.6, so 2 reps were rejected for gaps.
- **Abduction (21:14):** the hips were at the bottom edge of the picture (confidence 0.1–0.3), so every rep was rejected as missing joints.

Changes made:
- **Heel rule removed** (above).
- **Shallow rep needs a hip drop ≥ 0.16 torso lengths** (was 0.10): real shallow squats in all phone sessions dropped ≥ 0.18, the turning window 0.14. The phone replay (11 sessions, 61 squats) is unchanged at 90.2%.
- **Lunge threshold 0.65** (was 0.5): on UI-PRMD's out-of-fold predictions with the rules, accuracy is 78.2% at 0.5 (sensitivity 0.78, specificity 0.76) and 83.8% at 0.65 (0.71 / 0.96); 0.6–0.7 give 83.8–84.7%. The phone lunges flagged at 0.57–0.62 now pass. E3 lunge (hold-out people, Python twin): 53.7% → 56.1% (sensitivity 0.35, specificity 0.76). This threshold was chosen after seeing the phone test and the E1 results, so it is reported as a revision.
- **Framing hints** (`lib/core/aqa/framing.dart`): when the joints the exercise needs are out of view for over 1 s, the banner names the parts ("The phone can't see your hips and feet. Step back or move the phone."). When a side-view exercise (squat, lunge, sit-to-stand) is done facing the phone, the banner says "Turn side-on". The measure is shoulder width over torso length in the image, the median over the last second; it is above 0.45 when facing the phone. Side-on is 0.1–0.25 and the 45° turned squats 0.57. Abduction, filmed from the front, gets "Face the phone" below 0.35.

**Second phone test of all four exercises (5 Dec 2026, 23:29–23:35).** The person tried to do every rep correctly.
- **Squat (16 reps):** the first 35 s were done facing the phone, the rest side-on. Depth varied from rep to rep: 4 reps stopped at a knee angle of 83–90° and 4 more at 51–73° without the hips reaching the knees, so "squat deeper" was right for them. Side-on reps that passed bent the knee to 45–49°. Two reps were rejected because the ankles were not seen. One deep rep was flagged by the model alone (P = 0.64).
- **Lunge (6 reps):** 5 correct; 1 flagged by the model (P = 0.76).
- **Sit-to-stand (10 reps):** 5 were rejected because the ankles were hidden while seated. Of the 5 judged, the rule "hands" failed all of them. In two, the elbows were straight and the wrists at hip level (arms not crossed). In one, both arms were crossed, but the wrists read 0.6–0.8 torso lengths above the pelvis (lowest 0.28), below the 1.0 bound.
- **Abduction (5 reps):** 4 full raises (170°) were flagged, 3 by the elbow rule. The elbow was straight at the top (163–173° on the image), but it read 82–132° for a moment while the arm swung past 70–100°.

Changes made:
- **Sit-to-stand hands bound 0.15** (was 1.0). UI-PRMD's correct reps hold the hands near the shoulders (≥ 1.07). On the phone, arms crossed on the chest read 0.28–0.8, and hands in the lap or pushing off at most 0.02. Every correct UI-PRMD rep still passes. The rule now catches 1 of 84 incorrect UI-PRMD reps (36 at 1.0), but the model already flags all of them on UI-PRMD, so E1 is unchanged.
- **Abduction elbow measured while the arm is raised** (shoulder ≥ 120°; `RAISED_SHOULDER_DEG`, `raisedShoulderDeg`). Correct UI-PRMD reps: ≥ 148.7°, all pass. REHAB24-6 camera correct reps failing the rule: 7 → 3 of 90.
- **Abduction threshold 0.65** (was 0.5). The deployed abduction model is trained on REHAB24-6, whose correct abductions are lower (median 139°). It gave full raises that pass every UI-PRMD rule P = 0.45–0.60. On the hold-out people, model + rules is 73.2% at every threshold from 0.5 to 0.7, because the rules decide those reps; the model alone falls from 95.1% (0.5) to 82.9% (0.65).
- **Sit-to-stand is judged by its rules alone** (`model_verdict: false` in the spec). Its model is trained on UI-PRMD's Kinect data only, because REHAB24-6 has no sit-to-stand, so it was never checked on camera landmarks. On the phone it gave all 8 judged reps over two sessions P = 0.70–0.82, including the rep with arms crossed that passes every rule, so it cannot tell good from bad there. Its P is still computed and logged, and its UI-PRMD (E1) result stands as the model evaluation.

Replayed through the Dart pipeline with these settings, the session gives: abduction 4 full raises correct and the half raise incorrect ("raise your arm higher"); sit-to-stand the crossed-arm rep correct and the 4 with hands down incorrect. The squat replay over 11 sessions stays at 90.2%. These settings were chosen after seeing these sessions, so they are revisions, and a fresh session is the real check.

**Third phone test (6 Dec 2026, 00:18–00:21).** Every rep was judged (none rejected), and every exercise was filmed from the right side.
- **Squat:** 4 / 6 correct. The 2 incorrect reps did not go past parallel (knee 98° and 68°).
- **Lunge:** 6 / 7 correct. One was flagged by the model alone (P = 0.66, threshold 0.65).
- **Sit-to-stand:** 4 / 4 correct, judged by the rules. The model gave all four P = 0.76–0.78, which supports judging it by rules alone.
- **Abduction:** 5 / 5 correct. Arm 160–166°, elbow 157–162° while raised.

The sit-to-stand hands rule passed two crossed-arm reps by only 0.01–0.03, because the minimum caught a moment when the crossed wrists dipped. The measure is now the 10th percentile of the lower wrist's height over the rep. On the phone, crossed arms read 0.22–0.39 and hands in the lap or pushing off −0.22 to 0.03. Correct UI-PRMD reps read ≥ 1.10. The cost: the one UI-PRMD incorrect rep whose hands drop below the pelvis is low for only 3–4 of its 100 frames, and the percentile misses it (the minimum caught it). A short smoothing filter (running median of 5 frames, then the minimum) would keep it, but on the phone it barely widens the margin (crossed 0.17, hands down 0.02). E1 is unchanged: the UI-PRMD model flags that rep anyway. On the phone, where sit-to-stand has no model verdict, a push-off shorter than a tenth of the rep is not caught.

The `knee_range` rule is less safe on ML Kit than on MediaPipe. On MediaPipe it flags none of the 40 hold-out squats. On the app's own ML Kit landmarks (clip test), 5 of the 20 correct hold-out squats move less than 55° (37–47°), so the rule flags them. This is part of the low specificity (0.75) of squat in the clip test.

**On-phone latency (E3a).** The app's benchmark (Settings › Developer › Run latency benchmark; iPhone 14 Plus, 100 reps per exercise, run twice; `ml/results/e3/latency_*.json`) gives, on 20 Dec 2026, a median of 1.42–6.02 ms per rep for the trees, 0.70–1.60 ms for the int8 TCN and 0.76–1.67 ms for the float32 TCN, with a p95 of at most 15.93 ms; the first of the two runs, started as the phone was unlocked, was the slower one for every model (the 5 Dec trees-only benchmark gave 1.33–1.45 ms). The live monitoring over 63 real reps gives 2.2 ms median and 4.0 ms p95 for the whole verdict step (preprocessing, features, trees, rules), of which the model takes 1.6 ms. The target is under 50 ms per rep, so it is met by a wide margin.

**E3 in the app itself (clip test).** The 6 hold-out videos were also run through the Flutter app on the iPhone, frame by frame: ML Kit pose, then the app's segmenter, preprocessing, trees and rules (`lib/core/aqa/clip_runner.dart`, scored by `ml/scripts/47_clip_results.py`).

| Exercise | Reps counted | Verdict accuracy | Sensitivity | Specificity | Same verdict as the Python twin on MediaPipe |
|---|---|---|---|---|---|
| Squat | 40 / 40 | 42.5% | 0.10 | 0.75 | 85% |
| Lunge | 40 / 45 | 82.5% | 0.95 | 0.68 | 69% |
| Abduction | 41 / 41 (+2 extra) | 78.0% | 0.90 | 0.65 | 83% |

On the same frames, ML Kit and MediaPipe give similar joint angles: mean absolute difference 2.9–4.3° in 2D and 4.2–5.4° in 3D, correlation 0.83–0.93 (2D) and 0.70–0.91 (3D). The squat stays the weak point: the REHAB24-6-trained squat model misses most incorrect squats with either pose model. Lunge comes out better on ML Kit than on MediaPipe (53.7%), and abduction worse (95.1%). With 2 people these differences are within chance. The clip test was run before the UI-PRMD form rules for lunge and abduction (5 Dec 2026). With them, the abduction result is expected to fall as in the Python twin (95.1% → 73.2%); the clip test should be re-run on the phone.

### 3.4 Models chosen on camera data (14 Dec 2026)

**What changed and why.** Until 6 Dec the app's settings were chosen on Kinect data, its thresholds were set by hand after phone tests, and hand-written rules could overrule the model. In the E3 pipeline the rules lowered abduction from 95.1% to 73.2%. In this round the model alone decides the verdict (squat was changed back to its rules at the end, below), and the model is chosen for each exercise on camera data. The change to "the model decides" was made after seeing those hold-out results.

**Method** (`ml/scripts/50_camera_select.py`, `ml/results/camera_select/`). The tree and TCN candidates were compared by nested leave-one-person-out cross-validation on the REHAB24-6 development people (7, 6 and 7 people for squat, lunge and abduction). Settings, training source and threshold were chosen in the inner folds. The criterion was fixed beforehand: balanced accuracy at 0.5, replacing the model in the app only if it improves. The sensitivity-favouring threshold is used only if it costs at most 2 points of accuracy; it cost more for every exercise, so all thresholds are 0.5. The TCN grid covered 24 and 48 filters, kernels 5, 7 and 9, and dropout 0.3 and 0.5. Scores are averages over 5 single models, because the app runs one model, not an average of five.

| Exercise | Model | Accuracy (95% CI) | Balanced accuracy | Sensitivity | Specificity | AUROC |
|---|---|---|---|---|---|---|
| Squat | Previous trees | 80.0% (67.0–91.9) | 68.0% | 0.42 | 0.94 | 0.77 |
| | Re-tuned trees | 76.0% (58.6–89.2) | 66.2% | 0.45 | 0.87 | 0.77 |
| | **TCN (chosen)** | 73.9% (64.7–82.6) | **69.2%** | 0.59 | 0.79 | 0.83 |
| Lunge | Previous trees | 55.4% (46.2–66.2) | 52.3% | 0.73 | 0.32 | 0.55 |
| | Re-tuned trees | 52.9% (48.4–58.0) | 48.6% | 0.78 | 0.20 | 0.52 |
| | **TCN (chosen)** | 70.4% (56.3–83.6) | **72.2%** | 0.60 | 0.84 | 0.74 |
| Abduction | **Previous trees (kept)** | 80.2% (59.6–98.1) | **80.2%** | 0.81 | 0.80 | 0.86 |
| | Re-tuned trees | 78.1% (61.6–94.1) | 78.0% | 0.75 | 0.81 | 0.84 |
| | TCN | 71.4% (60.3–83.4) | 71.2% | 0.62 | 0.80 | 0.77 |

- **Lunge** gains 15 points of accuracy. The previous trees were below always answering "incorrect", the majority class (57.4%).
- **Squat** is close. The TCN wins by 1.2 points of balanced accuracy, far inside the confidence intervals, and has 6 points less accuracy. Always answering "correct" already scores 73.5%.
- **The lunge TCN** was trained on UI-PRMD, then REHAB24-6 motion capture, then camera landmarks, as the proposal describes. The squat TCN did best on camera data alone.
- The final TCNs have 36,521 (squat) and 27,641 (lunge) parameters, and 62 and 53 KB as int8 files.

**Sit-to-stand** (`ml/scripts/51_sit_to_stand.py`). REHAB24-6 has no sit-to-stand, so camera error was simulated: the difference between motion capture and BlazePose on the other exercises was added to UI-PRMD reps. The previous model scores 90.7% on clean UI-PRMD but 50.1% on simulated camera reps, no better than chance. A model that uses only the 9 joint angles and is trained with simulated error scores 88.1% clean and 83.2% simulated (sensitivity 0.80, specificity 0.86). The limit fixed beforehand was 88.7% clean; it was relaxed by 0.6 points after seeing these results, because the only models above it failed on simulated camera data. The 83.2% has not been checked on real camera data.

**E3 with the new models** (`ml/scripts/53_score_e3.py`, `ml/results/e3/e3_summary.csv`). The models and settings were frozen (`frozen_models_2026-12-14.sha256`) and scored once on hold-out people 5 and 7 with the Python twin of the app:

| Exercise | Reps scored | Accuracy | Sensitivity | Specificity | 6 Dec round, with rules | Earlier models without rules, at 0.5 |
|---|---|---|---|---|---|---|
| Squat | 40 of 40 | 60.0% | 0.20 | 1.00 | 50.0% | 52.5% |
| Lunge | 41 of 45 | 85.4% | 0.90 | 0.81 | 56.1% | 53.7% |
| Abduction | 41 of 41 | 95.1% | 0.95 | 0.95 | 73.2% | 95.1% |

- The abduction model is the same as before; its gain comes only from removing the rules and returning the threshold to 0.5. Because that decision drew on these same people, 95.1% is not independent evidence. The lunge gain comes from the new model.
- Squat catches only 4 of 20 incorrect reps.
- With 2 people who had been viewed in earlier rounds, these numbers are rough and not a first look.

**E3 in the app itself, new version** (clip test on the iPhone 14 Plus, 14 Dec 2026; `ml/results/e3/clip_e3_summary.csv`). The same 6 hold-out videos were run through the installed app, with ML Kit instead of MediaPipe:

| Exercise | Judged by | Reps counted | Accuracy | Sensitivity | Specificity | 5 Dec version |
|---|---|---|---|---|---|---|
| Squat | form rules | 36 / 40 | 41.7% | 0.88 | 0.00 | 42.5% |
| Lunge | TCN | 40 / 45 | **87.5%** | 0.95 | 0.79 | 82.5% |
| Abduction | trees | 41 / 41 (+2 extra) | 80.5% | 0.90 | 0.70 | 78.0% |

- **Lunge** holds up in the app: 87.5%, against 85.4% in the Python twin, with the same verdict on 92% of reps.
- **Abduction** is lower in the app (80.5%) than in the Python twin (95.1%). The model is the same, so the difference comes from ML Kit's landmarks.
- **Squat** fails every correct REHAB24-6 squat, as expected from the opposite depth standards.
- **Four squats were not counted** because ML Kit's skeleton stayed frozen in a standing pose for about 30 s of one video. The same frames were tracked correctly on 5 Dec, so the tracking is not fully repeatable.
- **The app's models match Python.** Given the phone's own preprocessed reps, Python gives the same TCN verdict on every squat and lunge rep (largest probability difference 0.02).

**Squat on the phone recordings** (`ml/scripts/54_squat_phone_check.py`, `ml/results/phone/squat_check_2026-12-14.txt`). As a sanity check, not for tuning, the 61 labelled phone squats were replayed. 55 were judged: 33 incorrect and 22 correct.

| What decides | Incorrect squats caught | Correct squats passed | End-to-end accuracy |
|---|---|---|---|
| TCN (chosen above) | 33 / 33 | 0 / 22 | 54.1% |
| Previous trees, 0.5 | 0 / 33 | 13 / 22 | 21.3% |
| Depth and trunk rules alone | 33 / 33 | 22 / 22 | 90.2% |

The TCN marks every squat incorrect. The likely cause is the label conflict described in section 3.3. In the REHAB24-6 development data the incorrect squats are the deeper ones (median smallest knee angle 64°, against 75° for correct ones), while UI-PRMD and the app require the hips to go below the knees. A model trained on these camera labels therefore treats a good deep squat as an error, and more training on the same labels cannot fix that. The 90.2% of the rules is optimistic, because the rules were set on these recordings.

**Squat is judged by its form rules.** One alternative was tested: a model that follows the right standard, trained on UI-PRMD with the sit-to-stand recipe unchanged (`ml/scripts/55_squat_standard.py`).

| What decides | UI-PRMD, clean | UI-PRMD, simulated camera | Phone recordings (end to end) | Hold-out people (E3) |
|---|---|---|---|---|
| Form rules | 57.2% (0.14 / 1.00) | 57.4% (0.16 / 0.99) | **90.2%** (22 of 22 correct passed) | 50.0% (1.00 / 0.00) |
| UI-PRMD angle model | 87.8% (0.91 / 0.84) | 83.9% (0.92 / 0.76) | 54.1% (0 of 22 correct passed) | not scored |
| Camera-trained TCN | not scored | not scored | 54.1% (0 of 22 correct passed) | 60.0% (0.20 / 1.00) |

Sensitivity and specificity are in brackets. Both models reject every good squat on the phone, so the app uses the rules, and the TCN's score is only logged. This choice was made after seeing the phone recordings and departs from the criterion fixed beforehand, which chose the TCN. The rules check two things, depth and trunk flexion. They catch only 14% of UI-PRMD's scripted incorrect squats, so a "correct" verdict means "deep enough and not bent too far forward", not "free of every error".

The UI-PRMD angle model is also a warning for sit-to-stand, which uses the same recipe: 83.9% with simulated camera error did not carry over to the phone. The sit-to-stand score of 83.2% may not either.

## 4. Limitations

- Squat is judged by depth and trunk rules, not by a learned model, and its 90.2% comes from one person's recordings on which the rules were set. Against REHAB24-6's labels, which follow the opposite depth standard, the rules score 50.0% (section 3.4).
- The phone recordings are the author's own sessions with the app. They were used in early December to set rules and thresholds, and on 14 Dec only as a check. They are not a study with participants.

- UI-PRMD and REHAB24-6 errors are deliberate errors by healthy volunteers, not patients.
- E2 and E3 cover 3 exercises; sit-to-stand is evaluated only on UI-PRMD, clean and with simulated camera error.
- E3 has two people (126 reps), already viewed in earlier rounds, so its numbers are rough. The squat result shows that this model is not reliable for new people.
- The E1 tree numbers are somewhat optimistic because the design choices were explored on the same folds.
- ML Kit and MediaPipe agree to within about 3–5° on joint angles (clip test), but verdicts differ on 15–31% of the hold-out reps. The models were trained on MediaPipe landmarks, so the app's ML Kit input is a domain shift.
- The form rules, which decide the squat verdict and can supply the cue elsewhere, follow UI-PRMD's standard, which REHAB24-6's correct squats (6–7% past parallel) and abductions (23% reach 150°) do not meet. The app's instructions teach UI-PRMD's form, so for lunge and abduction a cue and a verdict can follow different standards.
- A joint four-exercise model gave no significant gain: joint trees 86.8% vs 87.3% (p = 0.61), joint TCN 81.1% vs 82.4% for the per-exercise TCN (p = 0.72).

## Appendix: reproducing the numbers

All heavy runs: Mac mini, `~/felicia/rehablens-ml`, env `.venv`.

```
python scripts/10_run_e1.py --models small_trees --canonical --select accuracy --tag v5_small_trees   # E1 shipped model
python scripts/10_run_e1.py --models rules,random_forest --inner-k 0 --seeds 5 --tag v8_lopo_all            # E1 re-runs, revised nested CV
python scripts/10_run_e1.py --models tcn --canonical --delta --tcn-grid v3 --select auroc --inner-k 0 --seeds 2 --tag v8_lopo_all
python scripts/11_summarise_e1.py --tag v8_compare --reference small_trees   # v8_lopo_all + the small trees of v7_lopo
python scripts/16_run_distill.py --exercises <ex> --tag v4_distill                                      # E1 distillation
python scripts/13_e1_figures.py                                                                         # E1 table + figures
python scripts/20_extract_blazepose.py --workers 6                                                      # REHAB24-6 landmarks (.venv-mp)
python scripts/22_blazepose_quality.py ; python scripts/24_fit_z_scale.py                              # quality, depth scale
python scripts/31_segmenter_sim.py                                                                      # segmenter tuning
python scripts/32_cue_ref.py --spec <app>/assets/models/preprocess_spec.json                            # cue ranges
python scripts/40_run_e2.py                                                                             # E2
python scripts/42_final_model_e3.py --out <app root> ; python scripts/35_tree_fixtures.py --out <app root>   # final model, E3b
python scripts/48_uiprmd_standard.py --tag v7_lopo                                                       # UI-PRMD form rules on the datasets
python scripts/50_camera_select.py run --family shipped,trees,tcn ; python scripts/50_camera_select.py seeds --family shipped,trees,tcn ; python scripts/50_camera_select.py summary   # model choice (3.4)
python scripts/51_sit_to_stand.py --export <app root>                                                    # sit-to-stand (3.4)
python scripts/52_export_camera.py --out <app root> ; python scripts/35_tree_fixtures.py --out <app root>   # export the chosen models
python scripts/53_score_e3.py --app <app root>                                                           # E3 (3.4)
python scripts/54_squat_phone_check.py --app <app root> --logs <logs> --labels <labels.json>             # squat check (3.4)
python scripts/55_squat_standard.py --app <app root> --logs <logs> --labels <labels.json>                # squat: rules or a UI-PRMD model (3.4)
```
