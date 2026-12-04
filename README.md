# Implementation plan: on-device rehab AQA (proposal → working system)

> All paths below are relative to [`rehab-aqa/`](rehab-aqa/). The app's own run instructions are in [rehab-aqa/README.md](rehab-aqa/README.md); the file-by-file change list is in [rehab-aqa/docs/EDIT_PLAN.md](rehab-aqa/docs/EDIT_PLAN.md).

## Context

The proposal (Felicia Sia Xin Rou, supervised by Wai Lam Hoo, UM) describes a phone system with these parts:
1. A shared preprocessing pipeline that turns Kinect, mocap and BlazePose skeletons into a 100×45 tensor per repetition.
2. A temporal CNN with fewer than 80k parameters that classifies each rep as correct or incorrect. It must beat the DeepRehabPile results on UI-PRMD (78.8% mean, 71.3% inline lunge) using the same folds.
3. A measure of how much accuracy is lost when moving from depth sensors to BlazePose, using REHAB24-6.
4. A Flutter iOS app that runs the int8 model on the phone, gives a verdict and cue after each rep, logs ROM, and needs under 50 ms per rep.

**What the repo has today.** `rehab-aqa/` is a Flutter app adapted from an earlier fitness-coach app (package name `ryo`).
- Cleanup (Part A of `docs/EDIT_PLAN.md`) is done: Firebase and Gemini are gone. It has **not been compiled since**.
- `ml/` is empty. No classifier, preprocessing, local storage or tflite exists yet.
- `rep_detector.dart` (1,656 lines) still holds gym presets and Gemini-era `ApiTrigger` logic.
- `vision_engine.dart` computes angles from raw ML Kit landmarks and still contains `SegmentationMaskData`.
- `local_coach.dart` is a stop-gap: it gives rule cues in place of the model.
- Tools on this machine: Flutter at `/Users/a1357/flutter/bin/flutter`, and Python 3.13 from anaconda.

`docs/EDIT_PLAN.md` already lists *what* to change, file by file. This plan adds *how* and *in what order*. It gives exact interfaces, formulas, fixes for pitfalls the proposal leaves unresolved, a done-check for every step, and a schedule week by week. Where the two disagree, this plan wins, and the reason is given each time.


## Status (4 Dec 2026, week 2 of 28)

| Phase | State |
|---|---|
| 0. App builds | Done, and runs on the iPhone (signed with a personal team). |
| 1. Data and EDA | UI-PRMD and REHAB24-6 loaders, tests and EDA questions i–iv done. DeepRehabPile: one LITEMV fold reproduced (72.2%); **the full re-runs (1.2) are still open.** |
| 2. Preprocessing and parity | Done, including quality gating, `z_scale`, canonical side, delta channels and the tree features. Dart and Python agree (parity, model-input and tree fixtures). |
| 3. Models and E1 | Done for the shipped model: **small trees, 87.3% mean / 72.2% lunge** (meets both E1 targets), ≤ 51k nodes. Distilled TCN 80.7% (did not help). Open: DeepRehabPile re-runs, ablations (1.3), joint TCN (1.4). |
| 4. E2 | Done (`ml/results/e2/`): camera cost, 2D vs 3D, zero-shot and fine-tune for trees and TCN. |
| 5. App integration | Done: new RehabLens app (4 presets, segmenter, trees in Dart, cues EN/MS, sqflite storage, monitoring, results with replay, progress charts, settings). Gym-era code deleted. |
| 6. Export and E3 | Final trees exported; E3b done on the hold-out people (pipeline twin). **Open: E3a latency on the iPhone (benchmark is in the app), ML Kit vs MediaPipe check.** |
| 7. Report | Draft in `rehab-aqa/docs/REPORT_DRAFT.md` with all offline numbers; latency and demo video still to add. |

The full list of what is left, and the order to do it in, is in [Remaining work and execution plan](#remaining-work-and-execution-plan-3-dec-2026).

First E1 baseline numbers (23 folds, mean over exercises): Random Forest 80.2% accuracy / 0.90 sensitivity at threshold 0.5, rules 74.7% / 0.67. At the sensitivity-favouring threshold, Random Forest gives 73.4% / 0.97. A simple Random Forest already passes the 78.8% published mean (but not the 71.3% inline-lunge target: 68.5%), so the TCN's case rests on sensitivity, the parameter budget and the phone results as well as accuracy.

### E1 update (3 Dec 2026): 90.1% mean accuracy

Run on the office Mac mini (`ssh offices-mac-mini`, working folder `~/felicia/rehablens-ml`, env `.venv`, Python 3.11). Accuracy at threshold 0.5, mean over the folds of each exercise, from `ml/results/e1/compare_v3/summary.csv`:

| Model | Squat | Lunge | Sit-to-stand | Shoulder abd. | **Mean** | Sens. | Spec. | Params |
|---|---|---|---|---|---|---|---|---|
| Published best, LITEMV [7] | | 71.3 | | | 78.8 | | | 78,266 |
| Rules | 75.0 | 61.1 | 77.0 | 85.7 | 74.7 | 0.67 | 0.83 | – |
| Random Forest (9 angles) | 87.8 | 68.5 | 75.5 | 88.9 | 80.2 | 0.90 | 0.71 | – |
| TCN v1 (main run) | 75.6 | 60.2 | 80.8 | 73.8 | 72.6 | 0.68 | 0.76 | <80k |
| TCN v2 | 82.8 | 69.4 | 86.9 | 90.5 | 82.4 | 0.81 | 0.85 | 36–43k |
| **Feature trees v3** | **90.0** | **79.2** | **91.3** | **100.0** | **90.1** | 0.93 | 0.88 | trees, not <80k |

v3 95% CI (bootstrap by person): 84.5–95.6%. Wilcoxon over the 23 paired folds, v3 vs each other model: accuracy p_holm ≤ 0.006 for all four.

What changed (each per repetition and label-free, so the app can do the same live):
1. **Canonical working side** (`rehab/canonical.py`). In UI-PRMD inline lunge, subject s01 leads with the left leg and the other five people with the right. Reps are mirrored so the front leg is always the right one (judged from which ankle is further forward). Shoulder abduction uses the arm with the larger range; squat and sit-to-stand are left as they are.
2. **Features from all 45 channels** (`rehab/rep_features.py`): 10 statistics of every channel and of its velocity ("stats"), and the same statistics of the change from the rep's own start pose ("delta"). The "delta" set transfers better across people for inline lunge.
3. **Head and toe landmarks** (`rehab/extra_joints.py`): Kinect head (4) and toes (17, 21), passed through the same filter and body frame as the 12 shared joints. BlazePose equivalents: nose (0) and foot index (31, 32). The Kinect head and the BlazePose nose are different points, which E2 must check.
4. **Nested CV chooses the configuration** (`FeatureTreeAdapter`, `--select accuracy`): inside each outer fold, the feature set (stats or delta) × model (RF, ExtraTrees, LightGBM, ET+LightGBM) × extra landmarks (none, head, head+toes) are picked using the training people only.

Run: `python scripts/10_run_e1.py --models feature_trees --canonical --extra --select accuracy --tag v3_accuracy`, then `python scripts/11_summarise_e1.py --tag v3_accuracy --reference feature_trees`. About 40 minutes on the Mac mini.

Caveats for the report:
- **The design choices were found on the same folds.** Mirroring, delta features and extra landmarks were found by exploration scored on these 23 folds (`scripts/12_explore_fast.py`, `14_explore_consistent.py`, `15_explore_extra.py`; results in `results/e1/explore*`). Nested CV only protects the choice *among* them. 90.1% is therefore somewhat optimistic, and the independent check is REHAB24-6 (E2). Selecting by inner AUROC instead of accuracy gives 89.0% (`v3_auroc`), and the v2 search without extra landmarks gives 89.0% (`v2_acc`).
- **At the sensitivity-favouring F2 threshold**, mean accuracy drops to 82.0% (sensitivity 0.97). On inline lunge that threshold flags nearly every rep (50%).
- **Tree ensembles do not meet the <80,000-parameter, TFLite deployment path.** TCN v2 (`--canonical --delta --tcn-grid v2`, 82.4%) does, but averaging it with v3 lowered accuracy (85.8%). Next options: export a small tree model to the app as JSON with a Dart evaluator, or distil v3 into the TCN.
- **A transductive variant is not reported as the main result.** Subtracting each person's mean feature vector reaches 92–94% in exploration. It uses the test person's unlabelled reps and benefits from every UI-PRMD person having exactly 50% incorrect reps, which a real user would not.

---

## Remaining work and execution plan (3 Dec 2026)

### What is not done yet, by proposal objective

**Objective 1: lightweight classifier compared with the published results (E1)**

| # | Item | Proposal ref. | State |
|---|---|---|---|
| 1.1 | A model under 80,000 parameters that reaches the E1 targets (>78.8% mean, >71.3% inline lunge) | Table 2 | TCN v2: 82.4% mean, but **69.4% lunge** (misses). v3 trees reach 90.1% / 79.2% but are not a <80k TFLite model |
| 1.2 | Re-run LITEMV, MotionGRU and ST-GCN with the authors' code, saving per-fold probabilities | V-D (iii) | Not started; only one LITEMV fold reproduced. **Needed for the main criterion: sensitivity vs the LITEMV re-run** |
| 1.3 | Ablations: positions only / angles only / both; 2D vs 3D; with feet; per-exercise vs joint training | V-E | Not run (code paths exist for the first two) |
| 1.4 | Joint four-exercise TCN with exercise one-hot, test people removed from every exercise | V-D | `TCNConfig.n_exercises` exists; never trained |
| 1.5 | E1 tables and figures for the report: Fig. 2-style bars with our models, parameters-vs-accuracy plot, LaTeX tables | V-E | Not done (CSVs only) |

**Objective 2: from depth sensor to BlazePose (E2)**

| # | Item | Proposal ref. | State |
|---|---|---|---|
| 2.1 | `rehab/io_rehab24.py`: cut reps from `Segmentation.csv`, flip the label, map exercises, mocap 26-joint map to the 12 shared joints (+ head, toes) | V-B | Not started (data verified, mapping noted in 1.3) |
| 2.2 | `scripts/20_extract_blazepose.py`: MediaPipe PoseLandmarker (video mode, `full`) on the chosen camera per exercise; save `[T,33,5]` + timestamps; JPEG frames of the E3 test people | V-B, 4.1 | Not started |
| 2.3 | EDA question iv: share of low-confidence frames per joint, exercise and camera; reject rate | V-B | Not started |
| 2.4 | E2a: same reps as mocap vs as BlazePose (LOSO), giving the accuracy lost to the camera alone | Table 4 | Not started |
| 2.5 | E2b: UI-PRMD model zero-shot, fine-tuned, and REHAB-only scratch control | Table 4 | Not started |
| 2.6 | 2D vs 3D on BlazePose (depth is its weakest part) | V-C | Not started |

**Objective 3: on-device Flutter app with feedback and ROM (E3)**

| # | Item | Proposal ref. | State |
|---|---|---|---|
| 3.1 | Dart port of the v2/v3 input steps: canonical side, delta channels, head/toe landmarks; regenerate parity fixtures | V-C | Not started |
| 3.2 | `RepSegmenter` + `scripts/31_segmenter_sim.py` to tune it on REHAB24-6 | V-F | Not started |
| 3.3 | `AqaClassifier`: TFLite load, warm-up, isolate, timing, verdict | V-F | Not started (`tflite_flutter` is in pubspec) |
| 3.4 | `CueEngine`: cue for the angle furthest from the correct range (EN + MS) | V-F, Fig. 7a | Not started |
| 3.5 | `LocalStore` (sqflite sessions / reps / landmarks) + `monitoring.dart` (reject rate, P(incorrect) histogram, "verdict is wrong" rate) | V-F | Not started |
| 3.6 | Screens: live exercise (7a), per-rep results with replay (7b), ROM / progress dashboard (7c), home, settings + developer section; remove `rep_detector.dart`, `local_coach.dart` | Fig. 7 | Not started |
| 3.7 | Final model export: fp32 + int8 TFLite, final `preprocess_spec.json`, assets | V-F | Only a test export |
| 3.8 | E3a: latency (median/p95, < 50 ms) and size on the iPhone; float vs int8 accuracy | Table 4 | Not started |
| 3.9 | E3b: REHAB24-6 test videos through the full app (`FrameFolderSource`), end-to-end accuracy and rep-detection precision/recall | Table 4 | Not started |
| 3.10 | ML Kit vs MediaPipe landmark agreement on the same clips | V-F | Not started |
| 3.11 | First run of the app on the iPhone (Phase 0 leftover) | – | Not done |

**Report (Phase 7)**: methods, the three experiment tables, limitations (deliberate errors by healthy volunteers, the 3-exercise scope of E2/E3, the design-choice caveat of v3, the transductive variant left out), demo video. Not started.

### Decision needed first: which model goes on the phone

The proposal promises a model under 80,000 parameters running as TFLite. The best model (v3 trees, 90.1%) is not that, and the TCN that is (v2, 82.4%) misses the inline-lunge target. **Recommended:**
1. **Distil v3 into the TCN.** Train the TCN on v3's out-of-fold probabilities (soft labels) plus the true labels, with the v3 inputs (canonical side, delta channels, head and toes). Evaluate it with the same nested CV. This keeps the proposal's TFLite / <80k path and is a clean experiment for the report (teacher 90.1% → student ?).
2. **Fallback if the student stays well below 90%:** ship a *small* tree model (for example 100 trees of depth ≤ 8, under 80k nodes) evaluated in Dart from a JSON export. Accuracy gets reported for exactly the shipped size, and the report says why it is not TFLite.
3. In both cases the TCN v2 int8 model is the placeholder that drives the app until the final model exists.

### Execution plan

Ordered so that a thin end-to-end prototype runs on the iPhone early (it removes the biggest risks), and is then widened. Heavy training runs on the Mac mini (`~/felicia/rehablens-ml`); Flutter and the iPhone stay on this Mac.

| Milestone | Weeks | Work (item numbers above) | Done when |
|---|---|---|---|
| **M1. Thin vertical slice: squat** | 2–4 | 3.11 run the current app on the iPhone; export TCN v2 int8 (3.7, placeholder); 3.2 segmenter (squat preset, hand-tuned); 3.3 classifier; minimal verdict chip on the live screen; Dart port of canonical side + delta (3.1) with new parity fixtures | Live squat on the iPhone shows a correct/incorrect chip after each rep; parity < 1e-4 |
| **M2. REHAB24-6 data** (Mac mini, in parallel with M1) | 3–6 | 2.1 loader + tests (counts 178/174/195, label flip, no person overlap); 2.2 BlazePose extraction; 2.3 EDA iv; pick the 2–3 E3 hold-out people now and never train on them | `.npz` landmarks for every rep; reject rate table; hold-out list written in `ml/scripts/00_download.md` |
| **M3. Final model** (Mac mini) | 4–9 | Distillation (decision above); 1.2 DeepRehabPile re-runs; 1.4 joint TCN; 1.3 ablations; 1.5 E1 figures | E1 table complete with the LITEMV re-run sensitivity; shipped model chosen with its own E1 number |
| **M4. E2** (Mac mini) | 7–12 | 2.4 mocap vs BlazePose; 2.5 zero-shot / fine-tune / scratch; 2.6 2D vs 3D; 3.2 tune segmenter thresholds offline with `31_segmenter_sim.py` | `results/e2_summary.csv` + "camera cost" and "fine-tune gain" figures; segmenter thresholds in the spec |
| **M5. Full app** | 8–16 | All 4 exercise presets; 3.4 cues; 3.5 storage + monitoring; 3.6 all screens and delete the gym-era code; quality banner for rejected reps; JSON log export | The proposal's "done" check: a session per exercise gives verdict + cue per rep, saves, shows results and ROM charts, survives restart |
| **M6. Ship the final model + E3** | 15–20 | 3.7 final export (train on all UI-PRMD + REHAB24-6 except the hold-out people), int8 check within 1 pt of float; 3.8 latency/size; 3.9 end-to-end on the hold-out videos; 3.10 ML Kit vs MediaPipe | E3 table filled; median latency < 50 ms |
| **M7. Report and demo** | 20–28 | Write-up, figures, demo recording, 2-week buffer | Report submitted |

#### Progress log

**3 Dec 2026: model decision.** Distillation of v3 into the TCN is approved (M3).

**3 Dec 2026: M1 (code done; waiting for the iPhone).**
- `ml/scripts/30_export.py`: TCN v2 placeholder per exercise, trained on all UI-PRMD people with the config and epochs the nested CV chose most often. 43,313 params, 70.5 KB int8 / 182 KB fp32; int8 vs fp32 max |Δp| ≤ 0.016; int8 graph is integer inside. Written to `assets/models/aqa_<exercise>_{int8,fp32}.tflite`, with a `model` block per exercise in `preprocess_spec.json` (file, canonical side, delta frames, channels, its own z-score). Report: `ml/results/export/tcn_v2_placeholder/report.csv`.
- `ml/scripts/33_check_tflite_runtime.py`: the iOS pod is **TensorFlowLiteC 2.12** while the models are converted with TF 2.20. All 8 models load in a TFLite 2.12 interpreter and give the same output (int8 identical, fp32 within 3e-8). Re-run this after every export.
- Dart (`lib/core/aqa/`):
  - `model_input.dart`: canonical side, delta channels and z-score; matches Python to < 1e-3 (`test/core/aqa/model_input_test.dart`, fixtures in `test/fixtures/model_input/`).
  - `rep_segmenter.dart`: hysteresis state machine with 300 ms lead / 400 ms settle, so the window keeps the rest pose; 7 tests in `rep_segmenter_test.dart`.
  - `aqa_classifier.dart`: tflite_flutter, warm-up, timing.
  - `aqa_session.dart`: buffer → segmenter → preprocessing → model.
- UI: `lib/features/mirror/aqa_overlay.dart` on the live screen. It has an exercise picker for the 4 exercises, a rep counter with the live angle, a Correct / Incorrect chip with P(incorrect) after each rep, a "move the phone" banner for rejected reps, and the timing (prep ms, model ms).
- `flutter analyze` is clean, 65 Dart tests pass, and `flutter build ios --release --no-codesign` builds; the TFLite C symbols are linked statically.
- Signing: every Runner configuration now uses your personal team (`MU5G9PHHR4`, from the Apple Development certificate already on this Mac), and the bundle id is `com.feliciasia.rehablens` (`com.gunners.ryo` belonged to the old project's team).
- **Left for M1:** connect and unlock the iPhone (it is paired but was offline), run `flutter run --release`, trust the certificate on the phone, then do a live squat test. The segmenter thresholds are still the hand-set defaults until M4.

**3–4 Dec 2026: M2 (done except the ML Kit spot check).**
- `rehab/io_rehab24.py` loader and tests (counts 178 / 174 / 195, label flip, camera choice, LOSO without person overlap). The mocap axes are right-handed and y up, the same as the pipeline (toes point to +z in the body frame).
- `rehab/dataset.py`: `rehab24_mocap_features` and `rehab24_blazepose_features` produce the same `[100,45]` features plus head/toe channels, with the 15-frame filter pre-pad, LOSO folds and the app's reject rules.
- `scripts/20_extract_blazepose.py`: MediaPipe 1.2.3 PoseLandmarker (`full`, video mode). Smoke test on one video: 124 fps per process, a pose in 100% of frames, all 12 joints visible in 98.8%. Camera18 videos are already upright portrait, so no rotation is needed.
- `scripts/22_blazepose_quality.py`: EDA question iv (per-joint low-visibility share, reject rate per exercise and view).
- E3 hold-out people fixed: REHAB24-6 persons **5 and 7** (`rehab.config.E3_HOLDOUT`).
- Mac mini envs, all inside `~/felicia`:
  - `rehablens-ml/.venv`: TF 2.20; protobuf repaired to 6.33 after a MediaPipe install broke it.
  - `.venv-mp`: MediaPipe, kept separate so it cannot clash with TF.
  - `.venv-tf212`: the runtime check only.
- **4 Dec 2026:** all 62 videos (Ex1/5/6 × Camera17/18) extracted, about 105–124 fps per process. There was a pose in every frame.
- **EDA iv result** (`results/eda_blazepose_reject.csv`, `results/eda_blazepose_joint_missing.csv`, `results/figs/eda/blazepose_joint_missing.png`): reject rate per view with the current rule (a frame is missing if *any* of the 12 joints has visibility < 0.5):

  | view | squat | lunge | abduction |
  |---|---|---|---|
  | front | 0% | 31% | 0% |
  | half-profile | 67% | 82% | 64% |
  | side | **100%** | **100%** | **100%** |

  In side view the far arm is hidden (r_elbow / r_wrist below 0.5 in 86–100% of frames, and the far knee in 85–98% for squat and abduction). BlazePose still estimates those joints, but the all-12 rule throws every side-view rep away, and side view is the app's planned placement for squat and lunge.
- **Fix 1: per-exercise quality gating (4 Dec 2026).** Each exercise in `preprocess_spec.json` now has `quality`: groups of alternative joint sets. A frame counts only if every group has one fully visible alternative:
  - squat and sit-to-stand: one whole leg chain with its shoulder (left or right);
  - lunge: both legs plus one shoulder;
  - abduction: one arm chain (shoulder, elbow, hip).

  Hidden far-side joints are still used, as BlazePose / ML Kit estimate them. The same rule is in Python (`rehab.preprocess.missing_mask`) and Dart (`missingMask`), with tests on both sides. Reject rate on REHAB24-6:

  | view | squat | lunge | abduction |
  |---|---|---|---|
  | front | 0% (was 0%) | 30% (was 31%) | 0% (was 0%) |
  | half-profile | 0% (was 67%) | 2% (was 82%) | 0% (was 64%) |
  | side | **0%** (was 100%) | **0%** (was 100%) | **0%** (was 100%) |

  Front-view lunges still lose 30%, because one leg hides the other; the app films lunges from the side.
- **Fix 2: the live rep detector uses the visible side.** The `mean_knee` and `max_shoulder` signals (`rep_segmenter.dart`) now use whichever leg or arm is visible. Before, both were needed, so side-view squats would barely be counted (far knee hidden in 85% of frames).
- **Fix 3: depth scale.** BlazePose image-landmark z (and ML Kit's, built the same way) is on a much larger scale than x, y: a straight standing knee reads 176° in 2D but 125° in 3D. `scripts/24_fit_z_scale.py` compares the pipeline's angles with mocap for every rep. Mean angle error by z scale:

  | z scale | squat | lunge | abduction |
  |---|---|---|---|
  | 1.0 (before) | 19.6° | 22.4° | 25.7° |
  | **0.25 (chosen)** | 11.5° | 12.6° | 8.2° |
  | 0 (2D only) | 14.1° | 13.9° | 10.9° |

  New spec field `z_scale: 0.25`, applied in `to_canonical` (Python) and `RawPoseFrame.fromMlKit` (Dart). After the fix, the angles that drive each exercise match mocap per rep (`results/rehab24_blazepose_vs_mocap_angles.csv`):

  | Angle | Mean error | Correlation |
  |---|---|---|
  | Squat knees | 6–10° | 0.99 |
  | Squat hips | 6–9° | 0.99 |
  | Lunge knees | 8–11° | 0.97–0.98 |
  | Moving shoulder in abduction | 9° | 0.98 |

  Elbows remain the weakest (13–23°).
- **REHAB24-6 features built** (BlazePose with the fixes, plus mocap), app camera: squat 195 reps / 9 people, lunge 174 / 8, abduction 178 / 9. No rep rejected. Cached in `data/cache/`, ready for E2/E3.
- Python 55 tests and Dart 67 tests pass. The app was rebuilt and reinstalled with all three fixes.
- **Left for M2:** the ML Kit vs MediaPipe spot check. ML Kit runs only on the phone, so this needs either a video-file input in the app or a recorded on-phone session compared with MediaPipe on the same clip. The `z_scale` of 0.25 was fitted on MediaPipe and must be re-checked on ML Kit then.

**4 Dec 2026: M2 follow-ups (after the first phone test).**
- The first 5 phone squats were not saved: the frame log wrote to its file while a flush was in progress, which throws. `aqa_log.dart` now buffers lines and flushes once a second, one flush at a time. Raw joints are logged with z divided back by `z_scale`.
- `rep_segmenter.dart` (and its Python twin `rehab/segmenter.py`): median-of-3 filter, lead 350 ms, and **adaptive thresholds** from the person's own rest angle (`rest_deg` per exercise in the spec), so someone who stands with slightly bent knees is still counted.
- The live screen shows a "body not fully visible" hint when the quality gate rejects frames.
- **Second phone test (side view, new trees):** both counted reps were correct (P(incorrect) 0.38, 0.42), but only 2 of 5 squats were counted. One 174° reading while walking into place set the resting level, so the exit threshold (159°) sat above the person's side-view standing angle (about 156°); the first three squats merged and timed out. Fix in `rep_segmenter.dart` and `rehab/segmenter.py`: a steady 0.7 s hold between the bottom and exit thresholds counts as back up. Replaying the phone log now finds 5 of 5; REHAB24-6 F1 is unchanged (hold-out 1.00 / 0.97 / 0.98). A median resting level was also tried and dropped: it lowered lunge F1 from 0.96 to 0.86. Regression tests on both sides.
- Why every phone squat came out "incorrect": the placeholder TCN was trained on UI-PRMD only, which E2 later showed does not transfer (zero-shot squat 26.5%). Also the squats were filmed from the front, where knee bend is mostly in depth. The shipped trees give those same reps P(incorrect) 0.41–0.52.

**4 Dec 2026: M3, final model.**
- `rehab/distill.py`, `scripts/16_run_distill.py`: TCN v2 student trained on α·label + (1−α)·v3 out-of-fold probability (teacher soft labels computed by person-grouped CV inside each training set). Grid: filters 24/48 × α 0.2/0.5. **Result: 80.7% mean (squat 87.8, lunge 62.5)**, below TCN v2 (82.4%). Distillation is dropped.
- Fallback taken: **small trees** (`SmallTreeAdapter`, models `et_s` / `rf_s`: 100 trees, depth ≤ 8, ≤ 51,100 nodes), nested CV over model × feature set. E1: **87.2 / 72.2 / 91.3 / 98.4, mean 87.3%, sensitivity 0.90**. Both E1 targets are met at the shipped size.
- Dart evaluator `lib/core/aqa/tree_model.dart` (stats / delta features, float32 compare like sklearn); exported by `scripts/34_export_trees.py`; parity fixtures from `scripts/35_tree_fixtures.py`.
- E1 table and figures: `scripts/13_e1_figures.py` → `results/e1/final/e1_table.{csv,tex}`, `results/figs/e1/accuracy_by_exercise.png`, `size_vs_accuracy.png`.

**4 Dec 2026: M4, E2 and segmenter tuning.**
- `scripts/40_run_e2.py`: REHAB24-6 LOSO over the 8 non-hold-out people, trees and TCN (`results/e2/e2_summary.csv`, figures `results/figs/e2/`). Trees / TCN accuracy:

  | Condition | Squat | Lunge | Abduction |
  |---|---|---|---|
  | Mocap | 82.6 / 83.9 | 62.0 / 73.6 | 77.4 / 64.2 |
  | BlazePose 3D | 79.4 / 77.4 | 48.8 / 63.6 | 79.6 / 70.8 |
  | BlazePose 2D | 80.0 / 78.7 | 45.7 / 62.8 | 73.7 / 63.5 |
  | UI-PRMD zero-shot | 26.5 / 26.5 | 55.0 / 57.4 | 48.9 / 44.5 |
  | UI-PRMD + fine-tune | 77.4 / 75.5 | 48.8 / 68.2 | 76.6 / 67.2 |

  Camera cost is small for squat and absent for abduction. Zero-shot transfer fails, so the phone models are trained on REHAB24-6 camera data.
- `scripts/31_segmenter_sim.py`: grid search of segmenter thresholds on the training people. Chosen (enter / bottom / exit): squat 155/140/160°, lunge 145/140/150°, abduction 35/50/30°. Hold-out F1 went from 0.81 / 0.92 / 0.98 to **1.00 / 0.97 / 0.98**.

**4 Dec 2026: M5, full app.**
- New `lib/features/rehab/`: home (4 exercises, recent sessions), exercise screen (placement advice EN/MS, live skeleton, rep counter, verdict + cue, spoken cue), results with skeleton replay and a "verdict is wrong" flag, progress (ROM and correct-rate charts), settings (language, voice, developer mode with monitoring, JSON export to the Files app, latency benchmark, delete all).
- `lib/core/aqa/cue_engine.dart` (cue for the angle furthest from the correct-rep reference, `scripts/32_cue_ref.py`), `monitoring.dart`, `lib/data/local_store.dart` (sqflite).
- Deleted the gym-era code: `features/{mirror,coach,stats,home,settings}`, `core/layout`, `core/theme`, `rep_detector.dart`, `local_coach.dart`, `session_service.dart` and its test.
- `flutter analyze` clean; 41 Dart tests and 55+ Python tests pass.

**4 Dec 2026: M6, final model and E3.**
- `scripts/42_final_model_e3.py`: the training set per exercise chosen by LOSO (`results/e3/training_choice.csv`), then trained on everyone except the hold-out people. Shipped `assets/models/trees_<exercise>.json`, `deploy: "trees"` in the spec:
  - squat: ExtraTrees, stats, REHAB-only, 5,068 nodes;
  - lunge: RF, delta, UI-PRMD + REHAB, 4,368 nodes;
  - sit-to-stand: RF, stats, UI-PRMD, 1,410 nodes;
  - abduction: ExtraTrees, stats, REHAB-only, 4,588 nodes.
- E3b (hold-out persons 5 and 7, whole videos through the pipeline twin): rep detection P/R 1.00/1.00, 1.00/0.93, 0.95/1.00; end-to-end accuracy **squat 55.0%, lunge 53.7%, abduction 95.1%** (with annotated windows: 60.0 / 48.9 / 90.2). Squat and lunge verdicts on new people are the weak point.
- **Left for M6:** E3a latency on the iPhone (Settings › Developer › Run latency benchmark writes `exports/latency_*.json`); ML Kit vs MediaPipe check and re-fitting `z_scale` on ML Kit.

**4 Dec 2026: phone squat test, 10 good + 10 bad.** Only 10 reps were counted: the bad (shallow, fast) squats mostly never reached the counter's bottom threshold, and 2 good ones were flagged at P = 0.52. Root cause: REHAB24-6's incorrect squats are *deeper* than its correct ones (UI-PRMD's are shallower), so the shipped squat model cannot see a too-shallow squat. Fixes:
- Shallow reps counted (`shallow_deg` 10 in the squat segmenter; Python `rehab/segmenter.py` and Dart `rep_segmenter.dart`, parity-tested on the two real sessions in `test/fixtures/segmenter/`).
- Rules (`rehab/rules.py`, `lib/core/aqa/rules.dart`): squat knee minimum > 130° = incorrect, cue "squat deeper".
- Squat threshold 0.6, which gives specificity 0.97 on REHAB24-6 LOSO.

Replay of the logged session (`scripts/45_replay_phone.py`, `results/phone/`): **85% end to end** (sens. 0.80, spec. 0.90), every counted rep judged right. This is optimistic, because the settings were chosen after seeing this session. E3b squat on the hold-out people: 52.5% (was 55.0%), since REHAB24-6's errors are not depth errors. Segmenter F1 on REHAB24-6 squat: 0.97 (was 0.99). App reinstalled.

**Riskiest items, so they come first:** running on the iPhone (signing, ML Kit, TFLite in M1); ML Kit vs MediaPipe mismatch (do a 1-video check at the end of M2 rather than waiting for M6); the deployable model reaching ~90% (M3 decides; fallback above).

**Needed from you:**
- ~~The iPhone with a development profile~~ **Apple ID for signing provided (3 Dec 2026)**; the address is kept out of this public README. Set up in M1 (one-time steps):
  1. Xcode → Settings → Accounts → add the Apple ID. This creates a free "Personal Team".
  2. Open `rehab-aqa/ios/Runner.xcworkspace` → target *Runner* → *Signing & Capabilities* → tick *Automatically manage signing*, choose the Personal Team, and set a unique bundle id (for example `com.<yourname>.rehablens`).
  3. Connect the iPhone by cable, turn on *Developer Mode* on the phone (Settings → Privacy & Security), and run `flutter run --release`.
  4. On the phone: Settings → General → VPN & Device Management → trust the developer certificate.
  5. A free Personal Team certificate expires after **7 days**: re-run `flutter run --release` from this Mac to re-sign before demos.
- Ethics: testing with real users is out of scope (Sec. VI). The demo uses you or the REHAB24-6 videos only.

---

## Fixed decisions

| # | Decision | Why |
|---|---|---|
| D1 | TensorFlow/Keras for the TCN; export to TFLite with `inference_input_type=float32` and int8 weights and activations inside | Shortest path to int8 TFLite; the Dart side never handles quantisation |
| D2 | Positive class = **incorrect** (label 1); model outputs P(incorrect) | Sensitivity is the main measure (Table 2) |
| D3 | One JSON spec (`preprocess_spec.json`) drives the Python and Dart preprocessing **and** the rep-segmentation thresholds | R3 in EDIT_PLAN: offline and app must match |
| D4 | Python env: conda, **Python 3.11** (not the base 3.13) | MediaPipe and older TF wheels lag behind 3.13. DeepRehabPile gets its own env, built from its `requirements` |
| D5 | Write a new lean `RepSegmenter` (~250 lines) instead of reworking `rep_detector.dart` | The 1,656-line file mixes the HUD, fatigue tracking and Gemini triggers. A small state machine is easier to copy into Python for threshold tuning (Phase 5.2) and easier to test. The old file is deleted once the new screen is wired |
| D6 | UI-PRMD samples and folds come **from the DeepRehabPile release** | Guarantees the same 576 reps and the same test people as the 78.8% baseline |

---

## Pitfalls the proposal does not resolve, and the fixes this plan uses

1. **Per-frame rotation erases trunk lean.** If `R` in Eq. 1 is rebuilt every frame from the trunk, the trunk is always vertical, so the "trunk lean" angle is always 0 and positions lose forward lean.
   **Fix:** compute `R` **once per repetition** from the mean pose of the rep's first 10 frames (a coordinate-wise median does not rotate with the points and broke rotation invariance) (the start posture). Compute trunk lean against the *sensor/camera vertical* before rotating. This assumes the phone is upright, so the app checks tilt with the accelerometer, or simply asks the user to stand the phone upright.
2. **Filter state differs between offline and live.** UI-PRMD reps arrive already cut; the app sees a continuous stream.
   **Fix:** in both, run `sosfilt` **on the rep window only**, with `zi = sosfilt_zi(sos) * x[0]`. Pad 15 frames (0.5 s) before the window when the data has them. The app always has them; for UI-PRMD, pad by repeating the first frame.
3. **Coordinate units differ between sources.** ML Kit gives pixel x and y, plus a z on roughly the same scale as x. MediaPipe gives x and y as fractions of the image, and z on the scale of x. Kinect gives metres with y pointing up.
   **Fix:** convert every source to one convention before Eq. 1: right-handed, **y up**, MediaPipe multiplied by (W, H, W), and image y flipped. Torso-length scaling then removes the units. A unit test checks that a synthetic pose gives the same output from all three adapters.
4. **Mirroring augmentation** must swap left and right joints **and** the L/R angle channels, as well as negating x.
5. **Fold leakage in joint (4-exercise) training.** UI-PRMD has the same 10 people across exercises.
   **Fix:** for joint-model fold *k* of exercise *e*, drop that fold's test people from the training data of **every** exercise, and report the joint model separately from the per-exercise one. Assert this with a test (T5).
6. **Cues versus a binary model.** Fig. 7 shows reasons such as "Trunk lean", but the model outputs only P(incorrect).
   **Fix:** the cue engine (Phase 5.5) is a z-score explanation shown **only when the model says incorrect**. It never changes the verdict. Label it this way in the report.
7. **Sit-to-stand has no REHAB24-6 counterpart.** E2 and E3 therefore cover 3 exercises. Say so explicitly.
8. **The threshold changes accuracy.** Report accuracy at the sensitivity-favouring threshold *and* at 0.5, so the comparison with the 78.8% (which used argmax/0.5) is fair.

---

## Target repo layout

```
rehab-aqa/
  lib/core/aqa/            # NEW: preprocessing, classifier, cues (Dart)
    preprocess_spec.dart  pose_frame.dart  pose_buffer.dart
    resample_filter.dart  normalise.dart   rep_tensor.dart
    rep_segmenter.dart    aqa_classifier.dart  cue_engine.dart
    frame_folder_source.dart  monitoring.dart
  lib/data/local_store.dart                 # NEW: sqflite
  lib/features/{mirror,coach,stats,home,settings,report,replay}/
  assets/models/  preprocess_spec.json  aqa_tcn_int8.tflite  aqa_tcn_fp32.tflite
  test/core/aqa/  parity_test.dart  pose_buffer_test.dart  rep_segmenter_test.dart ...
  test/fixtures/parity/*.json               # generated by ml/
  ml/
    environment.yml  pyproject.toml  README.md
    rehab/            # importable package
      config.py  joint_maps.py  io_uiprmd.py  io_rehab24.py
      preprocess.py  spec.py  augment.py  features.py
      models/tcn.py  baselines/{rules.py,rf.py}
      train.py  nested_cv.py  evaluate.py  stats.py  export.py
    scripts/  00_download.md  01_eda.py  02_build_spec.py  03_make_parity.py
              10_run_e1.py  20_extract_blazepose.py  21_run_e2.py
              30_export.py  31_segmenter_sim.py  32_e3_offline.py
    deeprehabpile/    # git submodule or vendored clone, separate env
    tests/            # pytest
    data/  (gitignored)   results/  (gitignored except summary CSVs/figs)
```

---

## Phase 0: Get the cleaned app building (week 1)

1. `cd rehab-aqa && flutter pub get && flutter analyze && flutter test`. Fix anything Part A left broken: imports of deleted files, providers that no longer exist, and the `stats_screen` empty states.
2. `cd ios && pod install`, then `flutter run --release` on the iPhone. Confirm the camera, the ML Kit skeleton overlay and the rep counting still work for squats.
3. Delete `ios/patches/`, `ios/scripts/fetch_firestore_protos_nanopb.sh` and `scripts/fix_ios.sh` (an empty file). Rewrite `ios/Podfile` without the Firestore/BoringSSL patch blocks, delete `Podfile.lock`, and remove the dangling `GoogleService-Info.plist` entries from `Runner.xcodeproj/project.pbxproj`.
4. Rename the app (EDIT_PLAN B13): the display name in `Info.plist` and the Android label. Keep the Dart package name `ryo` for now to avoid churn, or rename it in one commit with `sed` across imports.
5. Add the dependencies: `sqflite`, `tflite_flutter` (check the current version and whether it is now published as LiteRT), `fl_chart` (optional), `sensors_plus` (for the tilt check in pitfall 1).
6. Add `ml/data/`, `ml/results/raw/` and `*.tflite.tmp` to `.gitignore`.

**Done when:** `flutter analyze` is clean, the tests pass, and the app runs on the iPhone. (The assistant never commits or pushes; commit manually.)

---

## Phase 1: Data and Python environment (weeks 1–3)

### 1.1 Environment
- `ml/environment.yml` (conda env `rehablens`, python 3.11): tensorflow 2.20 and keras 3.15 (CPU only; `tensorflow-metal` was not used), numpy 2.3, scipy, pandas, scikit-learn, matplotlib, statsmodels, mediapipe, opencv-python, pytest, tqdm, pyyaml, and aeon 1.4 + hydra-core + omegaconf so the DeepRehabPile code runs in the same env (installed with `pip install --no-deps -e ml/deeprehabpile`). seaborn was dropped.
- Make `ml/rehab` installable (`pip install -e ml`) so scripts and tests share code.
- Seed everything through `rehab/config.py::set_seed(s)`, covering numpy, TF and Python `random`.

### 1.2 Get the data (document in `ml/scripts/00_download.md`; data stays out of git)
- **DeepRehabPile:** clone `github.com/MSD-IRIMAS/DeepRehabPile` into `ml/deeprehabpile/` (gitignored). Download only the 4 UI-PRMD sets (`DS`, `IL`, `SSA`, `STS`, about 130 MB) with the commands in `ml/scripts/00_download.md`. Published per-fold results are in its `results/*.csv`.
- **UI-PRMD raw** (Vakanski et al.): not needed. The DeepRehabPile arrays are usable as they are (see 1.3).
- **REHAB24-6** (Černek et al., Zenodo): the videos from both cameras, the rep segmentation and labels, and the mocap skeletons. Record the licence (non-commercial research).

### 1.3 Loaders, with tests (`rehab/io_uiprmd.py`, `rehab/io_rehab24.py`, `rehab/joint_maps.py`)
- Common sample record (`rehab/types.py`): `Rep(rep_id, subject, exercise, label, source, joints[T,J,3], conf[T,J]|None, t_ms[T]|None, meta)`.
- `joint_maps.py`: a dict per source mapping to the 12 shared joints, in the order `L/R shoulder, L/R elbow, L/R wrist, L/R hip, L/R knee, L/R ankle`. Add heel and toe for the ablation where a source has them. **Check each mapping by plotting one frame per source**, with labels, into `ml/results/figs/joint_check_*.png`. Wrong L/R mappings are the most common silent bug.
- UI-PRMD (done, `tests/test_io_uiprmd.py`): 180/102/168/126 reps, 576 in total, 5+6+5+7 = 23 folds, no person in both train and test. What DeepRehabPile already applied: every rep is **already resampled to a fixed length** (81, 77, 88 and 74 frames), so real duration and timestamps are lost and `t_ms` is `None`; units are cm, y up; no normalisation. **Label 1 = incorrect** (verified: more trunk lean in all four exercises, less abduction in SSA). Shoulder abduction is the right arm. Joint order and L/R mapping are documented in `rehab/joint_maps.py`.
- REHAB24-6: map Ex1 arm abduction → `shoulder_abduction`, Ex5 lunge → `inline_lunge`, Ex6 squat → `deep_squat`. Cut reps from `Segmentation.csv` (`;`-separated). **`correctness` is 1 = correct, the opposite of the project label**, so flip it. Counts from the csv: Ex1 90 correct / 88 incorrect (9 people), Ex5 78 / 96 (8 people), Ex6 134 / 61 (9 people); front and half-profile views for Ex1, Ex5 and Ex6 (Ex3 is profile only). Data checked 23 Nov: both zips complete and unpacked (65 recordings; 130 `.npy` and 130 `.mp4`; every video id in the csv is present). Each recording has `-30fps.npy` and `-120fps.npy` mocap (use the 30 fps one: shape `[T, 26, 4]`, metres, y up, 4th column always 1) and two videos: Camera17 1920×1080 and Camera18 1080×1920 (`-transposed`, check orientation before running BlazePose), both 30 fps. Mocap has 1 more frame than the video (2758 vs 2757). Shared-joint mapping uses LeftArm/RightArm (7, 12) as the shoulders, ForeArm (8, 13), Hand (9, 14), UpLeg (16, 21), Leg (17, 22), Foot (18, 23). `io_rehab24.py` is not written yet.
- **Reproduce one baseline number** (done). Run DeepRehabPile LITEMV on one UI-PRMD exercise and one fold with the authors' script, and get within ~2 points of their CSV. Deep squat fold 0, 5 runs: 69.4–72.2% each, ensemble 72.2%, equal to the published value. This proves the folds and data are being read correctly. Do it before anything else is built on top.

### 1.4 EDA (`scripts/01_eda.py`; save figures to `results/figs/eda/`)
1. Size and balance: reps by exercise × label × subject (table plus heatmap).
2. Duration: a histogram of rep length in seconds; the error from resampling to 100 frames, measured as the RMSE of a 100-frame round-trip on angle curves.
3. Separability: mean ± SD curves of key angles, correct vs incorrect (knee and trunk for squat/lunge/STS, shoulder for abduction), plus effect sizes (Cohen's d) on peak angles.
4. BlazePose quality, after Phase 4.1: the share of frames below 0.5 per joint, per exercise and per camera.

**Done when:** the loaders pass `ml/tests/test_io_uiprmd.py` (shapes, counts, label balance), one DeepRehabPile number is reproduced, and the EDA figures exist. EDA for UI-PRMD (questions i to iii) is done: `results/figs/eda/` and `results/eda_*.csv`; the 100-frame round-trip error is at most 3.0 degrees (inline lunge). Question iv waits for BlazePose landmarks.

---

## Phase 2: Shared preprocessing, spec and parity (weeks 3–5)

### 2.1 `preprocess_spec.json` (written by `scripts/02_build_spec.py`; schema version field)
```json
{
  "version": 1,
  "joints": ["l_shoulder","r_shoulder","l_elbow","r_elbow","l_wrist","r_wrist",
             "l_hip","r_hip","l_knee","r_knee","l_ankle","r_ankle"],
  "mlkit_index": [11,12,13,14,15,16,23,24,25,26,27,28],
  "conf_threshold": 0.5, "max_gap_frames": 5, "max_missing_frac": 0.2,
  "target_hz": 30, "pre_pad_frames": 15,
  "butter": {"order": 4, "cutoff_hz": 6.0, "sos": [[...6 floats...], ...]},
  "rotation_ref_frames": 10, "out_frames": 100, "dims": 3,
  "angles": [{"name":"l_elbow","a":"l_shoulder","b":"l_elbow","c":"l_wrist"}, ...,
             {"name":"trunk_lean","type":"vertical","from":"mid_hip","to":"mid_shoulder"}],
  "zscore": {"mean":[...45], "std":[...45]},
  "exercises": {
    "deep_squat": {"threshold":0.42, "cue_ref": {"knee_min":[mu,sd], "trunk_max":[mu,sd], ...},
                   "segmenter": {"signal":"mean_knee","inverted":false,"start":"up",
                                 "enter_deg":140,"bottom_deg":110,"exit_deg":150,"min_rep_ms":800}},
    ...
  }
}
```
- The z-score values, thresholds and `cue_ref` depend on the fold during experiments. The **shipped** spec uses values from the final model's full training set.

### 2.2 Pipeline steps (`rehab/preprocess.py`; Dart mirrors each function one-for-one)
1. `select_joints(frames, spec)` gives `[T,12,3]` plus conf `[T,12]`. A frame is *missing* if any conf < 0.5. Kinect and mocap have no confidence scores, so conf = 1.
2. `fill_gaps`: linearly interpolate runs of ≤ 5 missing frames. **Reject** the rep if missing frames > 20% *or* any gap is still unfilled. Return a reject reason.
3. `resample_time(t_ms, x, 30 Hz)`: linear interpolation onto a uniform grid starting at `t0`.
4. `butter_causal(x)`: `sosfilt` per channel with `zi = sosfilt_zi*x[0]`. (Pitfall 2.)
5. `to_canonical(x, source)`: unit and axis conversion. (Pitfall 3.)
6. `trunk_lean(x)`: angle between (mid_shoulder − mid_hip) and +y, in degrees, computed **before** rotation.
7. `normalise(x)`: origin at mid-hip per frame. `s` = the median over the rep of |mid_shoulder − mid_hip|. A per-rep median keeps bone-length jitter (Leuthold) out of the scaling. `R` is built from the **mean** of the first 10 frames by Gram–Schmidt: `y = unit(mid_sh − mid_hip)`, `x = unit((r_hip − l_hip) − proj_y)`, `z = x × y`. **2D mode:** drop z and use only the in-plane rotation that makes the trunk vertical in the reference frames.
8. `joint_angles(x)`: 8 three-point angles via `atan2(|u×v|, u·v)`, which is numerically stable, plus trunk lean from step 6.
9. `resample_frames(x, 100)` → concatenate `[100, 36]` positions and `[100, 9]` angles → `[100, 45]` → z-score.
- Expose `preprocess_rep(raw, spec) -> (tensor | None, meta{reject_reason, peak_angles, missing_frac})`.

### 2.3 Dart mirror (`lib/core/aqa/`)
- `pose_frame.dart`: `RawPoseFrame {int tMs; Float32List xyz /*36*/; Float32List conf /*12*/}`, built from ML Kit `PoseLandmark.x/y/z/likelihood`.
- `pose_buffer.dart`: a ring buffer of about 20 s at the camera rate; `window(startMs - pad, endMs)`.
- `resample_filter.dart`: linear resampling plus a hand-written SOS biquad cascade (direct form II transposed, as SciPy does) with `zi` set up the same way as `sosfilt_zi`. Port `sosfilt_zi` exactly, or precompute `zi` per section in the spec, which is simpler: **store `zi` in the spec**.
- `normalise.dart` and `rep_tensor.dart`: the same functions as Python, using `Float64List` internally and `Float32List` at the end.
- `preprocess_spec.dart`: loads the JSON once with `rootBundle`.

### 2.4 Parity (the most important test)
- `scripts/03_make_parity.py` writes 6 cases to `test/fixtures/parity/`: a clean UI-PRMD rep, a BlazePose rep with a 3-frame gap, one with a 6-frame gap (rejected), one with 25% missing frames (rejected), a short rep (0.8 s), and a long rep (6 s). Each case holds the raw frames, the timestamps and the expected output (tensor or reject reason).
- `test/core/aqa/parity_test.dart`: max abs error < 1e-4 per element, and identical reject decisions.
- Python unit tests (`ml/tests/test_preprocess.py`): rotating the input pose by any rotation gives the same normalised output (invariance); scaling the input ×2 gives the same output; a constant signal passes the filter unchanged; a mirrored rep swaps L/R channels exactly.

**Done when:** the pytest suite and `parity_test.dart` pass. From this point any change to the spec must regenerate the fixtures (add a check to `ml/README.md`, or a pre-commit hook).

---

## Phase 3: Models and E1 on UI-PRMD (weeks 5–11)

### 3.1 TCN (`rehab/models/tcn.py`), following Fig. 6
```
Input(100, C)                      C=45 (3D) | 33 (2D) | +heel/toe variant
Conv1D(48, k=7, padding=same) → BN → ReLU                      ~15.2k
Block(in=48,out=64,d=1): DepthwiseConv1D(k=7,d) → Conv1D(64,1) → BN → ReLU → Dropout
                         + residual (1×1 Conv when in≠out)       ~6.8k
Block(64→64, d=2), Block(d=4), Block(d=8)                        ~4.8k each
GlobalAveragePooling1D → [concat exercise one-hot(4) if joint] → Dense(32, ReLU) → Dropout → Dense(1, sigmoid)
```
- Measured total is **38,561** trainable parameters (default config; every config in the grid is under 80k). Receptive field = 7 + 6·(1+2+4+8) = **97 frames**, so it covers the whole 100-frame rep.
- Keras has no dilated `DepthwiseConv1D` in some versions. If needed, use `DepthwiseConv2D` on `(T,1,C)` with `dilation_rate=(d,1)`, or `SeparableConv1D(dilation_rate=d)`. Check that it converts to TFLite int8 cleanly **in week 5** with a dummy export, not at the end.
- Test: `count_params(trainable) < 80_000` for every config in the search space.

### 3.2 Training (`rehab/train.py`, `rehab/nested_cv.py`)
- Loss: binary cross-entropy with class weights from the training-fold balance. AdamW, cosine decay, batch 16, at most 150 epochs.
- Augmentation (`rehab/augment.py`, training folds only, applied when each batch is built):
  - Gaussian joint noise σ = 0.01 torso lengths
  - rotation about y of ±15° and about x/z of ±5°
  - scale 0.95–1.05
  - time warp by resampling with a smooth random monotone map (±10%)
  - mirroring with p = 0.5 (pitfall 4)
  - angles are recomputed **after** the geometric augmentations
- **Nested CV** for each outer fold (the DeepRehabPile test people):
  - Inner split: group-k-fold *by person* on the training people (k = min(3, n_people)).
  - Grid (**8 configs**, chosen to keep the run to about half a day on CPU): filters ∈ {32, 64}, kernel = 7, dropout ∈ {0.1, 0.3}, lr ∈ {1e-3, 3e-3}. Each is checked to be under 80k parameters. The full 24-config grid (filters {32, 48, 64} × kernel {5, 7} × dropout × lr) would take about 1.5–2 days; widen to it only if the 8-config results land near the targets.
  - Each config × inner fold × 2 seeds is early-stopped on the inner validation fold. Record its best epoch and its out-of-fold probabilities.
  - Pick the config with the best mean inner **F2** (weights sensitivity).
  - Threshold: on the pooled inner out-of-fold probabilities, the threshold that maximises F2. Store it per fold.
  - Retrain on all training people for the median best epoch, average 3 seeds (ensemble the probabilities, or report mean ± SD), predict the outer test people **once**.
- Z-score statistics and the rule/cue reference limits come from the outer-fold training people only: `fit_stats(train_reps)`.
- Two training modes: per-exercise, and joint with a one-hot input (pitfall 5).

### 3.3 Baselines
- **Rules** (`baselines/rules.py`): for each exercise, take the 2–3 key peak angles of the training people's *correct* reps. A rep is incorrect if any angle falls outside the [p5, p95] limits. Optionally tune the percentile in the inner CV for F2.
- **Random Forest** (`baselines/rf.py`): per angle, {min, max, range, mean, sd, argmax/T, argmin/T, mean |velocity|}, giving 72 features. Tune `n_estimators`, `max_depth` and `min_samples_leaf` with the same nested CV and use the same threshold rule.
- **DeepRehabPile re-runs:** LITEMV, MotionGRU and ST-GCN with the authors' code and folds, on (a) their original input and (b) our 12-joint `[100,36]` positions. The ST-GCN graph is reduced to the 12-joint skeleton. Save per-fold probabilities so all models share one evaluation script. Their published accuracy is the headline baseline; the re-run gives the sensitivity baseline (Table 2, last row).

### 3.4 Evaluation (`rehab/evaluate.py`, `rehab/stats.py`)
- Per fold: accuracy (at the tuned threshold and at 0.5), sensitivity, specificity, F1, AUROC, and the confusion matrix.
- 95% CI: a **bootstrap by subject** within each exercise (resample test people, 2,000 times), because reps from one person are correlated.
- Model comparison: **Wilcoxon signed-rank test** on the 23 paired per-fold scores (TCN vs each baseline, for accuracy and for sensitivity). Report the effect size as the median difference. Apply a Holm correction across the baselines.
- Ablations, all with the same pipeline:
  - feature set: positions only `[100,36]`, angles only `[100,9]`, both
  - 3D vs 2D
  - plus heel and toe (only where the source has them; UI-PRMD Kinect has foot joints, so map them)
  - per-exercise vs joint training
- Output: `results/e1_summary.csv`, plus LaTeX tables and figures. Use a Fig. 2-style bar chart with the TCN added, and a parameters-vs-accuracy scatter plot.

**Done when:** the full E1 table exists, with CIs and p-values, compared against 78.8% / 71.3% / <80k / sensitivity of the LITEMV re-run.
**If the target is missed:** loop back through CRISP-DM. Try, in order: (1) feature set and normalisation; (2) more or different augmentation; (3) the joint model, which has more data; (4) a wider search. Record each attempt. A negative result with a clean method is still a valid finding.

---

## Phase 4: BlazePose and E2 on REHAB24-6 (weeks 9–14)

### 4.1 Landmark extraction (`scripts/20_extract_blazepose.py`)
- MediaPipe Tasks `PoseLandmarker`, in video mode with the `full` model. Note the model choice and keep it consistent; Phase 6.4 checks it against ML Kit's `accurate` model.
- For each video, save `[T,33,(x,y,z,visibility,presence)]` with frame timestamps to `.npz`.
- Pick **one camera per exercise** to match the app's placement advice: a **side** view for squat and lunge, a **front** view for arm abduction. Run the other camera as a robustness extra if time allows.
- Also export JPEG frames at 30 fps of each test subject's videos, for E3 replay (Phase 6.3).

### 4.2 Experiments (`scripts/21_run_e2.py`; REHAB24-6 LOSO, 10 folds, inner split by person as in 3.2)

| Run | Train | Test | Answers |
|---|---|---|---|
| E2a-mocap | REHAB mocap | REHAB mocap | Ceiling with good skeletons |
| E2a-bp | REHAB BlazePose | REHAB BlazePose (same reps) | Accuracy lost to the camera alone = (a-mocap) − (a-bp) |
| E2b-zero | UI-PRMD (all people) | REHAB BlazePose | Zero-shot transfer across sensor and exercise |
| E2b-ft | UI-PRMD → fine-tune on REHAB BlazePose train people | REHAB BlazePose test person | Benefit of fine-tuning |
| E2b-scratch | REHAB BlazePose only | same | Control: does pre-training help at all? |

- Fine-tuning: start from the UI-PRMD weights. First freeze the stem and blocks 1–2 for 20 epochs at lr 1e-3, then unfreeze everything at lr 1e-4. Use inner-CV early stopping. Re-estimate the threshold and z-score statistics on the REHAB training people.
- Use the reps that survive the 0.5/5/20% rules for every run, so the comparisons are paired. Report the reject rate per exercise (EDA question iv).
- Statistics: paired Wilcoxon test over the 10 LOSO folds × 3 exercises.

**Done when:** `results/e2_summary.csv` exists, along with the "camera cost" and "fine-tune gain" figures.

---

## Phase 5: App integration (weeks 10–18, alongside Phases 3 and 4)

Data flow per frame:
```
CameraSource | FrameFolderSource ──► VisionEngine (ML Kit) ──► RawPoseFrame
   ├─► PosePainter overlay (12 joints, coloured by likelihood)
   ├─► PoseBuffer (ring)
   └─► RepSegmenter (live primary angle, light EMA only for segmentation)
          └─ RepWindow{startMs,endMs,side} ──► RepPreprocessor (spec) ──► reject? ─► "Move the phone" banner
                                                   └─► AqaClassifier ─► p, verdict ─► CueEngine ─► HUD + TTS + LocalStore
```

### 5.1 Input and vision
- `camera_service.dart`: keep 480p BGRA. Pass the frame timestamp along: use `CameraImage` sensor time if it is exposed, otherwise `DateTime.now()` at the callback. Add an `InputSource` abstraction (`Stream<(InputImage, int tMs)>`).
- `vision_engine.dart`: output `RawPoseFrame` (12 joints plus heel/toe, with `likelihood`). Delete `SegmentationMaskData`. Keep `calculateAngle` only for the HUD. Use `PoseDetectionModel.accurate`, and measure whether it keeps up at frame rate on the iPhone. If it does not, use `base` and note it.

### 5.2 `RepSegmenter` (new; D5)
- A hysteresis state machine driven by the `segmenter` block of the spec: `signal` (mean_knee | front_knee | mean_shoulder | hip), `inverted`, `start` (up | down), `enter_deg`, `bottom_deg`, `exit_deg`, `min_rep_ms`, `max_rep_ms`.
- `inline_lunge` uses the knee with the greater flexion over the window as the front knee. `sit_to_stand` starts in the seated phase. `shoulder_abduction` is inverted, because the angle rises.
- Output: `RepWindow`, plus the rep count for the HUD.
- **Tune the thresholds offline:** `scripts/31_segmenter_sim.py` is a line-by-line Python copy of the state machine. Run it on the REHAB24-6 BlazePose angle traces against the annotated reps. Measure precision and recall of rep detection at temporal IoU ≥ 0.5, grid-search the thresholds, and write them into the spec. This tunes segmentation only, never the verdict.
- `test/core/aqa/rep_segmenter_test.dart` feeds synthetic sine-shaped angle traces for each of the 4 presets and checks the counts, the inverted case and the seated start.
- Once `mirror_screen` uses the new segmenter, delete `rep_detector.dart`, `local_coach.dart` and the old `rep_detector_test.dart`.

### 5.3 `RepPreprocessor` (2.3) plus quality handling
- Take the window from `PoseBuffer` with a 15-frame pre-pad. Reject → show "Move the phone so your whole body is visible", log `rejected=true` with the reason, give **no verdict**.

### 5.4 `AqaClassifier` (`aqa_classifier.dart`)
- `tflite_flutter` `Interpreter.fromAsset('assets/models/aqa_tcn_int8.tflite')`, with an option for the fp32 model, 2 threads, and the XNNPACK delegate by default.
- Input `[1,100,45]` float32 (plus `[1,4]` one-hot if the joint model ships). Output `[1,1]`.
- Load once at screen start and run 3 warm-up calls.
- `Stopwatch` timing, logged separately for preprocessing and inference.
- Verdict = `p >= spec.exercises[e].threshold`.
- Run inference off the UI thread: `Isolate.run`, or the interpreter's isolate helper. Check that 100×45 floats cost little to pass between isolates.

### 5.5 `CueEngine`
- Only when the verdict is incorrect: for each key angle feature in `cue_ref` (for example squat: knee_min, trunk_max, knee asymmetry), compute z = (value − μ_correct) / sd_correct and name the feature with the largest |z|.
- Map it to a short text: `trunk_max` high → "Keep your chest up: your trunk is leaning too far forward". Store the cue key in English and Malay, keeping the existing `ttsLanguage`.
- Highlight the matching joint or segment in `ghost_painter`.

### 5.6 Storage and monitoring (`lib/data/local_store.dart`, `monitoring.dart`)
- sqflite tables:
  - `sessions(id, exercise, started_at, ended_at, n_reps, n_correct, model_variant)`
  - `reps(id, session_id, idx, t_start, t_end, p_incorrect, threshold, verdict, cue_key, peak_knee, peak_shoulder, peak_trunk, rejected, reject_reason, missing_frac, pre_ms, inf_ms, user_marked_wrong)`
  - `rep_landmarks(rep_id, blob)`: the 100×36 normalised positions, for replay
- `monitoring.dart`: reject rate, a 10-bin histogram of P(incorrect), and the share of verdicts marked wrong. Compare them against the validation reference values in the spec, shown on the developer screen.
- JSON export from the developer screen, for pulling E3 logs off the phone through the Files app.

### 5.7 Screens (EDIT_PLAN B4–B13)
- **Exercise** (`mirror_screen.dart`, Fig. 7a): exercise name, "Rep n of N", 2 live angles, verdict chip plus cue after each rep, quality banner.
- **Results** (`coach_screen.dart`, Fig. 7b): "8 / 10 correct", one row per rep, tap to replay (new `features/replay/rep_replay_view.dart`, which animates the 100-frame skeleton), and a "This verdict is wrong" button.
- **Progress** (`stats_screen.dart`, Fig. 7c): peak knee flexion, peak shoulder abduction and % correct across sessions, read from `LocalStore`.
- **Home**: 4 exercise cards, each with camera-placement advice that matches the Phase 4.1 view choice.
- **Settings**: TTS and language. A developer section with fp32/int8, 3D/2D (needs a matching model), replay folder, and the latency log.
- PDF report (optional extra): session summary plus a disclaimer.
- Remove the gym-era text in `protocol_card.dart` and `target_pose_helper.dart` if no screen still uses them.

**Done when:** on the iPhone a squat session gives a verdict per rep from a placeholder model (any exported TCN, even untrained), saves to SQLite, shows the results list and the Progress charts, and survives an app restart.

---

## Phase 6: Export, on-device and E3 (weeks 17–21)

### 6.1 Export (`rehab/export.py`, `scripts/30_export.py`)
- Choose the final model from the E1/E2 results. If it is a single per-exercise model, ship 4 small `.tflite` files; if joint, ship 1.
- For iOS deployment, train it on all UI-PRMD people and then fine-tune on all REHAB24-6 BlazePose people *except* those held out for E3 (2–3 subjects, chosen up front). Otherwise E3 is not a test on people the model has never seen.
- fp32 TFLite, plus full-int8 using 300 training reps as the representative dataset. Check that int8 accuracy stays within 1 point of float offline across the E1 folds.
- Write the final `preprocess_spec.json` (z-score values, thresholds and cue_ref from the training set) and copy the models and the spec into `assets/models/`. Regenerate the parity fixtures.

### 6.2 Latency and size (E3)
- Release or profile build on the iPhone (record the model and iOS version).
- Developer screen has a "benchmark" button: 10 warm-up runs, then 500 inferences on stored tensors. Report the median and p95 of `pre_ms`, `inf_ms` and the total, and also time it during live camera use.
- Report the size of the `.tflite` files and the growth of the app bundle.
- Target: total < 50 ms per rep.

### 6.3 End-to-end accuracy (E3)
- `FrameFolderSource`: read the JPEG frames from the held-out REHAB24-6 subjects, copied into the app's Documents folder through Finder file sharing. Feed `InputImage.fromFilePath` with timestamps `i*33.3 ms`, then run the full pipeline (ML Kit → segmenter → preprocessing → model) and export the rep log.
- `scripts/32_e3_offline.py`: match app reps to annotated reps by IoU ≥ 0.5. Report:
  - segmentation precision and recall
  - accuracy and sensitivity on the matched reps
  - float vs int8
  - the reject rate

### 6.4 ML Kit vs MediaPipe agreement
- For the same frames, compare the app's normalised 12-joint positions (exported by the developer screen) with the MediaPipe output after the same normalisation. Report the mean error per joint in torso lengths, and the per-angle error in degrees.
- If the difference is large, fine-tune briefly on ML Kit landmarks of the training subjects, extracted with the same `FrameFolderSource` path. List this as a mitigation.

**Done when:** the E3 table is filled in (latency, size, float vs int8, end-to-end, agreement).

---

## Phase 7: Report and presentation (weeks 22–28)

- One entry point per experiment: `make e1 | e2 | e3-offline`, or `python -m rehab.run --exp e1`, writing CSV, LaTeX tables and figures into `ml/results/`.
- Record in the report:
  - the decisions and pitfalls above (each one is a methods paragraph)
  - the 3-exercise scope of E2/E3
  - the cue engine as an explanation layer that does not change the verdict
  - the limitations already in Sec. VI
- Demo: a screen recording of a live session, plus the E3 replay run.

---

## Schedule (28 weeks from 23 Nov 2026)

| Weeks | Work |
|---|---|
| 1 | Phase 0 |
| 1–3 | Phase 1 (env, data, loaders, DeepRehabPile reproduction, EDA) |
| 3–5 | Phase 2 (spec, Python and Dart preprocessing, parity) plus the dummy TFLite int8 export check |
| 5–11 | Phase 3 (TCN, baselines, re-runs, E1, ablations) |
| 9–14 | Phase 4 (BlazePose extraction, E2) |
| 10–18 | Phase 5 (app), alongside the above |
| 17–21 | Phase 6 (export, latency, E3) |
| 22–28 | Phase 7 (report), with 2 weeks of buffer inside it |

The riskiest items, so start them early: getting the DeepRehabPile code running (week 2), the dilated depthwise int8 TFLite export (week 5), and ML Kit vs MediaPipe agreement (do a quick check with 1 video in week 10).

---

## Verification checklist

- `flutter analyze` clean; `flutter test` passes, including `parity_test.dart` (< 1e-4) and `rep_segmenter_test.dart`.
- `pytest ml/tests` passes, including:
  - loader counts (576 reps, 23 folds)
  - preprocessing invariances (rotation, scale, mirroring)
  - parameter count < 80k for the whole grid
  - **no person in both train and test** for every outer fold, inner fold and joint-training fold, and for every REHAB LOSO fold
  - the test set never used for tuning: a test asserts that `fit_stats` and the threshold functions only receive training IDs
- One DeepRehabPile number is reproduced within about 2 points.
- E1, E2 and E3 CSVs are generated from a clean checkout with fixed seeds, and reruns match.
- On the iPhone (release build): live squat session → per-rep verdict and cue, a rejected rep shows the banner, the session survives a restart, and the median latency is under 50 ms.
