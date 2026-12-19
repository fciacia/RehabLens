# Validation against the proposal

Checks every requirement of the project proposal (*Biomechanical Action Quality Assessment for Physical Rehabilitation Using Sequence Classification*, F. Sia, 15 Nov 2026) against the repository as of 19 Dec 2026. Each row gives the status, the evidence (file or command) and, where needed, the gap.

The final report is `docs/report/main.pdf` (LaTeX source `docs/report/main.tex`, 66 pages). Its tables and figures are written by `ml/scripts/70_report_assets.py` from the result files, and `ml/scripts/62_verify_results.py` recomputes every E1 and E2 number with separate code (`ml/results/verification/verify_results.txt`: ALL CHECKS PASSED).

Status key:
- **Met**: done as proposed, with evidence.
- **Met (changed)**: the goal is met in a different way than proposed; the reason is given.
- **Partly**: some of it is done.
- **Open**: not done yet.
- **Pending**: running now, or waiting for a run on the phone.

## 0. Current state in brief (19 Dec 2026)

All three objectives are met (section 2) and the report is written. Every planned measurement is done; the last one, the in-app benchmark timing the int8 and float32 TCNs side by side, ran on 20 Dec 2026 (section 1).

The model alone decides the verdict for lunge, abduction and sit-to-stand, and squat is judged by its form rules. For lunge and abduction the model is the one that did best on camera data (report §3.4). E1 below is a benchmark score on Kinect data, not the score of the models in the app.

| Exercise | Model in the app | Camera, leave-one-person-out: accuracy / balanced | Hold-out people 5 and 7 (E3) |
|---|---|---|---|
| Squat | form rules (TCN score logged only) | TCN: 73.9% / 69.2%; previous trees: 80.0% / 68.0% | rules 50.0% (sens 1.00, spec 0.00); TCN 60.0% (0.20 / 1.00) |
| Lunge | TCN, int8 | 70.4% / 72.2% (previous trees 55.4% / 52.3%) | 85.4% (0.90 / 0.81) |
| Abduction | trees, unchanged | 80.2% / 80.2% | 95.1% (0.95 / 0.95) |
| Sit-to-stand | trees on joint angles only | no camera data; simulated camera error 83.2% | not possible |

**Squat is judged by its form rules**, the one exception to "the model decides". The camera-trained TCN and a UI-PRMD-trained angle model both marked all 22 judged correct phone squats as incorrect. The rules score 90.2% on the 61 phone squats (optimistic: set on them), 50.0% on hold-out people 5 and 7 and 57.2% on UI-PRMD. REHAB24-6 labels deeper squats as incorrect, the opposite of the UI-PRMD standard the app teaches.

**Risk, sit-to-stand:** the same recipe used for its model scored 83.9% on simulated camera squats but failed on real phone squats. Test sit-to-stand on the phone before relying on it.

Declared in the report (§6.3 Deviations from the proposal, §6.4 Limitations):
- People 5 and 7 had been viewed in earlier rounds, and "the model decides" was chosen after seeing the rules lower their abduction score.
- The squat verdict was moved to the rules after seeing the phone recordings, against the criterion fixed beforehand, which chose the TCN.
- The sit-to-stand limit was relaxed after seeing results (88.1% accepted against a limit of 88.7%).
- The gain in sensitivity over LITEMV is not significant, and the lunge target is not met at the sensitivity-favouring threshold.
- The author's own phone recordings set rules and thresholds in early December. In this round they were only a check.

## 1. Success criteria (proposal Table 2)

E1 numbers are from `ml/results/e1/report_final/` (`scripts/11_summarise_e1.py --tag report_final --reference small_trees`): every model of this project under the revised nested CV (leave-one-person-out inner folds, specificity floor) and the three published models re-run with their authors' code (5 runs per fold, ST-GCN included), on the 23 released UI-PRMD folds, mean over each exercise's folds. The original-protocol table (`final_compare`, shipped trees 87.3% at 0.5) is the report's Appendix C.

| Criterion | Target | Phone-sized models on the benchmark | Status |
|---|---|---|---|
| Mean accuracy, 4 exercises | > 78.8% | Small trees **88.8%** at threshold 0.5 (95% person-bootstrap CI 83.7–93.9), 85.1% at the nested-CV threshold (CI 79.5–91.8). TCN (at most 52,337 parameters) 82.5% at 0.5, 78.9% tuned | Met, both models, both thresholds |
| Inline lunge accuracy | > 71.3% | Small trees **78.2%** at 0.5, 67.1% tuned. TCN 74.1% at 0.5, 63.0% tuned | Met at 0.5 by both. Not met at the sensitivity-favouring threshold: the inner folds that set it hold about four lunge people, and the chosen threshold flags many correct lunges |
| Trainable parameters | < 80,000 | Trees: at most 51,100 nodes by construction, 4,368–7,866 used (`assets/models/trees_*.json`, 124–218 KB). TCNs: at most 52,337 in the search; in the app 36,521 (squat) and 27,641 (lunge) | Met |
| Classifier latency per rep on the phone | < 50 ms | iPhone 14 Plus. In-app benchmark of 20 Dec 2026 (`ml/results/e3/latency_2026-12-20T00-10-13_run*.json`, 100 reps per model and exercise, 2 runs): trees median **1.42–6.02 ms**, int8 TCN **0.70–1.60 ms**, float32 TCN **0.76–1.67 ms**, p95 at most 15.93 ms (sit-to-stand trees). The first run, started as the phone was unlocked, was slower for every model (int8 TCN 1.58 vs 0.73 ms); int8 is a little faster than float32 in every exercise and run. The 5 Dec benchmark (trees only) gave 1.33–1.45 ms, p95 at most 2.41 ms. Clip test, the app's own log of 119 reps on 14 Dec (`ml/results/e3/clip_timing_2026-12-14.csv`): int8 TCN median **2.1–2.4 ms** per rep with its preprocessing (network alone 0.21–0.23 ms; at most 3.2 ms), abduction trees 6.1 ms, while the phone also decoded the video and ran ML Kit. Live monitoring over 63 real reps: whole verdict step median 2.2 ms, p95 4.0 ms | Met for both models |
| Sensitivity vs a re-run of LITEMV (main measure) | > re-run | Small trees **0.900** at 0.5 (0.935 tuned). LITEMV re-run with the authors' code (`scripts/17_rerun_litemv.py`, 5 runs × 1500 epochs, 23 folds): **0.893**, accuracy 76.4% (lunge 55.1%). Wilcoxon over 23 folds (Holm): accuracy higher (p 0.008), sensitivity not significantly different (median fold difference 0, p 1.0). TCN 0.791 at 0.5 (0.877 tuned) | Met by the trees on the point estimate, not significantly. Not met by the TCN |

Statistical comparison of the shipped small trees with the other models (Wilcoxon signed-rank over all 23 folds, Holm-corrected, `ml/results/e1/report_final/wilcoxon_small_trees_threshold_0.5.csv`):

| vs | Accuracy p (Holm) | Sensitivity p (Holm) | Reading |
|---|---|---|---|
| LITEMV (re-run) | 0.008 | 1.000 | More accurate, same sensitivity |
| MotionGRU (re-run) | 0.008 | 0.085 | More accurate |
| ST-GCN (re-run, 5 runs per fold) | 0.005 | 0.288 | More accurate |
| Rules | 0.005 | 0.006 | Better on both |
| Random forest | 0.008 | 1.000 | More accurate, same sensitivity |
| TCN (proposed) | 0.008 | 0.014 | Better on both |

At the tuned thresholds only the accuracy differences with ST-GCN (p 0.003) and the rules (p 0.001) stay significant.

## 2. Objectives

| Objective | Status | Evidence | Gap |
|---|---|---|---|
| O1: lightweight classifier (< 80k) vs published results on UI-PRMD | Met (changed) | E1 above; report §5.2 (Tables 5.3–5.7). Both phone-sized models beat the published best mean and lunge accuracy at 0.5; the small trees are significantly more accurate than all three re-run published models | Changed: the size-capped trees, planned as a fallback, are the best phone-sized model on the benchmark. Lunge target not met at the sensitivity-favouring threshold; the TCN is less sensitive than LITEMV |
| O2: depth sensor → BlazePose, before and after fine-tuning | Met | E2 was redesigned on 19 Dec 2026, before any run of the new design, so that the same fitted models are tested on the new input before and after fine-tuning (`ml/scripts/60_e2_transfer.py`, `61_e2_simulated.py`; `ml/results/e2_final/`, `ml/results/e2_simulated/`; report §5.3). **(a)** Same REHAB24-6 reps as motion capture and as BlazePose: the camera costs the TCN 13.7 points (CI 7.4–19.6, Holm p 0.005) and the trees 12.3 (not significant after Holm); fine-tuning on other people's BlazePose landmarks brings them to 77.5% and 72.1% (sensor: 76.3%, 73.2%). **(b)** UI-PRMD Kinect model on REHAB24-6: 41.9% (TCN) / 43.2% (trees) before and 68.9% / 68.8% after fine-tuning; 74.4% for the TCN fine-tuned on motion capture, then camera. Almost all of the drop comes from the change of dataset and labels (the camera adds 2.0 / 2.2 points). **(c)** Real camera error added to UI-PRMD (all four exercises, UI-PRMD's labels): TCN 82.3% → 65.4% → 75.0% after fine-tuning; trees 88.9% → 50.2% → 80.6%. All recomputed by `62_verify_results.py` | – |
| O3: Flutter app, feedback after each rep, ROM tracking, speed and size measured | Met | App: `lib/features/rehab/` (live verdict and cue, results with skeleton replay, ROM / progress charts, therapist PDF). Size: int8 TCNs 53–71 KB, trees 124–218 KB of JSON, all model files 1.5 MB of the 70.2 MB release build (`ml/results/e3/app_size_2026-12-19.json`). Speed on the iPhone 14 Plus: median per rep in the benchmark trees 1.42–6.02 ms, int8 TCN 0.70–1.60 ms, float32 TCN 0.76–1.67 ms; int8 TCN 2.1–2.4 ms in the app. Float32 vs int8 TCN: 80.5% vs 80.8% (p 0.85). End to end in the app on hold-out people 5 and 7: lunge 87.5%, abduction 80.5%. Phone test: 90.2% end to end over 61 labelled squats (UI-PRMD depth standard) (`ml/results/phone/`) | – |

## 3. Methodology, item by item

### 3.1 Data preparation (proposal V-C)

| Requirement | Status | Evidence / gap |
|---|---|---|
| Shared 12-joint skeleton; face and hands dropped | Met | `ml/rehab/joint_maps.py`, `assets/models/preprocess_spec.json` `joints` |
| Frame missing if a joint's confidence is < 0.5; fill gaps ≤ 5 frames; reject a rep with > 20% missing | Met (changed) | Thresholds as proposed (`conf_threshold` 0.5, `max_gap_frames` 5, `max_missing_frac` 0.2). Changed: each exercise lists the joints it needs instead of "any of the 12", because in the side view the far arm is always hidden and every rep was rejected (`scripts/22_blazepose_quality.py`; reject rate 100% → 0%) |
| Ask the user to move the phone instead of giving a verdict | Met | Live screen "step back" hint on rejected reps (`lib/features/rehab/live_session.dart`) |
| Reject share reported per exercise | Met | `ml/results/eda_blazepose_reject.csv`; E3 table "Rejected" column; on-phone monitoring |
| Resample to 30 Hz; causal Butterworth low-pass, the same in training and app | Met | `ml/rehab/preprocess.py` ↔ `lib/core/aqa/preprocess.dart`; parity within 1e-4 (`test/core/aqa/parity_test.dart`) |
| Body-centred normalisation (Eq. 1) | Met | Pelvis origin, torso scale, hip/trunk rotation |
| 2D vs 3D ablation | Met | E2 rows "BlazePose 2D" vs "3D" |
| 9 joint angles; input 100 × 45 | Met | Spec `angles`, `n_frames` 100 |
| Augmentation (noise, rotation, mirroring, time warp), training folds only | Met | `ml/rehab/augment.py`, used for the TCNs. The trees use canonical-side mirroring instead |
| Released UI-PRMD folds unchanged; REHAB24-6 LOSO; no person in both train and test | Met | `ml/rehab/io_uiprmd.py` uses the DeepRehabPile folds; E2 LOSO; E3 hold-out people 5 and 7 fixed before training |
| Foot landmarks ablation | Met | `ml/results/e1/ablations/` (shipped trees, threshold 0.5): adding toes 87.8% (lunge 74.5%), head and toes 87.3%, vs 87.3% without; no significant difference (Wilcoxon, Holm p = 1.0). The app keeps the 12 joints |

### 3.2 Data understanding: EDA questions (i)–(iv)

| Question | Status | Evidence |
|---|---|---|
| (i) Size and balance | Met | `ml/results/eda_counts.csv` (180 / 102 / 168 / 126 reps) |
| (ii) Duration and resampling distortion | Met | `ml/results/eda_resample_rmse_deg.csv` |
| (iii) Separability, mean curves ± SD | Met | `ml/results/figs/eda/`, `eda_effect_sizes.csv` |
| (iv) BlazePose landmark quality | Met | `ml/results/eda_blazepose_joint_missing.csv` |

### 3.3 Modelling (proposal V-D)

| Requirement | Status | Evidence / gap |
|---|---|---|
| Rule-based method, limits from training people only | Met | `rules` model in E1 |
| Random Forest on angle summary statistics | Met | `random_forest` in E1 |
| LITEMV, MotionGRU, ST-GCN re-run with the authors' code | Met | `ml/results/e1/final_compare/*_rerun*_predictions.csv` (merged by `scripts/19_merge_reruns.py`), 5 runs × 1500 epochs per fold for all three (ST-GCN re-run with 5 runs on 16 Dec, `results/e1/stgcn_rerun5`). Mean accuracy / sensitivity: LITEMV 76.4% / 0.893, MotionGRU 76.0% / 0.811, ST-GCN 64.0% / 0.826, close to the published means (78.8%, 76.2%, 64.3%). Shipped trees vs each, Wilcoxon (Holm): accuracy p = 0.008, 0.008, 0.005; sensitivity p = 1.0, 0.085, 0.288 |
| Proposed lightweight TCN (stem + 4 dilated depthwise-separable blocks, < 80k) | Met | `ml/rehab/models/tcn.py`; final search (`results/e1/v8_lopo_all`) at most 52,337 parameters, input with the change from the start pose (90 channels). int8 and float32 TFLite files in `assets/models/` |
| TCN as the deployed model | Met (changed) | Best model per exercise on camera data: TCN for lunge, trees for abduction and sit-to-stand (`ml/results/camera_select/`). The TCN also won for squat, but the app judges squat by its rules (section 0). On the Kinect benchmark the trees are better (88.8% vs 82.5% for the TCN, Wilcoxon p_holm 0.008; original protocol 87.3% vs 82.4%, p_holm 0.046) |
| TCN tuning, including kernel size | Met | Filters 24/48, kernel 5/7/9, dropout 0.3/0.5, on camera data (`50_camera_select.py`) and on E1 (`ml/results/e1/v8_compare/`). E1 at 0.5: TCN 82.5% mean, 74.1% lunge, both above the targets; small trees 88.8% and 78.2%. At the tuned threshold: TCN 78.9% / 63.0%, small trees 85.1% / 67.1% |
| Joint four-exercise model (exercise name as input) | Met | `scripts/18_run_joint.py`; each fold's test people are removed from all four exercises' training data. Joint trees (`ml/results/e1/joint_compare/`): 86.8% mean, lunge 72.2%, vs 87.3% / 72.2% per exercise (Wilcoxon p = 0.61). At the nested-CV threshold the joint model is a little better: 81.8% (lunge 60.2%) vs 79.6% (51.9%). Joint TCN (exercise one-hot joined after pooling; `ml/results/e1/joint_tcn_compare/`): 81.1% mean, lunge 66.7%, sensitivity 0.736, vs per-exercise TCN v2 82.4% / 69.4% / 0.806 at 0.5 (Wilcoxon accuracy p = 0.72, sensitivity p = 0.15). No significant gain from one joint model. Its tuned-threshold numbers (74.8%) mix threshold rules: 22 of 23 folds ran after the specificity floor was added |
| Fine-tuning on BlazePose | Met | E2 "UI-PRMD model + REHAB fine-tune"; the lunge TCN in the app is trained on UI-PRMD, then motion capture, then camera landmarks |
| Nested CV for settings and a sensitivity-favouring threshold; test people never used | Met (revised) | Inner person split, F2-optimal threshold (`ml/rehab/nested_cv.py`). Revised after the first results: the threshold must keep inner specificity ≥ 0.5, and `--inner-k 0` (leave one person out) |
| Thresholds in the app | Met (changed) | 0.5 for all four. The sensitivity-favouring threshold cost more than 2 points of accuracy on every camera exercise, so the default is used, by a rule fixed beforehand. Recorded in the spec's `threshold_note` |
| Squat depth rule limit from training people only | Met | Recomputed without hold-out people 5 and 7: correct squats reach at most 106.5° (app camera), 120.2° (camera 17) and 116.3° (camera 18) knee minimum. The rule's 130° is above all of them, so the limit does not depend on the hold-out people |
| Feature-set ablation (positions only / angles only / both) | Met | `ml/results/e1/ablations/` (shipped trees, 23 folds, threshold 0.5): both 87.3%, positions only 86.5%, angles only 80.9% (Wilcoxon vs both p = 0.013, Holm 0.064). 2D only 84.4% (lunge 62.0%), not significantly worse. Angles alone lose most on sit-to-stand (81.0% vs 91.3%) and abduction (88.9% vs 98.4%) |

### 3.4 Evaluation (proposal V-E, Table 4)

| Requirement | Status | Evidence / gap |
|---|---|---|
| E1: accuracy, sensitivity, specificity, F1, AUROC, parameters | Met | `final_compare/summary.csv` |
| Bootstrap confidence intervals | Met | `acc_ci_lo`, `acc_ci_hi` in `summary.csv` |
| Wilcoxon over the 23 folds together | Met | `wilcoxon_small_trees_*.csv` |
| E2a: the same reps as mocap vs BlazePose | Met | Redesigned (19 Dec): the same fitted models on both inputs. Camera loss TCN 13.7 points (Holm p 0.005), trees 12.3 (n.s.); after fine-tuning −1.3 and 1.1 points (n.s.). Label-free: the same model gives the same verdict to only 61–74% (TCN) and 50–77% (trees) of the reps |
| E2b: UI-PRMD model before and after fine-tuning | Met | K→C 41.9% / 43.2% (TCN / trees) → 68.9% / 68.8% after fine-tuning (+27.0, Holm p 0.004; +25.6, p 0.036); 74.4% / 71.9% fine-tuned on motion capture then camera. On squat the Kinect TCN scores 26.5%: the two datasets define an incorrect squat in opposite ways |
| E2c: real camera error on UI-PRMD, all four exercises | Met (added) | Camera-error curves (BlazePose minus motion capture of the same REHAB24-6 rep) added to UI-PRMD reps, curve people split between training and test. TCN 82.3% → 65.4% (−16.9, Holm p < 0.001) → 75.0% after fine-tuning; trees 88.9% → 50.2% → 80.6%. Fine-tuned models on clean input: TCN 82.7%, trees 84.5% (n.s.) |
| E3: latency on the iPhone | Met | See section 1: benchmark medians per rep trees 1.42–6.02 ms, int8 TCN 0.70–1.60 ms, float32 TCN 0.76–1.67 ms; int8 TCN 2.1–2.4 ms in the app (clip test) |
| E3: model size | Met | Trees 124–218 KB JSON; TCN 53–71 KB int8 / 122–182 KB float32 (1 KB = 1,024 bytes); all model files 1.5 MB; release build 70.2 MB (native code with ML Kit and TensorFlow Lite 36.5 MB, ML Kit pose models 15.2 MB) |
| E3: float vs int8 accuracy | Met | `scripts/36_int8_folds.py` → `ml/results/e3/int8_summary.json`: TCN v2 re-fitted on each of the 23 folds and converted to TFLite, int8 calibrated on training people only. Mean accuracy float32 80.5%, int8 80.8% (Wilcoxon p = 0.85); 5 of 576 test reps change verdict; largest probability change 0.027. Size 181.7 KB → 70.5 KB. The shipped trees are not quantised |
| E3: REHAB24-6 test videos through the full app | Met (changed) | Run through the Python twin of the app's pipeline (`scripts/42_final_model_e3.py`), not the Flutter app itself. Python and Dart give identical results on the phone logs (`test/core/aqa/phone_replay_test.dart`). Results on 14 Dec (`scripts/53_score_e3.py`): lunge 85.4%, abduction 95.1%, squat 60.0% with the TCN and 50.0% with the rules the app uses (from the same scored reps) |
| E3 in the app itself (clip test) | Met | 14 Dec, models in the app now: lunge 87.5%, abduction 80.5%, squat 41.7% (form rules, opposite standard to the labels); 36 / 40 squats counted because ML Kit's tracking froze in one video (report §3.4). Earlier models, 5 Dec: the same 6 hold-out videos through the Flutter app on the iPhone (ML Kit → app pipeline; `ml/results/e3/round_2026-12-06/clip_e3_summary.csv`). Rep counting: squat 40/40, lunge 40/45, abduction 41/41 with 2 extra. Verdict accuracy: squat 42.5% (sens 0.10, spec 0.75), lunge 82.5% (0.95 / 0.68), abduction 78.0% (0.90 / 0.65). Agreement with the Python twin on MediaPipe: 85%, 69%, 83% of reps. Only 2 people (126 reps), so these are rough |

### 3.5 Deployment (proposal V-F)

| Requirement | Status | Evidence / gap |
|---|---|---|
| Quantised TensorFlow Lite model in a Flutter iOS app | Met | int8 TFLite TCN for lunge (and for squat, logged only); trees in JSON for the other two. Installed and running on the iPhone 14 Plus since 14 Dec |
| ML Kit pose (BlazePose) on the phone | Met | `google_mlkit_pose_detection` in `pubspec.yaml` |
| Rep start and end from the exercise's main joint angle | Met | `lib/core/aqa/rep_segmenter.dart`. Counting F1 on the hold-out people: 1.00 / 0.97 / 0.98 |
| Correct / incorrect verdict and a cue naming the angle furthest from the correct range | Met | `lib/core/aqa/cue_engine.dart`; the angle furthest from the correct range, and a failed rule only as a fallback |
| Range-of-motion dashboard across sessions | Met | Progress screen |
| ML Kit vs MediaPipe agreement on the same clips | Met | Clip test on the iPhone (`lib/core/aqa/clip_runner.dart`; `ml/results/e3/clip_mlkit_vs_mediapipe.csv`): same frames of 6 hold-out videos. Mean absolute angle difference **2D 2.9–4.3°**, 3D 4.2–5.4° (median 2.0–3.8°); correlation 0.83–0.93 in 2D, 0.70–0.91 in 3D. Depth (z) agrees least, as expected for ML Kit's relative depth |
| No video saved | Met | Nothing records video; the unused recording method was removed |
| Therapist report | Met | PDF from a saved session, shared only when the user taps it (`lib/features/rehab/report_pdf.dart`). Made on the phone on 20 Dec 2026 by the developer run (`-ryo_autorun latency+report`): one page with the session's repetitions (verdict, deepest knee angle, cue), the progress over recent sessions and the not-a-medical-device note. It holds the user's own session, so it is kept out of the repository |
| Data leaves the phone only if the user agrees | Met | No network code in `lib/`. Export happens only when the user taps it in Settings, to the phone's own Files |
| 3 monitoring indicators: rejected share, spread of P(incorrect), share marked wrong | Met | `lib/core/aqa/monitoring.dart`, Settings › Developer |
| Reps marked wrong kept as landmarks only | Met | Kept in SQLite as landmarks. The developer landmark log is off by default (Settings › Developer › Save landmark log) |

### 3.6 Scope and ethics

| Requirement | Status | Evidence |
|---|---|---|
| Four UI-PRMD exercises | Met | E1 |
| Only public datasets; no new data from people | Met for the experiments | E1–E3 use only UI-PRMD and REHAB24-6. The phone tests are the author's own checks of the app; the logs are kept out of the repository |

## 4. Phone tests (beyond the proposal's E3)

Squat, 4–5 Dec 2026: 11 sessions, 61 labelled squats (25 good, 36 incorrect under UI-PRMD's depth standard) in 9 of them and 2 sessions of standing still, plus stretches with no reps (walking in, a pose found on an object). They were replayed through the Dart pipeline and the Python twin, which agree. Results with the settings of 6 Dec, when the rules could decide the verdict (the settings of 14 Dec are in section 0):
- every judged rep is right;
- nothing is judged without a real rep;
- end-to-end accuracy is 90.2% (sensitivity 0.92, specificity 0.88);
- the test guarding this is `test/core/aqa/phone_replay_test.dart`.

Fixes made from these tests:
- **Counting:**
  - shallow reps are counted;
  - a shallow rep counts only when the hips go down (≥ 0.16 torso; was 0.10, raised after a false rep while turning round) without travelling sideways (≤ 0.25);
  - a skeleton that jumps around (> 0.2 torso per frame) is not a person;
  - a skeleton is shown and used only after the person gate locks on to a body that is big enough, steady and tracked at the camera rate (`lib/core/vision/pose_gate.dart`), so a skeleton on an object is never drawn or counted.
- **Quality:** time without a pose counts as missing frames. This restores the proposal's "> 20% missing is rejected" rule for the live camera, where frames without a pose never reached the pipeline.
- **Verdict:** a squat is incorrect ("squat deeper: hips below your knees") unless the hips go below the knees (`hip_below_knee` > 0), UI-PRMD's "past parallel" (5 Dec 2026; replaces the REHAB24-6-based knee rules).
- **Form standard for all four exercises (5 Dec 2026):** lunge, sit-to-stand and abduction also follow UI-PRMD's Table 1:
  - lunge: trunk upright;
  - sit-to-stand: trunk upright, arms crossed (not pushing off), weight on both legs;
  - abduction: arm to ≥ 150°, elbow straight, trunk upright, head straight (nose);
  - squat also: trunk flexion ≤ 65°; lunge also: front foot steps straight (toes). A heel check was tried and removed: the ankle rises above the toe with depth, so it flagged good deep squats.
  A demo screen before every exercise shows the correct posture and each checked mistake.
  Every correct UI-PRMD rep passes every rule, and UI-PRMD E1 accuracy is unchanged. REHAB24-6's correct abductions are lower, so E3 abduction falls from 95.1% to 73.2%. Details: report §3.3, `ml/results/uiprmd_standard/`.

- **All-exercise phone test (5 Dec 2026, 20:59–21:14):** most problems were framing (hips out of view for abduction, turned towards the phone for squat, arms not crossed for sit-to-stand). Fixes: framing hints that name the hidden body part or ask the person to turn side-on (`lib/core/aqa/framing.dart`); heel rule removed; shallow hip drop 0.16; lunge threshold 0.65 (UI-PRMD with rules 78.2% → 83.8%; E3 lunge 53.7% → 56.1%). Report §3.3.

- **Second all-exercise phone test (5 Dec 2026, 23:29–23:35):** squat fails were real (depth varied, 83–90° knee on several reps); two rules were too strict for a phone camera. Fixes: sit-to-stand hands bound 1.0 → 0.15 torso lengths (crossed arms read 0.28–0.8 on the phone, hands in the lap ≤ 0.02); abduction elbow measured only while the arm is above 120°; abduction threshold 0.65 (E3 with rules unchanged at 73.2%); sit-to-stand judged by its rules alone, since its Kinect-only model gave every phone rep P ≥ 0.70 (no camera data exists to validate or re-tune it). Report §3.3.

- **Third all-exercise phone test (6 Dec 2026, 00:18–00:21):** every rep judged; squat 4/6 (2 real shallow), lunge 6/7 (1 borderline model call), sit-to-stand 4/4, abduction 5/5. Sit-to-stand hands measure changed from the minimum to the 10th percentile (crossed arms 0.22–0.39 vs hands down ≤ 0.03 on the phone); a push-off shorter than a tenth of the rep is no longer caught. Report §3.3.

These thresholds were set after seeing these sessions, so another fresh session is the real check. REHAB24-6 counting is unchanged.

## 5. To do, in order of importance

1. Record one fresh session per exercise, with about 5 correct and 5 deliberately wrong reps and "Save landmark log" on. Sit-to-stand needs it most, because its camera score is only simulated.

Done since 14 Dec: the ST-GCN re-run with 5 runs per fold (64.0%), the redesigned E2 (a, b, c), the TCN's in-app timing, the app size breakdown, the full LaTeX report, and the benchmark's int8 vs float32 TCN timing (20 Dec).

## Re-running these checks

```
flutter test                                   # 78 Dart tests pass, 4 skipped (phone replay needs REHAB_PHONE_LOGS)
REHAB_PHONE_LOGS=<logs> flutter test test/core/aqa/phone_replay_test.dart
cd ml && python -m pytest -q tests             # 86 Python tests; export and TCN tests need TensorFlow
python scripts/11_summarise_e1.py --tag report_final --reference small_trees
python scripts/62_verify_results.py            # independent recomputation of E1 and E2
python scripts/70_report_assets.py             # the report's tables and figures
cd ../docs/report && tectonic main.tex         # the report
python scripts/48_uiprmd_standard.py --tag v7_lopo   # UI-PRMD form rules on the datasets (from ml/)
```
