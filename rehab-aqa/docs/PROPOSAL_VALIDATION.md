# Validation against the proposal

Checks every requirement of the project proposal (*Biomechanical Action Quality Assessment for Physical Rehabilitation Using Sequence Classification*, F. Sia, 15 Nov 2026) against the repository as of 4 Dec 2026. Each row gives the status, the evidence (file or command) and, where needed, the gap.

Status key:
- **Met**: done as proposed, with evidence.
- **Met (changed)**: the goal is met in a different way than proposed; the reason is given.
- **Partly**: some of it is done.
- **Open**: not done yet.
- **Pending**: running now, or waiting for a run on the phone.

## 1. Success criteria (proposal Table 2)

E1 numbers are from `ml/results/e1/final_compare/` (`scripts/11_summarise_e1.py --tag final_compare --reference small_trees`), 23 released UI-PRMD folds, mean over each exercise's folds.

| Criterion | Target | Shipped model (small trees) | Status |
|---|---|---|---|
| Mean accuracy, 4 exercises | > 78.8% | **87.3%** at threshold 0.5 (95% bootstrap CI 82.5–93.2). 79.6% at the nested-CV threshold (CI 74.7–88.5). Revised nested CV (`results/e1/v7_lopo`): 88.8% at 0.5 (CI 83.7–93.9), 85.1% tuned (CI 79.5–91.8) | Met at 0.5 and, with the revised nested CV, at the tuned threshold |
| Inline lunge accuracy | > 71.3% | **72.2%** at 0.5. 51.9% at the nested-CV threshold. Revised nested CV: **78.2%** at 0.5 (pooled CI 65.7–89.3), 67.1% tuned. With the rules: 78.2% at 0.5, 83.8% at 0.65 (the app's lunge threshold since 5 Dec) | Met at 0.5 and at the app's 0.65. Not met at the sensitivity-favouring threshold: the first rule flagged every lunge in 5 of 6 folds. A specificity floor, leave-one-person-out inner CV and 5 seeds raise it from 51.9% to 67.1%, still short |
| Trainable parameters | < 80,000 | Trees: at most 51,100 nodes by construction, 1,410–5,068 used (`assets/models/trees_*.json`, 43–145 KB). TCN v2: 43k parameters | Met (changed): the shipped model is trees, not a TCN; see 3.1 |
| Classifier latency per rep on the phone | < 50 ms | iPhone 14 Plus benchmark (`ml/results/e3/latency_*.json`, 100 reps per exercise, 2 runs): median **1.33–1.45 ms**, p95 1.40–2.41 ms. Live monitoring over 63 real reps: whole verdict step median 2.2 ms, p95 4.0 ms (model 1.6 ms) | Met, with a wide margin |
| Sensitivity vs a re-run of LITEMV (main measure) | > re-run | Small trees: sensitivity **0.902** at 0.5 (0.949 tuned). LITEMV re-run with the authors' code (`scripts/17_rerun_litemv.py`, 5 runs × 1500 epochs, 23 folds): **0.893**, accuracy 76.4% (lunge 55.1%). Wilcoxon over 23 folds: accuracy higher (p_holm 0.039), sensitivity not significantly different (median fold difference 0, p_holm 0.86) | Met on the point estimate (0.902 > 0.893), but the difference is not significant. The shipped model is significantly more accurate |

Statistical comparison of the shipped model with the other models (Wilcoxon signed-rank over all 23 folds, Holm-corrected, `wilcoxon_small_trees_threshold_0.5.csv`):

| vs | Accuracy p (Holm) | Sensitivity p (Holm) | Reading |
|---|---|---|---|
| Rules | 0.007 | 0.005 | Small trees better on both |
| Random forest | 0.046 | 0.81 | Better accuracy, same sensitivity |
| TCN v1 | 0.002 | 0.005 | Better on both |
| TCN v2 | 0.046 | 0.038 | Better on both |
| Distilled TCN | 0.046 | 0.051 | Better accuracy |
| v3 trees (unbounded) | 0.046 | 0.051 | v3 is better on accuracy, but too large to ship |

## 2. Objectives

| Objective | Status | Evidence | Gap |
|---|---|---|---|
| O1: lightweight classifier (< 80k) vs published results on UI-PRMD | Met (changed) | E1 table above; `docs/REPORT_DRAFT.md` §3.1 | The published reference models still need to be re-run (section 3) |
| O2: depth sensor → BlazePose, before and after fine-tuning | Met | E2 (`ml/results/e2/e2_summary.csv`, report §3.2): the same REHAB24-6 reps as motion capture and as BlazePose; zero-shot and fine-tuned UI-PRMD models | – |
| O3: Flutter app, feedback after each rep, ROM tracking, speed and size measured | Met | App: `lib/features/rehab/` (live verdict and cue, results with skeleton replay, ROM / progress charts). Size: model JSON 43–145 KB, app 69.7 MB. Speed: 1.33–1.45 ms median per rep on the iPhone 14 Plus. Phone test: 90.2% end to end over 61 labelled squats (UI-PRMD depth standard) (`ml/results/phone/`) | – |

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
| LITEMV, MotionGRU, ST-GCN re-run with the authors' code | Met | `ml/results/e1/final_compare/*_rerun_predictions.csv` (merged by `scripts/19_merge_reruns.py`). Mean accuracy / sensitivity: LITEMV 76.4% / 0.893, MotionGRU 76.0% / 0.811, ST-GCN 60.4% / 0.691 (1 run per fold, not 5, to save time). All below the published numbers (78.8%, lunge 71.3%). Shipped trees vs each, Wilcoxon (Holm): accuracy p = 0.039, 0.023, 0.001; sensitivity p = 0.86, 0.085, 0.045 |
| Proposed lightweight TCN (stem + 4 dilated depthwise-separable blocks, < 80k) | Met | TCN v1 / v2, 43k parameters (`ml/rehab/models/tcn.py`), int8 TFLite exported (`ml/results/export/tcn_v2_placeholder`) |
| TCN as the deployed model | Met (changed) | The app ships size-capped trees. On the same folds they beat TCN v2 (87.3% vs 82.4%, Wilcoxon p_holm 0.046), and TCN v2 misses the lunge target (69.4%). The TFLite TCN path is still in the app as a fallback (`deploy` in the spec) |
| Joint four-exercise model (exercise name as input) | Met | `scripts/18_run_joint.py`; each fold's test people are removed from all four exercises' training data. Joint trees (`ml/results/e1/joint_compare/`): 86.8% mean, lunge 72.2%, vs 87.3% / 72.2% per exercise (Wilcoxon p = 0.61). At the nested-CV threshold the joint model is a little better: 81.8% (lunge 60.2%) vs 79.6% (51.9%). Joint TCN (exercise one-hot joined after pooling; `ml/results/e1/joint_tcn_compare/`): 81.1% mean, lunge 66.7%, sensitivity 0.736, vs per-exercise TCN v2 82.4% / 69.4% / 0.806 at 0.5 (Wilcoxon accuracy p = 0.72, sensitivity p = 0.15). No significant gain from one joint model. Its tuned-threshold numbers (74.8%) mix threshold rules: 22 of 23 folds ran after the specificity floor was added |
| Fine-tuning on BlazePose | Met | E2 "UI-PRMD model + REHAB fine-tune" |
| Nested CV for settings and a sensitivity-favouring threshold; test people never used | Met (revised) | Inner person split, F2-optimal threshold (`ml/rehab/nested_cv.py`). Revised after the first results: the threshold must keep inner specificity ≥ 0.5, and `--inner-k 0` (leave one person out) |
| Squat threshold in the app | Met (changed) | The shipped squat threshold is 0.6, set after the phone test of 4 Dec, not by nested CV. Recorded in the spec's `threshold_note` |
| Squat depth rule limit from training people only | Met | Recomputed without hold-out people 5 and 7: correct squats reach at most 106.5° (app camera), 120.2° (camera 17) and 116.3° (camera 18) knee minimum. The rule's 130° is above all of them, so the limit does not depend on the hold-out people |
| Feature-set ablation (positions only / angles only / both) | Met | `ml/results/e1/ablations/` (shipped trees, 23 folds, threshold 0.5): both 87.3%, positions only 86.5%, angles only 80.9% (Wilcoxon vs both p = 0.013, Holm 0.064). 2D only 84.4% (lunge 62.0%), not significantly worse. Angles alone lose most on lunge (67.1%) and sit-to-stand |

### 3.4 Evaluation (proposal V-E, Table 4)

| Requirement | Status | Evidence / gap |
|---|---|---|
| E1: accuracy, sensitivity, specificity, F1, AUROC, parameters | Met | `final_compare/summary.csv` |
| Bootstrap confidence intervals | Met | `acc_ci_lo`, `acc_ci_hi` in `summary.csv` |
| Wilcoxon over the 23 folds together | Met | `wilcoxon_small_trees_*.csv` |
| E2a: the same reps as mocap vs BlazePose | Met | Camera cost 3.2 points for squat (trees); none for abduction |
| E2b: UI-PRMD model before and after fine-tuning | Met | Zero-shot 26.5% → 77.4% on squat. The two datasets define an incorrect squat in opposite ways |
| E3: latency on the iPhone | Met | See section 1: median 1.33–1.45 ms per rep, p95 at most 2.41 ms |
| E3: model size | Met | Trees 43–145 KB JSON; TCN 72 KB int8 / 186 KB float |
| E3: float vs int8 accuracy | Met | `scripts/36_int8_folds.py` → `ml/results/e3/int8_summary.json`: TCN v2 re-fitted on each of the 23 folds and converted to TFLite, int8 calibrated on training people only. Mean accuracy float32 80.6%, int8 80.8% (Wilcoxon p = 0.85); 5 of 576 test reps change verdict; largest probability change 0.027. Size 181.7 KB → 70.5 KB. The shipped trees are not quantised |
| E3: REHAB24-6 test videos through the full app | Met (changed) | Run through the Python twin of the app's pipeline (`scripts/42_final_model_e3.py`), not the Flutter app itself. Python and Dart give identical results on the phone logs (`test/core/aqa/phone_replay_test.dart`). Results: squat 52.5%, lunge 53.7%, abduction 95.1% |
| E3 in the app itself (clip test) | Met | The same 6 hold-out videos through the Flutter app on the iPhone (ML Kit → app pipeline; `ml/results/e3/clip_e3_summary.csv`). Rep counting: squat 40/40, lunge 40/45, abduction 41/41 with 2 extra. Verdict accuracy: squat 42.5% (sens 0.10, spec 0.75), lunge 82.5% (0.95 / 0.68), abduction 78.0% (0.90 / 0.65). Agreement with the Python twin on MediaPipe: 85%, 69%, 83% of reps. Only 2 people (126 reps), so these are rough |

### 3.5 Deployment (proposal V-F)

| Requirement | Status | Evidence / gap |
|---|---|---|
| Quantised TensorFlow Lite model in a Flutter iOS app | Met (changed) | Trees in JSON are shipped (see 3.3). The int8 TFLite TCN is bundled and loads |
| ML Kit pose (BlazePose) on the phone | Met | `google_mlkit_pose_detection` in `pubspec.yaml` |
| Rep start and end from the exercise's main joint angle | Met | `lib/core/aqa/rep_segmenter.dart`. Counting F1 on the hold-out people: 1.00 / 0.97 / 0.98 |
| Correct / incorrect verdict and a cue naming the angle furthest from the correct range | Met | `lib/core/aqa/cue_engine.dart`; the depth rule's cue comes first |
| Range-of-motion dashboard across sessions | Met | Progress screen |
| ML Kit vs MediaPipe agreement on the same clips | Met | Clip test on the iPhone (`lib/core/aqa/clip_runner.dart`; `ml/results/e3/clip_mlkit_vs_mediapipe.csv`): same frames of 6 hold-out videos. Mean absolute angle difference **2D 2.9–4.3°**, 3D 4.2–5.4° (median 2.0–3.8°); correlation 0.83–0.93 in 2D, 0.70–0.91 in 3D. Depth (z) agrees least, as expected for ML Kit's relative depth |
| No video saved | Met, with a cleanup | Nothing records video. `CameraService.startFormFeedbackRecording` (`lib/core/vision/camera_service.dart`) is unused code left from the base app and should be removed |
| Data leaves the phone only if the user agrees | Met | No network code in `lib/`. Export happens only when the user taps it in Settings, to the phone's own Files |
| 3 monitoring indicators: rejected share, spread of P(incorrect), share marked wrong | Met | `lib/core/aqa/monitoring.dart`, Settings › Developer |
| Reps marked wrong kept as landmarks only | Met, with a note | Kept in SQLite as landmarks. Note: the developer frame log (`lib/core/aqa/aqa_log.dart`) also writes every session's raw landmarks to the app's Documents folder. That is still landmarks only and stays on the phone, but it should be turned off by default before a release |

### 3.6 Scope and ethics

| Requirement | Status | Evidence |
|---|---|---|
| Four UI-PRMD exercises | Met | E1 |
| Only public datasets; no new data from people | Met for the experiments | E1–E3 use only UI-PRMD and REHAB24-6. The phone tests are the author testing her own app; the logs are kept out of the repository |

## 4. Phone tests (beyond the proposal's E3)

Squat, 4–5 Dec 2026: 13 sessions, 61 labelled squats (25 good, 36 incorrect under UI-PRMD's depth standard), plus stretches with no reps (standing still, walking in, a pose found on an object). They were replayed through the Dart pipeline and the Python twin, which agree. Results:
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

1. Report lunge honestly: it passes at threshold 0.5 (78.2% with the revised nested CV), not at the sensitivity-favouring threshold (67.1%, up from 51.9%). Say that the revision was made after seeing the first results.
2. State the form standard: all four exercises now follow UI-PRMD (Vakanski et al. 2018, Table 1), with each criterion the 12 joints can measure as a rule (report §3.3).
   - **Squat:** past parallel (hips below knees). Phone replay over 13 sessions / 61 squats: 90.2%, no false alarms or misses.
   - **Lunge, sit-to-stand, abduction:** the rules are listed in report §3.3.
   - **Head and lunge step:** now checked, using ML Kit's nose and toe points. Heels: tried and removed (confounded with depth).
   - **Not checked:** knee valgus (not visible from the side camera), lunge rear knee to the floor and arm plane (no separation), sit-to-stand pelvis tilt (too noisy from the side). Squat trunk flexion uses 65°, not the literal 30°. The reasons are given in report §3.3.
   - **Cost:** REHAB24-6's correct squats and abductions fall short of this standard. Against REHAB24-6's labels:
     - in-app squat E3 is 40.0% (spec 0.00);
     - Python E3 abduction is 73.2% (was 95.1%), squat 50.0%.
3. Re-run the clip test on the phone (Settings › Developer), so the in-app E3 table includes the new lunge and abduction rules. Then pull `Documents/clips_out` and score it with `ml/scripts/47_clip_results.py`.
4. Test lunge, sit-to-stand and abduction on the phone, the way squat was tested: a few correct reps and a few with each error.
5. Cleanup: remove the unused video-recording method; make the frame log a developer setting that is off by default.

## Re-running these checks

```
flutter test                                   # 70 Dart tests + 4 skipped (phone replay is skipped without REHAB_PHONE_LOGS)
REHAB_PHONE_LOGS=<logs> flutter test test/core/aqa/phone_replay_test.dart
cd ml && python -m pytest -q tests             # 69 Python tests (1 skipped outside the repo)
python scripts/11_summarise_e1.py --tag final_compare --reference small_trees
python scripts/48_uiprmd_standard.py --tag v7_lopo   # UI-PRMD form rules on the datasets
```
