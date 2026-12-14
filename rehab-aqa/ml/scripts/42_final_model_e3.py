"""M6: final shipped model + E3b (end-to-end on the hold-out people), simulated.

1. Training set per exercise (squat, lunge, abduction), chosen by LOSO on the REHAB24-6
   people outside the E3 hold-out, with the shipped model (small trees, the config the
   E1 nested CV chose most often):
     rehab_only   REHAB24-6 BlazePose training people
     pooled       UI-PRMD (all) + REHAB24-6 BlazePose training people (README M6 plan)
   Sit-to-stand is not in REHAB24-6: UI-PRMD only.
2. The chosen set (all non-hold-out people) trains the final model, exported as
   assets/models/trees_<exercise>.json (+ spec `trees` block).
3. E3b: each hold-out video (app camera, MediaPipe landmarks) goes through the app's
   pipeline twin: rep segmenter (rehab.segmenter, tuned thresholds) -> window with
   pre-pad -> quality gating / preprocessing -> canonical side -> trees -> verdict
   (the app spec's threshold; a failed rule, rehab.rules, makes the rep incorrect only
   where the spec's rules_decide is true).
   Detected reps are matched to the annotated ones (IoU >= 0.3): rep-detection
   precision / recall, reject rate and end-to-end accuracy on matched reps; plus the
   accuracy with the annotated windows (oracle segmentation).

Writes results/e3/e3_summary.csv, results/e3/e3_reps.csv, results/e3/training_choice.csv.

    python scripts/42_final_model_e3.py --out <app root>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import E3_HOLDOUT, REHAB24_DIR, RESULTS_DIR
from rehab.dataset import loso_folds, rehab24_blazepose_features, uiprmd_features
from rehab.evaluate import metrics
from rehab.io_rehab24 import camera_for, load_segmentation, video_path
from rehab.joint_maps import BLAZEPOSE_33
from rehab.models.adapters import SmallTreeAdapter, tree_nodes
from rehab.preprocess import preprocess_rep, to_canonical
from rehab.cues import cue_values
from rehab.rules import rule_failures
from rehab.segmenter import RepSegmenter, body_motion, pose_jump, segmenter_signal, shallow_is_rep
from rehab.spec import build_spec

SHARED = ("deep_squat", "inline_lunge", "shoulder_abduction")
LEAD_MS, SETTLE_MS = 350, 400


def fit_predict(ad, cfg, xtr, ytr, xte, seeds=2):
    return np.mean([ad.predict(ad.fit(xtr, ytr, cfg, s), xte) for s in range(seeds)], 0)


def segment_video(spec, ex, lm, t, wh):
    idx = list(BLAZEPOSE_33["shared"])
    conf = np.nan_to_num(lm[:, idx, 3], nan=0.0)
    xyz = to_canonical(np.nan_to_num(lm[:, idx, :3], nan=0.0), "mediapipe", wh, z_scale=spec["z_scale"])
    seg = spec["exercises"][ex]["segmenter"]
    s = RepSegmenter(seg, lead_ms=LEAD_MS, settle_ms=SETTLE_MS)
    wins = []
    for i in range(len(t)):
        w = s.update(int(t[i]), segmenter_signal(seg["signal"], xyz[i], conf[i], spec["conf_threshold"]))
        if w is None:
            continue
        a = max(0, int(np.searchsorted(t, w.start_ms)) - spec["pre_pad_frames"])
        b = int(np.searchsorted(t, w.end_ms, side="right"))
        jump = pose_jump(xyz[a:b], conf[a:b], spec["conf_threshold"])
        if spec.get("max_pose_jump") is not None and jump is not None and jump > spec["max_pose_jump"]:
            s.discard_last()  # not a person, as aqa_session.dart
            continue
        if w.shallow:  # body-motion checks, as aqa_session.dart
            if not shallow_is_rep(seg, body_motion(xyz[a:b], conf[a:b], t[a:b], w.start_ms + LEAD_MS,
                                                   spec["conf_threshold"])):
                s.discard_last()
                continue
        wins.append(w)
    return xyz, conf, wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="app root that holds assets/models/preprocess_spec.json")
    ap.add_argument("--small-tag", default="v5_small_trees")
    args = ap.parse_args()
    root = Path(args.out)
    spec_path = root / "assets" / "models" / "preprocess_spec.json"
    app_spec = json.loads(spec_path.read_text())
    spec = build_spec()
    ad = SmallTreeAdapter()
    preds = pd.read_csv(RESULTS_DIR / "e1" / args.small_tag / "small_trees_predictions.csv")
    out = RESULTS_DIR / "e3"
    out.mkdir(parents=True, exist_ok=True)
    choice_rows, rep_rows, summ = [], [], []
    models = {}

    for ex in ("deep_squat", "inline_lunge", "sit_to_stand", "shoulder_abduction"):
        cfg = json.loads(Counter(preds[preds.exercise == ex].drop_duplicates("fold").config).most_common(1)[0][0])
        u = uiprmd_features(ex, 3)
        ux = canonical_side(u.x, ex, 3)[..., :45]
        if ex not in SHARED:
            models[ex] = (ad.fit(ux, u.y, cfg, 0), cfg, "uiprmd")
            continue
        b = rehab24_blazepose_features(ex)
        bx = canonical_side(b.x, ex, 3)[..., :45]
        dev = ~np.isin(b.subjects, E3_HOLDOUT)
        x, y, s = bx[dev], b.y[dev], b.subjects[dev]
        res = {}
        for name in ("rehab_only", "pooled"):
            p = np.zeros(len(y))
            for f in loso_folds(s):
                xtr, ytr = x[f.train_idx], y[f.train_idx]
                if name == "pooled":
                    xtr, ytr = np.concatenate([ux, xtr]), np.concatenate([u.y, ytr])
                p[f.test_idx] = fit_predict(ad, cfg, xtr, ytr, x[f.test_idx])
            m = metrics(y, p, 0.5)
            res[name] = m["accuracy"]
            choice_rows.append({"exercise": ex, "training": name, "loso_accuracy": m["accuracy"],
                                "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                                "auroc": m["auroc"], "n": len(y), "people": len(set(s))})
        best = max(res, key=res.get)
        xtr, ytr = (np.concatenate([ux, x]), np.concatenate([u.y, y])) if best == "pooled" else (x, y)
        models[ex] = (ad.fit(xtr, ytr, cfg, 0), cfg, best)
        print(f"{ex}: LOSO rehab_only={res['rehab_only']:.3f} pooled={res['pooled']:.3f} -> {best}", flush=True)

        # E3b on the hold-out people, with the app's threshold and rules (a failed rule = incorrect).
        thr = app_spec["exercises"][ex].get("threshold", 0.5)
        rules = app_spec["exercises"][ex].get("rules", [])
        rules_decide = app_spec["exercises"][ex].get("rules_decide", True)

        def with_rules(p, raw):
            return 1.0 if rules_decide and rule_failures(cue_values(raw[:, 36:45], raw[:, :36]), rules) else float(p)

        fit = models[ex][0]
        hb = ~dev
        oracle_p = np.array([with_rules(q, a) for q, a in zip(ad.predict(fit, bx[hb]), b.x[hb])])
        om = metrics(b.y[hb], oracle_p, thr)
        rows = [r for r in load_segmentation() if r.exercise == ex and r.subject in E3_HOLDOUT]
        tp = nd = nt = n_rej = 0
        y_e2e, p_e2e = [], []
        for vid in sorted({r.video_id for r in rows}):
            rr = sorted([r for r in rows if r.video_id == vid], key=lambda r: r.first_frame)
            v = video_path(rr[0], camera_for(rr[0]))
            z = np.load(REHAB24_DIR / "blazepose" / v.parent.name /
                        v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
            lm, t, wh = z["lm"], z["t_ms"].astype(float), tuple(z["wh"].tolist())
            xyz, conf, wins = segment_video(spec, ex, lm, t, wh)
            truth = [(t[r.first_frame], t[min(r.last_frame, len(t) - 1)], r) for r in rr]
            used = set()
            nd += len(wins)
            nt += len(truth)
            for w in wins:
                a0 = np.searchsorted(t, w.start_ms)
                a = max(0, a0 - spec["pre_pad_frames"])
                bnd = np.searchsorted(t, w.end_ms, side="right")
                pre = preprocess_rep(xyz[a:bnd], spec, conf=conf[a:bnd], t_ms=t[a:bnd], start_ms=float(w.start_ms),
                                     zscore=False, quality=spec["exercises"][ex]["quality"])
                # match by IoU on the movement part (window minus lead / settle)
                ms, me = w.start_ms + LEAD_MS, w.end_ms - SETTLE_MS
                best_j, best_iou = None, 0.0
                for j, (c, d, _) in enumerate(truth):
                    if j in used:
                        continue
                    inter = max(0.0, min(me, d) - max(ms, c))
                    iou = inter / (max(me, d) - min(ms, c))
                    if iou > best_iou:
                        best_j, best_iou = j, iou
                matched = best_j is not None and best_iou >= 0.3
                row = {"exercise": ex, "video": vid, "start_ms": w.start_ms, "end_ms": w.end_ms,
                       "matched": matched, "iou": best_iou, "rejected": pre.reject_reason is not None,
                       "reject_reason": pre.reject_reason or ""}
                if matched:
                    used.add(best_j)
                    tp += 1
                    gt = truth[best_j][2]
                    row.update(rep_id=gt.rep_id, subject=gt.subject, y=gt.label)
                    if pre.reject_reason is None:
                        xr = canonical_side(pre.raw_features[None].astype(np.float32), ex, 3)[..., :45]
                        p_model = float(ad.predict(fit, xr)[0])
                        failed = rule_failures(cue_values(pre.raw_features[:, 36:45], pre.raw_features[:, :36]), rules, shallow=w.shallow)
                        p = 1.0 if rules_decide and failed else p_model
                        row.update(p=p, p_model=p_model, rules_failed=",".join(failed), shallow=w.shallow)
                        y_e2e.append(gt.label)
                        p_e2e.append(p)
                    else:
                        n_rej += 1
                rep_rows.append(row)
        em = metrics(np.array(y_e2e), np.array(p_e2e), thr) if y_e2e else {"accuracy": np.nan}
        summ.append({"exercise": ex, "training": best, "threshold": thr, "rules": json.dumps(rules) if rules_decide else "[]",
                     "holdout_reps": nt, "detected": nd, "matched": tp,
                     "det_precision": tp / nd if nd else np.nan, "det_recall": tp / nt if nt else np.nan,
                     "rejected_of_matched": n_rej / tp if tp else np.nan, "scored": len(y_e2e),
                     "e2e_accuracy": em["accuracy"], "e2e_sensitivity": em.get("sensitivity"),
                     "e2e_specificity": em.get("specificity"), "oracle_accuracy": om["accuracy"],
                     "oracle_n": int(hb.sum())})
        print(f"  E3b {ex}: {summ[-1]}", flush=True)

    pd.DataFrame(choice_rows).to_csv(out / "training_choice.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(out / "e3_reps.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "e3_summary.csv", index=False)

    # Export the final models.

    for ex, (fit, cfg, src) in models.items():
        m = fit.model
        nodes = tree_nodes(m)
        assert nodes <= 80_000
        trees = []
        for est in m.estimators_:
            tt = est.tree_
            v = tt.value[:, 0, :]
            trees.append({"feature": tt.feature.tolist(), "threshold": [float(q) for q in tt.threshold],
                          "left": tt.children_left.tolist(), "right": tt.children_right.tolist(),
                          "p": [round(float(q), 6) for q in v[:, 1] / np.maximum(v.sum(1), 1e-12)]})
        variant = f"final_trees_{cfg['model']}_{cfg['features']}_{src}"
        rel = f"assets/models/trees_{ex}.json"
        (root / rel).write_text(json.dumps({"variant": variant, "features": cfg["features"], "channels": 45,
                                            "n_features": int(m.n_features_in_), "nodes": nodes, "trees": trees},
                                           separators=(",", ":")))
        app_spec["exercises"][ex]["trees"] = {"variant": variant, "file": rel, "canonical_side": True,
                                              "nodes": nodes, "config": cfg, "training": src}
        app_spec["exercises"][ex]["deploy"] = "trees"
        print(f"export {ex}: {variant} nodes={nodes}")
    spec_path.write_text(json.dumps(app_spec, indent=1))


if __name__ == "__main__":
    main()
