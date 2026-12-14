"""E3b: score the models *in the app folder* on the hold-out people, end to end.

Scoring only: nothing is trained, chosen or written to the app. Reads the spec and the
exported model files (trees JSON or int8 TFLite, per the spec's `deploy`), so it tests what
the phone runs. Each hold-out video (app camera, MediaPipe landmarks) goes through the app's
pipeline twin: rep segmenter -> quality gating / preprocessing -> canonical side -> model ->
verdict (rehab.rules.verdict). Replaces the E3b part of 42_final_model_e3.py, which trained
the models of 4 Dec 2026 itself.

Run once, after the models and the spec are frozen: people 5 and 7 were already looked at in
the earlier rounds, so this is not a first look, and nothing may be tuned on it.

    python scripts/53_score_e3.py --app <app root>

Writes results/e3/e3_summary.csv and e3_reps.csv (same columns as before, so
47_clip_results.py can compare the phone's verdicts with them).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.config import E3_HOLDOUT, REHAB24_DIR, RESULTS_DIR
from rehab.cues import cue_values
from rehab.evaluate import metrics
from rehab.io_rehab24 import camera_for, load_segmentation, video_path
from rehab.preprocess import preprocess_rep
from rehab.rules import rule_failures, verdict


def _script(name: str):
    path = Path(__file__).with_name(name)
    sp = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


E3 = _script("42_final_model_e3.py")  # segment_video, LEAD_MS, SETTLE_MS
REPLAY = _script("45_replay_phone.py")  # predictor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    root = Path(ap.parse_args().app)
    spec = json.loads((root / "assets/models/preprocess_spec.json").read_text())
    rows, summ = [], []
    for ex in ("deep_squat", "inline_lunge", "shoulder_abduction"):
        e = spec["exercises"][ex]
        predict = REPLAY.predictor(root, e, ex)
        seg = [r for r in load_segmentation() if r.exercise == ex and r.subject in E3_HOLDOUT]
        nt = nd = 0
        start = len(rows)
        for vid in sorted({r.video_id for r in seg}):
            rr = sorted([r for r in seg if r.video_id == vid], key=lambda r: r.first_frame)
            v = video_path(rr[0], camera_for(rr[0]))
            z = np.load(REHAB24_DIR / "blazepose" / v.parent.name /
                        v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
            lm, t, wh = z["lm"], z["t_ms"].astype(float), tuple(z["wh"].tolist())
            xyz, conf, wins = E3.segment_video(spec, ex, lm, t, wh)
            truth = [(t[r.first_frame], t[min(r.last_frame, len(t) - 1)], r) for r in rr]
            used = set()
            nd, nt = nd + len(wins), nt + len(truth)
            for w in wins:
                a = max(0, int(np.searchsorted(t, w.start_ms)) - spec["pre_pad_frames"])
                b = int(np.searchsorted(t, w.end_ms, side="right"))
                pre = preprocess_rep(xyz[a:b], spec, conf=conf[a:b], t_ms=t[a:b], start_ms=float(w.start_ms),
                                     zscore=False, quality=e["quality"])
                ms, me = w.start_ms + E3.LEAD_MS, w.end_ms - E3.SETTLE_MS
                best_j, best = None, 0.0
                for j, (c, d, _) in enumerate(truth):
                    if j not in used:
                        iou = max(0.0, min(me, d) - max(ms, c)) / (max(me, d) - min(ms, c))
                        if iou > best:
                            best_j, best = j, iou
                row = {"exercise": ex, "video": vid, "start_ms": w.start_ms, "end_ms": w.end_ms,
                       "matched": best_j is not None and best >= 0.3, "iou": best,
                       "rejected": pre.reject_reason is not None, "reject_reason": pre.reject_reason or ""}
                if row["matched"]:
                    used.add(best_j)
                    gt = truth[best_j][2]
                    row.update(rep_id=gt.rep_id, subject=gt.subject, y=gt.label)
                    if pre.reject_reason is None:
                        p = predict(pre.raw_features)
                        failed = rule_failures(cue_values(pre.raw_features[:, 36:45], pre.raw_features[:, :36]),
                                               e.get("rules", []), shallow=w.shallow)
                        inc = verdict(p, e, failed)
                        # p: what decides the verdict (1 where a deciding rule failed), for 47_clip_results.py
                        row.update(p=1.0 if inc and p < e["threshold"] else p, p_model=p, incorrect=inc,
                                   rules_failed=",".join(failed), shallow=w.shallow)
                rows.append(row)
        g = pd.DataFrame(rows[start:])
        m = g[g.matched]
        s = m[~m.rejected]
        y, h = s.y.astype(int).values, s.incorrect.astype(float).values
        em = metrics(y, h, 0.5)
        summ.append({"exercise": ex, "deploy": e["deploy"], "variant": e["trees" if e["deploy"] == "trees" else "model"]["variant"],
                     "threshold": e["threshold"], "holdout_reps": nt, "detected": nd, "matched": len(m),
                     "det_precision": len(m) / nd, "det_recall": len(m) / nt, "rejected_of_matched": float(m.rejected.mean()),
                     "scored": len(s), "e2e_accuracy": em["accuracy"], "e2e_balanced": em["balanced_accuracy"],
                     "e2e_sensitivity": em["sensitivity"], "e2e_specificity": em["specificity"],
                     "auroc": metrics(y, s.p_model.astype(float).values)["auroc"]})
    out = RESULTS_DIR / "e3"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "e3_reps.csv", index=False)
    t = pd.DataFrame(summ)
    t.to_csv(out / "e3_summary.csv", index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    main()
