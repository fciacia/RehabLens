"""M4 (item 3.2): tune the app's rep segmenter on whole REHAB24-6 videos.

Runs the Python twin of the app's segmenter (rehab.segmenter) over the BlazePose
landmarks of every Ex1/5/6 video, from the app's camera, with the app's coordinate
steps (canonical frame, z_scale) and its confidence rule. Detected windows are
matched one-to-one to the annotated repetitions (Segmentation.csv) by IoU >= 0.3.

Thresholds are searched as margins below (or above, for rising angles) the nominal
resting angle `rest_deg`, chosen by F1 on the people outside the E3 hold-out; the
hold-out people are reported separately and never used for the choice.

Writes results/segmenter_sim_grid.csv and results/segmenter_sim_best.csv.

    python scripts/31_segmenter_sim.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from rehab.config import E3_HOLDOUT, REHAB24_DIR, RESULTS_DIR
from rehab.io_rehab24 import camera_for, load_segmentation, video_path
from rehab.joint_maps import BLAZEPOSE_33
from rehab.preprocess import to_canonical
from rehab.segmenter import match, run, segmenter_signal
from rehab.spec import build_spec

EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")
ENTER, DEPTH, EXIT = (10, 20, 30, 40), (35, 50, 65, 80), (5, 15, 25)


def video_signals(spec):
    idx = list(BLAZEPOSE_33["shared"])
    rows = [r for r in load_segmentation() if r.exercise in EXERCISES]
    out = []
    for vid in sorted({r.video_id for r in rows}):
        rr = [r for r in rows if r.video_id == vid]
        r0 = rr[0]
        cam = camera_for(r0)
        v = video_path(r0, cam)
        z = np.load(REHAB24_DIR / "blazepose" / v.parent.name /
                    v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
        lm, t = z["lm"], z["t_ms"].astype(float)
        conf = np.nan_to_num(lm[:, idx, 3], nan=0.0)
        xyz = to_canonical(np.nan_to_num(lm[:, idx, :3], nan=0.0), "mediapipe", tuple(z["wh"].tolist()),
                           z_scale=spec["z_scale"])
        seg = spec["exercises"][r0.exercise]["segmenter"]
        sig = [segmenter_signal(seg["signal"], xyz[i], conf[i], spec["conf_threshold"]) for i in range(len(t))]
        truth = [(t[r.first_frame], t[min(r.last_frame, len(t) - 1)]) for r in rr]
        out.append({"video": vid, "exercise": r0.exercise, "subject": r0.subject, "t": t, "sig": sig,
                    "truth": truth})
    return out


def thresholds(seg, e, d, x):
    rest, sgn = seg["rest_deg"], (-1 if seg["inverted"] else 1)
    return {**seg, "enter_deg": rest - sgn * e, "bottom_deg": rest - sgn * d, "exit_deg": rest - sgn * x}


def score(videos, seg):
    tp = nd = nt = 0
    for v in videos:
        wins = run(seg, v["t"], v["sig"])
        a, b, c = match([(w.start_ms + 350, w.end_ms - 400) for w in wins], v["truth"])
        tp, nd, nt = tp + a, nd + b, nt + c
    p = tp / nd if nd else 0.0
    r = tp / nt if nt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), nd, nt


def main() -> None:
    spec = build_spec()
    vids = video_signals(spec)
    rows = []
    for ex in EXERCISES:
        seg0 = spec["exercises"][ex]["segmenter"]
        dev = [v for v in vids if v["exercise"] == ex and v["subject"] not in E3_HOLDOUT]
        hold = [v for v in vids if v["exercise"] == ex and v["subject"] in E3_HOLDOUT]
        cands = [("current", seg0)] + [
            (f"e{e}_d{d}_x{x}", thresholds(seg0, e, d, x))
            for e, d, x in itertools.product(ENTER, DEPTH, EXIT) if x < e and d > e]
        for name, seg in cands:
            p, r, f1, nd, nt = score(dev, seg)
            rows.append({"exercise": ex, "setting": name, "precision": p, "recall": r, "f1": f1,
                         "detected": nd, "truth": nt, "enter_deg": seg["enter_deg"],
                         "bottom_deg": seg["bottom_deg"], "exit_deg": seg["exit_deg"]})
        g = pd.DataFrame([r for r in rows if r["exercise"] == ex])
        best = g.sort_values(["f1", "recall"], ascending=False).iloc[0]
        seg_b = {**seg0, "enter_deg": best.enter_deg, "bottom_deg": best.bottom_deg, "exit_deg": best.exit_deg}
        hp, hr, hf, hd, ht = score(hold, seg_b)
        cp, cr, cf, _, _ = score(hold, seg0)
        cur = g[g.setting == "current"].iloc[0]
        print(f"{ex}: current dev P={cur.precision:.2f} R={cur.recall:.2f} F1={cur.f1:.2f} | "
              f"best {best.setting} (enter {best.enter_deg:.0f}, bottom {best.bottom_deg:.0f}, exit {best.exit_deg:.0f}) "
              f"dev P={best.precision:.2f} R={best.recall:.2f} F1={best.f1:.2f} | hold-out current F1={cf:.2f}, "
              f"best P={hp:.2f} R={hr:.2f} F1={hf:.2f} ({hd}/{ht})")
        rows.append({"exercise": ex, "setting": "best_on_holdout", "precision": hp, "recall": hr, "f1": hf,
                     "detected": hd, "truth": ht, "enter_deg": best.enter_deg, "bottom_deg": best.bottom_deg,
                     "exit_deg": best.exit_deg})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS_DIR / "segmenter_sim_grid.csv", index=False)
    best = (d[d.setting != "best_on_holdout"].sort_values(["f1", "recall"], ascending=False)
            .groupby("exercise").head(1))
    best.to_csv(RESULTS_DIR / "segmenter_sim_best.csv", index=False)


if __name__ == "__main__":
    main()
