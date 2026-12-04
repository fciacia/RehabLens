"""How much to trust BlazePose image-landmark depth (z).

The image landmarks' z ("roughly the scale of x") is too large: a straight standing
knee reads ~125 deg in 3D but ~176 deg in 2D. For z_scale in a grid, run every
REHAB24-6 rep (app camera) through the app pipeline with z multiplied by z_scale, and
compare the 9 angle channels with the same rep's mocap features. ML Kit's z is built
the same way, so the chosen scale goes into preprocess_spec.json ("z_scale"), to be
re-checked on ML Kit output on the phone.

Writes results/rehab24_z_scale_fit.csv.

    python scripts/24_fit_z_scale.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rehab.config import REHAB24_DIR, RESULTS_DIR
from rehab.dataset import rehab24_mocap_features
from rehab.io_rehab24 import camera_for, load_segmentation, video_path
from rehab.joint_maps import BLAZEPOSE_33
from rehab.kinematics import ANGLE_NAMES
from rehab.preprocess import preprocess_rep, to_canonical
from rehab.spec import build_spec

GRID = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")


def main() -> None:
    spec = build_spec(dims=3)
    idx = list(BLAZEPOSE_33["shared"])
    pad = spec["pre_pad_frames"]
    rows, cache = [], {}
    for ex in EXERCISES:
        m = rehab24_mocap_features(ex)
        mocap = {r: m.x[i, :, 36:] for i, r in enumerate(m.rep_ids)}
        q = spec["exercises"][ex]["quality"]
        for r in load_segmentation():
            if r.exercise != ex or r.rep_id not in mocap:
                continue
            v = video_path(r, camera_for(r))
            p = REHAB24_DIR / "blazepose" / v.parent.name / (
                v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
            if p not in cache:
                cache[p] = dict(np.load(p))
            z = cache[p]
            a, b = max(0, r.first_frame - pad), min(len(z["lm"]), r.last_frame + 1)
            w = z["lm"][a:b]
            conf = np.nan_to_num(w[:, idx, 3], nan=0.0)
            xyz = to_canonical(np.nan_to_num(w[:, idx, :3], nan=0.0), "mediapipe", tuple(z["wh"].tolist()))
            start = float(z["t_ms"][r.first_frame])
            for s in GRID:
                j = xyz.copy()
                j[..., 2] *= s
                res = preprocess_rep(j, spec, conf=conf, t_ms=z["t_ms"][a:b], start_ms=start, zscore=False, quality=q)
                if res.reject_reason:
                    continue
                err = np.abs(res.raw_features[:, 36:] - mocap[r.rep_id]).mean(0)
                rows.append({"exercise": ex, "rep_id": r.rep_id, "z_scale": s,
                             **{f"mae_{n}": float(e) for n, e in zip(ANGLE_NAMES, err)}})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS_DIR / "rehab24_z_scale_fit.csv", index=False)
    cols = [c for c in d.columns if c.startswith("mae_")]
    d["mae_all"] = d[cols].mean(1)
    pd.set_option("display.width", 200)
    print("Mean |angle error| vs mocap (deg), all 9 angles:")
    print(d.groupby(["z_scale", "exercise"]).mae_all.mean().unstack().round(1))
    print("\nPer angle, all exercises:")
    print(d.groupby("z_scale")[cols].mean().round(1))


if __name__ == "__main__":
    main()
