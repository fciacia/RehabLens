"""EDA question (iv): BlazePose landmark quality on REHAB24-6, and the reject rate.

For every annotated repetition (the app-placement camera, and the other camera when
it was extracted): the share of frames where each shared joint has visibility
< 0.5, the share of frames with no pose, and whether the rep passes the app's
quality rules (gaps <= 5 frames, missing <= 20%), with the per-exercise quality
groups (rehab.spec.DEFAULT_QUALITY) and, for comparison, the old all-12-joints rule.

Writes results/eda_blazepose_joint_missing.csv, results/eda_blazepose_reject.csv
and results/figs/eda/blazepose_joint_missing.png.

    python scripts/22_blazepose_quality.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rehab.config import FIG_DIR, REHAB24_DIR, RESULTS_DIR
from rehab.io_rehab24 import camera_for, load_segmentation, video_path, view_of
from rehab.joint_maps import BLAZEPOSE_33, SHARED_JOINTS
from rehab.preprocess import fill_gaps, missing_mask
from rehab.spec import build_spec


def npz_for(row, cam):
    v = video_path(row, cam)
    return REHAB24_DIR / "blazepose" / v.parent.name / (
        v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))


def main() -> None:
    spec = build_spec()
    idx = list(BLAZEPOSE_33["shared"])
    joint_rows, rep_rows = [], []
    cache = {}
    for r in load_segmentation():
        for cam in (17, 18):
            p = npz_for(r, cam)
            if not p.exists():
                continue
            if p not in cache:
                cache[p] = np.load(p)
            z = cache[p]
            w = z["lm"][r.first_frame: r.last_frame + 1]
            vis = np.nan_to_num(w[:, idx, 3], nan=0.0)
            for j, name in enumerate(SHARED_JOINTS):
                joint_rows.append({"exercise": r.exercise, "camera": cam, "view": view_of(r, cam),
                                   "app_camera": cam == camera_for(r), "joint": name,
                                   "low_vis_frac": float((vis[:, j] < 0.5).mean())})
            rule = {}
            for name, q in (("all12", None), ("exercise", spec["exercises"][r.exercise]["quality"])):
                miss = missing_mask(vis, len(w), spec["conf_threshold"], q)
                _, reason, frac = fill_gaps(np.zeros((len(w), 1)), miss, spec["max_gap_frames"],
                                            spec["max_missing_frac"])
                rule[name] = (reason, frac)
            (reason, frac), (reason12, _) = rule["exercise"], rule["all12"]
            rep_rows.append({"rejected_all12": reason12 is not None, "exercise": r.exercise, "camera": cam, "view": view_of(r, cam),
                             "app_camera": cam == camera_for(r), "rep_id": r.rep_id, "label": r.label,
                             "no_pose_frac": float((~z["found"][r.first_frame: r.last_frame + 1]).mean()),
                             "missing_frac": frac, "rejected": reason is not None, "reason": reason or ""})
    jd, rd = pd.DataFrame(joint_rows), pd.DataFrame(rep_rows)
    jd.to_csv(RESULTS_DIR / "eda_blazepose_joint_missing.csv", index=False)
    rd.to_csv(RESULTS_DIR / "eda_blazepose_reject.csv", index=False)

    pd.set_option("display.width", 200)
    print("Reject rate by exercise and camera view (per-exercise rule vs all 12 joints):")
    print(rd.groupby(["exercise", "view"]).agg(reps=("rep_id", "size"), reject_rate=("rejected", "mean"),
                                                reject_all12=("rejected_all12", "mean"),
                                                no_pose=("no_pose_frac", "mean")).round(3))
    t = jd.groupby(["exercise", "joint"]).low_vis_frac.mean().unstack(0)
    print("\nShare of rep frames with visibility < 0.5, by joint:")
    print(t.round(3))

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ax = t.loc[list(SHARED_JOINTS)].plot.bar(figsize=(9, 4))
    ax.set_ylabel("share of frames, visibility < 0.5")
    ax.set_title("BlazePose low-visibility frames per joint (REHAB24-6 reps)")
    plt.tight_layout()
    (FIG_DIR / "eda").mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "eda" / "blazepose_joint_missing.png", dpi=150)


if __name__ == "__main__":
    main()
