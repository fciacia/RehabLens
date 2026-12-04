"""Score the app's clip test (lib/core/aqa/clip_runner.dart; frames from 46_make_clips.py).

(a) ML Kit vs MediaPipe (proposal V-F): on the same frames, compare the 12 shared
    joints from ML Kit on the phone with MediaPipe on the Mac, after the same
    normalisation (canonical axes, pelvis origin, torso scale, body rotation per
    frame). Reports per exercise and angle: frames where both see the joints, mean
    and median absolute angle difference (3D and 2D) and correlation, plus the mean
    distance of the normalised 2D joints in torso lengths.
(b) E3 in the app (proposal Table 4): the app's own rep windows and verdicts
    (ML Kit -> segmenter -> preprocessing -> shipped trees -> rules) against the
    REHAB24-6 annotations, scored like scripts/42_final_model_e3.py, and compared
    with the Python twin's verdicts on MediaPipe (results/e3/e3_reps.csv).

    python scripts/47_clip_results.py --app-out <pulled Documents/clips_out> --clips phone/clips

Writes results/e3/clip_mlkit_vs_mediapipe.csv, clip_e3_reps.csv, clip_e3_summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.config import APP_ROOT, E3_HOLDOUT, REHAB24_DIR, RESULTS_DIR
from rehab.evaluate import metrics
from rehab.io_rehab24 import camera_for, load_segmentation, video_path
from rehab.joint_maps import BLAZEPOSE_33
from rehab.kinematics import ANGLE_NAMES, THREE_POINT_ANGLES
from rehab.preprocess import three_point_angles, to_canonical, trunk_lean_deg

LEAD_MS, SETTLE_MS = 350, 400
CONF = 0.5
TRUNK_JOINTS = (0, 1, 6, 7)


def load_mlkit(path: Path, joints: list[str], z_scale: float):
    rows = list(csv.DictReader(path.open()))
    xyz = np.zeros((len(rows), len(joints), 3))
    conf = np.zeros((len(rows), len(joints)))
    for i, r in enumerate(rows):
        for j, n in enumerate(joints):
            if r[f"{n}_x"] == "":
                continue
            xyz[i, j] = [float(r[f"{n}_x"]), float(r[f"{n}_y"]), float(r[f"{n}_z"]) * z_scale]
            conf[i, j] = float(r[f"{n}_c"])
    return xyz, conf


def per_frame_normalised(j: np.ndarray) -> np.ndarray:
    """Pelvis origin, torso-length scale and body rotation of each frame on its own
    (Eq. 1 with one reference frame); NaN where the trunk is degenerate."""
    out = np.full_like(j, np.nan)
    mh, ms = 0.5 * (j[:, 6] + j[:, 7]), 0.5 * (j[:, 0] + j[:, 1])
    s = np.linalg.norm(ms - mh, axis=-1)
    for t in range(len(j)):
        if s[t] < 1e-9:
            continue
        y = (ms[t] - mh[t]) / s[t]
        if j.shape[-1] == 2:
            r = np.array([[y[1], -y[0]], [y[0], y[1]]])
        else:
            hip = j[t, 6] - j[t, 7]
            x = hip - (hip @ y) * y
            if np.linalg.norm(x) < 1e-9:
                continue
            x /= np.linalg.norm(x)
            r = np.stack([x, y, np.cross(x, y)])
        out[t] = ((j[t] - mh[t]) @ r.T) / s[t]
    return out


def angles(j: np.ndarray) -> np.ndarray:
    return np.concatenate([three_point_angles(j), trunk_lean_deg(j)[:, None]], -1)


def agreement(ex: str, mk: tuple, mp: tuple) -> list[dict]:
    (xk, ck), (xp, cp) = mk, mp
    rows = []
    for dims in (3, 2):
        ak, ap = angles(xk[..., :dims]), angles(xp[..., :dims])
        for a, name in enumerate(ANGLE_NAMES):
            js = TRUNK_JOINTS if name == "trunk_lean" else THREE_POINT_ANGLES[a][1:]
            ok = (ck[:, js] >= CONF).all(1) & (cp[:, js] >= CONF).all(1) & np.isfinite(ak[:, a]) & np.isfinite(ap[:, a])
            d = np.abs(ak[ok, a] - ap[ok, a])
            rows.append({"exercise": ex, "dims": dims, "measure": name, "frames_both": int(ok.sum()),
                         "frames": len(ok), "mae_deg": float(d.mean()) if ok.any() else np.nan,
                         "median_ae_deg": float(np.median(d)) if ok.any() else np.nan,
                         "r": float(np.corrcoef(ak[ok, a], ap[ok, a])[0, 1]) if ok.sum() > 2 else np.nan})
    nk, npp = per_frame_normalised(xk[..., :2]), per_frame_normalised(xp[..., :2])
    for j in range(12):
        ok = (ck[:, j] >= CONF) & (cp[:, j] >= CONF) & (ck[:, TRUNK_JOINTS] >= CONF).all(1) & \
             (cp[:, TRUNK_JOINTS] >= CONF).all(1) & np.isfinite(nk[:, j, 0]) & np.isfinite(npp[:, j, 0])
        d = np.linalg.norm(nk[ok, j] - npp[ok, j], axis=-1)
        rows.append({"exercise": ex, "dims": 2, "measure": f"joint{j}_dist_torso", "frames_both": int(ok.sum()),
                     "frames": len(ok), "mae_deg": float(d.mean()) if ok.any() else np.nan,
                     "median_ae_deg": float(np.median(d)) if ok.any() else np.nan, "r": np.nan})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-out", required=True, help="Documents/clips_out pulled from the phone")
    ap.add_argument("--clips", required=True, help="the clip folders (meta.json) given to the phone")
    ap.add_argument("--spec", default=str(APP_ROOT / "assets" / "models" / "preprocess_spec.json"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "e3"))
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    seg_rows = [r for r in load_segmentation() if r.subject in E3_HOLDOUT]
    twin = pd.read_csv(RESULTS_DIR / "e3" / "e3_reps.csv")
    agree, reps, summ = [], [], []
    for meta_path in sorted(Path(args.clips).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        ex, vid, clip = meta["exercise"], meta["video"], meta_path.parent.name
        sig = Path(args.app_out) / f"{clip}_{ex}_signal.csv"
        if not sig.exists():
            print("missing", sig)
            continue
        rr = sorted([r for r in seg_rows if r.video_id == vid], key=lambda r: r.first_frame)
        v = video_path(rr[0], camera_for(rr[0]))
        z = np.load(REHAB24_DIR / "blazepose" / v.parent.name /
                    v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
        lm, t = z["lm"], z["t_ms"].astype(float)
        idx = list(BLAZEPOSE_33["shared"])
        mp = (to_canonical(np.nan_to_num(lm[:, idx, :3]), "mediapipe", tuple(z["wh"].tolist()),
                           z_scale=spec["z_scale"]), np.nan_to_num(lm[:, idx, 3]))
        mk = load_mlkit(sig, spec["joints"], spec["z_scale"])
        assert len(mk[0]) == len(t), f"{clip}: {len(mk[0])} ML Kit frames vs {len(t)}"
        agree += agreement(ex, mk, mp)

        # (b) the app's own windows and verdicts
        thr = spec["exercises"][ex]["threshold"]
        wins = [json.loads(line) for line in (Path(args.app_out) / f"{clip}_{ex}_reps.jsonl").open()]
        truth = [(t[r.first_frame], t[min(r.last_frame, len(t) - 1)], r) for r in rr]
        used = set()
        for w in wins:
            ms, me = w["start_ms"] + LEAD_MS, w["end_ms"] - SETTLE_MS
            best_j, best_iou = None, 0.0
            for j, (c, d, _) in enumerate(truth):
                if j in used:
                    continue
                iou = max(0.0, min(me, d) - max(ms, c)) / (max(me, d) - min(ms, c))
                if iou > best_iou:
                    best_j, best_iou = j, iou
            row = {"exercise": ex, "video": vid, "start_ms": w["start_ms"], "end_ms": w["end_ms"],
                   "shallow": w.get("shallow"), "rejected": w["rejected"], "reject_reason": w["reject_reason"],
                   "p_app": w["p_incorrect"], "rules_failed": ",".join(w.get("rules_failed") or []),
                   "incorrect_app": w["incorrect"], "matched": best_j is not None and best_iou >= 0.3,
                   "iou": best_iou}
            if row["matched"]:
                used.add(best_j)
                gt = truth[best_j][2]
                row.update(rep_id=gt.rep_id, y=gt.label)
            reps.append(row)
        for j, (_, _, gt) in enumerate(truth):
            if j not in used:
                reps.append({"exercise": ex, "video": vid, "rep_id": gt.rep_id, "y": gt.label, "missed": True})
    agree_df = pd.DataFrame(agree)
    out = Path(args.out)
    agree_df.to_csv(out / "clip_mlkit_vs_mediapipe.csv", index=False)
    reps_df = pd.DataFrame(reps)
    reps_df["missed"] = reps_df["missed"].fillna(False).astype(bool) if "missed" in reps_df else False
    reps_df.to_csv(out / "clip_e3_reps.csv", index=False)
    for ex, g in reps_df.groupby("exercise"):
        det = g[~g.missed]
        m = det[det.matched.astype(bool)]
        scored = m[~m.rejected.astype(bool)]
        n_truth = int(len(m) + g.missed.sum())
        em = metrics(scored.y.astype(int).values, scored.incorrect_app.astype(float).values, 0.5) \
            if len(scored) else {}
        # same reps through the Python twin on MediaPipe landmarks
        tw = twin[(twin.exercise == ex) & twin.rep_id.notna() & twin.p.notna()].set_index("rep_id")
        both = scored[scored.rep_id.isin(tw.index)]
        thr = spec["exercises"][ex]["threshold"]
        agree_v = float((both.incorrect_app.astype(bool).values ==
                         (tw.loc[both.rep_id, "p"].values >= thr)).mean()) if len(both) else np.nan
        summ.append({"exercise": ex, "holdout_reps": n_truth, "detected": len(det), "matched": len(m),
                     "det_precision": len(m) / len(det) if len(det) else np.nan,
                     "det_recall": len(m) / n_truth if n_truth else np.nan,
                     "rejected_of_matched": float(m.rejected.astype(bool).mean()) if len(m) else np.nan,
                     "scored": len(scored), "e2e_accuracy": em.get("accuracy"),
                     "e2e_sensitivity": em.get("sensitivity"), "e2e_specificity": em.get("specificity"),
                     "verdict_agreement_with_mediapipe_twin": agree_v, "n_both": len(both)})
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "clip_e3_summary.csv", index=False)
    print(summary.to_string())
    a = agree_df[agree_df.measure.isin(ANGLE_NAMES)]
    print(a.groupby(["exercise", "dims"])[["mae_deg", "median_ae_deg", "r"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
