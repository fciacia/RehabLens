"""Replay phone sessions (the app's aqa frame logs) through the Python twin of the app.

Each `<stamp>_<exercise>_signal.csv` written by lib/core/aqa/aqa_log.dart holds every
camera frame's 12 joints (z divided back by z_scale) and confidences. This script runs
them through the same steps as the app: rep segmenter (with shallow reps), quality
gating and preprocessing, the shipped model (trees JSON or int8 TCN, per the spec) and the
exercise's rules, and scores the verdicts against hand-labelled events.

Labels: a JSON file {"<stamp>": [[t_seconds, "good"|"bad"], ...]} with the time of the
bottom of each repetition, relative to the first frame of the log. A window matches the
event whose time falls inside its movement part.

    python scripts/45_replay_phone.py --logs <dir with aqa logs> --labels results/phone/labels.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rehab.canonical import canonical_side
from rehab.config import APP_ROOT, RESULTS_DIR
from rehab.cues import cue_values
from rehab.extra_joints import EXTRA
from rehab.pose_gate import GATE_JOINTS, PoseGate
from rehab.preprocess import preprocess_rep
from rehab.rep_features import rep_features
from rehab.rules import rule_failures, verdict
from rehab.segmenter import RepSegmenter, body_motion, pose_jump, segmenter_signal, shallow_is_rep

LEAD_MS = 350


def predict_json(doc: dict, f: np.ndarray) -> float:
    f = f.astype(np.float32)
    ps = []
    for t in doc["trees"]:
        n = 0
        while t["left"][n] != -1:
            n = t["left"][n] if f[t["feature"][n]] <= t["threshold"][n] else t["right"][n]
        ps.append(t["p"][n])
    return float(np.mean(ps))


def predictor(root: Path, e: dict, ex: str):
    """P(incorrect) of one rep's raw features [100, 45], as AqaClassifier.classify."""
    if e["deploy"] == "trees":
        doc = json.loads((root / e["trees"]["file"]).read_text())
        return lambda raw: predict_json(
            doc, rep_features(canonical_side(raw[None].astype(np.float32), ex, 3)[..., :45], doc["features"])[0])
    from rehab.export import run_tflite  # noqa: PLC0415
    from rehab.train import add_delta  # noqa: PLC0415

    m = e["model"]
    blob = (root / m["file_int8"]).read_bytes()
    mean, std = np.array(m["zscore"]["mean"], np.float32), np.array(m["zscore"]["std"], np.float32)

    def p(raw):
        x = raw[None].astype(np.float32)
        if m["canonical_side"]:
            x = canonical_side(x, ex, 3)
        return float(run_tflite(blob, ((add_delta(x, m["delta_frames"]) - mean) / std).astype(np.float32))[0])

    return p


PHONE_LONG_SIDE = 640  # 480p camera (camera_service.dart ResolutionPreset.medium)


def load_log(path: Path, joints: list[str], z_scale: float):
    """Frames of a phone log the live app would have used: VisionEngine passes on only
    poses PoseGate takes for the person (logs from before the gate hold all of them).
    Also returns the first logged time, which the labels count from."""
    rows = list(csv.DictReader(path.open()))
    t0 = float(rows[0]["t_ms"])
    gate = PoseGate()
    rows = [r for r in rows if all(r[f"{n}_x"] != "" for n in GATE_JOINTS) and gate.accept(
        int(r["t_ms"]), {n: (float(r[f"{n}_x"]), float(r[f"{n}_y"])) for n in GATE_JOINTS}, PHONE_LONG_SIDE)]
    t = np.array([float(r["t_ms"]) for r in rows])
    xyz = np.zeros((len(rows), len(joints), 3))
    conf = np.zeros((len(rows), len(joints)))
    for i, r in enumerate(rows):
        for j, n in enumerate(joints):
            if r[f"{n}_x"] == "":
                continue
            xyz[i, j] = [float(r[f"{n}_x"]), float(r[f"{n}_y"]), float(r[f"{n}_z"]) * z_scale]
            conf[i, j] = float(r[f"{n}_c"])
    # Head and toes, in logs written since 5 Dec 2026 (aqa_log.dart); None before.
    extra = extra_conf = None
    if rows and all(r.get("head_x") not in (None, "") for r in rows):
        extra = np.array([[[float(r[f"{n}_x"]), float(r[f"{n}_y"]), float(r[f"{n}_z"]) * z_scale]
                           for n in EXTRA] for r in rows])
        extra_conf = np.array([[float(r[f"{n}_c"]) for n in EXTRA] for r in rows])
    return t, xyz, conf, t0, extra, extra_conf


def replay(path: Path, ex: str, spec: dict, predict) -> list[dict]:
    e = spec["exercises"][ex]
    t, xyz, conf, t0, extra, extra_conf = load_log(path, spec["joints"], spec["z_scale"])
    seg = RepSegmenter(e["segmenter"])
    out = []
    for i in range(len(t)):
        w = seg.update(int(t[i]), segmenter_signal(e["segmenter"]["signal"], xyz[i], conf[i], spec["conf_threshold"]))
        if w is None:
            continue
        a = max(0, int(np.searchsorted(t, w.start_ms)) - spec["pre_pad_frames"])
        b = int(np.searchsorted(t, w.end_ms, side="right"))
        jump = pose_jump(xyz[a:b], conf[a:b], spec["conf_threshold"])
        if spec.get("max_pose_jump") is not None and jump is not None and jump > spec["max_pose_jump"]:
            seg.discard_last()  # not a person (aqa_session.dart)
            continue
        if w.shallow and not shallow_is_rep(e["segmenter"], body_motion(
                xyz[a:b], conf[a:b], t[a:b], w.start_ms + seg.lead_ms, spec["conf_threshold"])):
            seg.discard_last()
            continue
        pre = preprocess_rep(xyz[a:b], spec, conf=conf[a:b], t_ms=t[a:b], start_ms=float(w.start_ms),
                             zscore=False, quality=e.get("quality"),
                             extra=None if extra is None else extra[a:b],
                             extra_conf=None if extra_conf is None else extra_conf[a:b])
        row = {"start_s": (w.start_ms - t0) / 1000, "end_s": (w.end_ms - t0) / 1000, "shallow": w.shallow,
               "rejected": pre.reject_reason is not None, "reject_reason": pre.reject_reason or ""}
        if pre.reject_reason is None:
            p = predict(pre.raw_features)
            vals = cue_values(pre.raw_features[:, 36:45], pre.raw_features[:, :36], pre.extra_features,
                              pre.extra_valid or (True, True, True))
            failed = rule_failures(vals, e.get("rules", []), shallow=w.shallow)
            row.update(p=round(p, 3), knee_min=round(vals["knee_min"], 1), rules_failed=",".join(failed),
                       incorrect=verdict(p, e, failed))
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--labels", default=str(RESULTS_DIR / "phone" / "labels.json"))
    ap.add_argument("--exercise", default="deep_squat")
    ap.add_argument("--spec", default=str(APP_ROOT / "assets" / "models" / "preprocess_spec.json"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "phone"))
    ap.add_argument("--app-root", default=str(APP_ROOT), help="folder holding assets/models/")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    e = spec["exercises"][args.exercise]
    predict = predictor(Path(args.app_root), e, args.exercise)
    labels = json.loads(Path(args.labels).read_text())
    rows, n_events, hits = [], 0, {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "missed_good": 0, "missed_bad": 0}
    extra = 0
    for stamp, events in labels.items():
        wins = replay(Path(args.logs) / f"{stamp}_{args.exercise}_signal.csv", args.exercise, spec, predict)
        used = set()
        for w in wins:
            w["session"] = stamp
            ev = [k for k, (te, _) in enumerate(events)
                  if k not in used and w["start_s"] + LEAD_MS / 1000 - 0.2 <= te <= w["end_s"]]
            if ev:
                used.add(ev[0])
                w["label"] = events[ev[0]][1]
                w["event_s"] = events[ev[0]][0]
            else:
                w["label"] = ""
                extra += 1
            rows.append(w)
            if w["label"] and not w["rejected"]:
                bad, flag = w["label"] == "bad", w["incorrect"]
                hits["tp" if bad and flag else "fn" if bad else "fp" if flag else "tn"] += 1
        for k, (te, lab) in enumerate(events):
            n_events += 1
            if k not in used:
                hits["missed_bad" if lab == "bad" else "missed_good"] += 1
                rows.append({"session": stamp, "event_s": te, "label": lab, "missed": True})
    judged = hits["tp"] + hits["tn"] + hits["fp"] + hits["fn"]
    n_bad = sum(1 for ev in labels.values() for _, lab in ev if lab == "bad")
    n_good = n_events - n_bad
    summary = {
        "events": n_events, "good": n_good, "bad": n_bad, "extra_windows": extra,
        "rejected": sum(1 for r in rows if r.get("rejected") and r.get("label")),
        **hits,
        "accuracy_judged": round((hits["tp"] + hits["tn"]) / judged, 3) if judged else None,
        # end to end: every labelled event, a missed or rejected one counts as wrong
        "accuracy_end_to_end": round((hits["tp"] + hits["tn"]) / n_events, 3),
        "sensitivity_end_to_end": round(hits["tp"] / n_bad, 3) if n_bad else None,
        "specificity_end_to_end": round(hits["tn"] / n_good, 3) if n_good else None,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with (out / f"replay_{args.exercise}.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    (out / f"replay_{args.exercise}_summary.json").write_text(json.dumps(summary, indent=1))
    for r in rows:
        print({k: r[k] for k in ("session", "start_s", "event_s", "label", "shallow", "rejected", "p", "knee_min",
                                 "rules_failed", "incorrect", "missed") if k in r})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
