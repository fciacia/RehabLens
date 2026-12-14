"""Why the camera-trained squat models disagree with the app's squat standard (diagnostic only).

Replays the labelled phone squats (twin of the app, 45_replay_phone.py) with each model, with
and without the form rules, and compares knee depth in the REHAB24-6 training reps by label.
Nothing is trained, chosen or written to the app. The depth rule and the 0.6 threshold were set
on these same recordings, so the scores with rules are optimistic.

    python scripts/54_squat_phone_check.py --app <app root> --logs phone/logs --labels phone/labels.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np

from rehab.camera_select import load_camera_data
from rehab.config import E3_HOLDOUT
from rehab.kinematics import ANGLE_NAMES

EX = "deep_squat"
_sp = importlib.util.spec_from_file_location("replay_phone", Path(__file__).with_name("45_replay_phone.py"))
R = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(R)


def score(root: Path, spec: dict, labels: dict, logs: Path, **settings) -> None:
    spec = copy.deepcopy(spec)
    e = spec["exercises"][EX]
    e.update(settings)
    predict = R.predictor(root, e, EX)
    c = dict(tp=0, tn=0, fp=0, fn=0)
    for stamp, events in labels.items():
        used = set()
        for w in R.replay(logs / f"{stamp}_{EX}_signal.csv", EX, spec, predict):
            k = [i for i, (t, _) in enumerate(events)
                 if i not in used and w["start_s"] + R.LEAD_MS / 1000 - 0.2 <= t <= w["end_s"]]
            if not k:
                continue
            used.add(k[0])
            if not w["rejected"]:
                bad, flag = events[k[0]][1] == "bad", w["incorrect"]
                c["tp" if bad and flag else "fn" if bad else "fp" if flag else "tn"] += 1
    right, n = c["tp"] + c["tn"], sum(map(len, labels.values()))
    print(settings, c, f"judged {right / sum(c.values()):.1%} end to end {right / n:.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    root = Path(a.app)
    spec = json.loads((root / "assets/models/preprocess_spec.json").read_text())
    labels = json.loads(Path(a.labels).read_text())
    for deploy, model, rules, thr in (("tcn", True, False, .5), ("trees", True, False, .5), ("tcn", True, True, .5),
                                      ("trees", True, True, .5), ("trees", True, True, .6), ("trees", False, True, .5)):
        score(root, spec, labels, Path(a.logs), deploy=deploy, model_verdict=model, rules_decide=rules, threshold=thr)
    d = load_camera_data(EX, E3_HOLDOUT)
    knees = [36 + i for i, n in enumerate(ANGLE_NAMES) if "knee" in n]
    for y, name in ((0, "correct"), (1, "incorrect")):
        q = np.percentile(d.app.x[d.app.y == y][..., knees].min(axis=(1, 2)), [5, 50, 95]).round()
        print(f"REHAB24-6 development squats, {name}: smallest knee angle 5/50/95th percentile {q}")


if __name__ == "__main__":
    main()
