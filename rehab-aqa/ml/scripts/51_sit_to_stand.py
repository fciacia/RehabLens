"""Phase 4: can a sit-to-stand model trained on Kinect data work on a phone camera?

REHAB24-6 has no sit-to-stand, so there are no labelled camera reps. The camera's error is
borrowed instead: for each REHAB24-6 squat (same side view, same joints) the difference
BlazePose - motion capture over the 100 frames is a real camera error curve. Adding such a
curve to a UI-PRMD rep gives a camera-like rep with a known label.

Candidates (size-capped trees; all run in the app unchanged, since an unused channel is
simply never split on):
  inputs   all 45 channels | no depth (z positions dropped) | angles only
  training clean | clean + camera-like copies
Scored on the released UI-PRMD folds, on clean test reps and on camera-like test reps whose
error curves come from REHAB24-6 people not used for the training curves.

Choice rule, fixed before the run: best camera-like balanced accuracy among candidates whose
clean accuracy is at least 88.7% (2 points under the 90.7% of results/e1/v7_lopo).
The E3 hold-out people are not used.

Outcome (14 Dec 2026): the rule picked an unaugmented model that calls every camera-like
correct rep wrong, because the only candidates that survive the camera error (angles only,
camera-like training) reach at most 88.1% clean, 0.6 points under the limit. The limit was
relaxed *after* seeing this, by the author's decision, to ship SHIP below. Report it so.
The camera-like scores are simulated; only a phone test can confirm them.

    python scripts/51_sit_to_stand.py                       # the comparison
    python scripts/51_sit_to_stand.py --export <app root>   # fit SHIP on everyone, write it to the app
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import E3_HOLDOUT, RESULTS_DIR
from rehab.dataset import rehab24_blazepose_features, rehab24_mocap_features, uiprmd_features
from rehab.evaluate import metrics
from rehab.models.adapters import SmallTreeAdapter

EX = "sit_to_stand"
MIN_CLEAN_ACC = 0.887
COPIES, SEEDS, TEST_DRAWS = 4, 3, 5
CFGS = [{"features": f, "model": m, "extra": "none"} for f in ("stats", "delta", "stats+delta")
        for m in ("et_s", "rf_s")]
INPUTS = {
    "all": np.ones(45, bool),
    "no_depth": np.array([not (c < 36 and c % 3 == 2) for c in range(45)]),
    "angles": np.arange(45) >= 36,
}

# Best camera-like balanced accuracy (and best clean accuracy) of the augmented angle models.
SHIP = ("angles", {"features": "stats+delta", "model": "rf_s", "extra": "none"})


def camera_errors():
    """Error curves ``[N, 100, 45]`` (BlazePose - mocap) of REHAB24-6 squats, and their people."""
    b, m = rehab24_blazepose_features("deep_squat"), rehab24_mocap_features("deep_squat")
    at = {r: i for i, r in enumerate(m.rep_ids)}
    pairs = [(i, at[r]) for i, r in enumerate(b.rep_ids) if r in at and b.subjects[i] not in E3_HOLDOUT]
    i, j = map(list, zip(*pairs))
    return b.x[i][..., :45] - m.x[j][..., :45], b.subjects[i]


def corrupt(x, err, rng):
    return x + err[rng.integers(0, len(err), len(x))]


def masked(x, keep):
    return np.where(keep, x, 0.0).astype(np.float32)


def train_xy(x, y, err, augment, rng):
    if not augment:
        return x, y
    return np.concatenate([x] + [corrupt(x, err, rng) for _ in range(COPIES)]), np.tile(y, COPIES + 1)


def export(root: Path) -> None:
    path = Path(__file__).with_name("52_export_camera.py")
    sp = importlib.util.spec_from_file_location("export_camera", path)
    ex52 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(ex52)
    inp, cfg = SHIP
    fs = uiprmd_features(EX, 3)
    x, y = canonical_side(fs.x, EX, 3)[..., :45], fs.y
    err, _ = camera_errors()
    xt, yt = train_xy(x, y, err, True, np.random.default_rng(0))
    m = SmallTreeAdapter().fit(masked(xt, INPUTS[inp]), yt, cfg, 0).model
    doc = ex52.tree_json(m, f"angles_camera_aug_{cfg['model']}_{cfg['features']}", cfg["features"])
    used = {f % 45 for t in doc["trees"] for f in t["feature"] if f >= 0}
    assert used <= set(np.flatnonzero(INPUTS[inp]).tolist()), used  # so the app can pass all 45 channels
    assert doc["nodes"] <= 80_000
    rel = f"assets/models/trees_{EX}.json"
    (root / rel).write_text(json.dumps(doc, separators=(",", ":")))
    spec_path = root / "assets/models/preprocess_spec.json"
    spec = json.loads(spec_path.read_text())
    e = spec["exercises"][EX]
    e["trees"] = {"variant": doc["variant"], "file": rel, "canonical_side": True, "nodes": doc["nodes"],
                  "config": cfg, "training": "UI-PRMD + camera-like copies (REHAB24-6 squat error curves), 9 angles only"}
    e.update(deploy="trees", threshold=0.5, model_verdict=True, rules_decide=False)
    e["model_verdict_note"] = (
        "The model decides (14 Dec 2026). Trained on UI-PRMD with camera-like error added, on the 9 angles only: "
        "88.1% on clean UI-PRMD folds, 83.2% on simulated camera reps (scripts/51_sit_to_stand.py). The earlier "
        "model (90.7% clean) called every simulated and every phone rep incorrect. No labelled camera reps exist, "
        "so this is confirmed only by a phone test.")
    e["threshold_note"] = "0.5, the default."
    spec_path.write_text(json.dumps(spec, indent=1))
    print(doc["variant"], "nodes", doc["nodes"], "channels used", sorted(used))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="", help="app root: fit SHIP on all people and write it there")
    args = ap.parse_args()
    if args.export:
        export(Path(args.export))
        return
    out = RESULTS_DIR / "sit_to_stand"
    out.mkdir(parents=True, exist_ok=True)
    fs = uiprmd_features(EX, 3)
    x, y = canonical_side(fs.x, EX, 3)[..., :45], fs.y
    err, who = camera_errors()
    people = sorted(set(who))
    tr_err, te_err = err[np.isin(who, people[::2])], err[np.isin(who, people[1::2])]
    print(f"{len(err)} error curves; median |angle error| per angle:",
          np.round(np.median(np.abs(err[..., 36:]), axis=(0, 1)), 1))
    ad = SmallTreeAdapter()
    rows = []
    for (inp, keep), aug, cfg in itertools.product(INPUTS.items(), (False, True), CFGS):
        clean, cam = [], []
        for f in fs.folds:
            a, b = f.train_idx, f.test_idx
            assert not set(fs.subjects[a]) & set(fs.subjects[b])
            fits = []
            for s in range(SEEDS):
                xt, yt = train_xy(x[a], y[a], tr_err, aug, np.random.default_rng(s))
                fits.append(ad.fit(masked(xt, keep), yt, cfg, s))
            pred = lambda q: np.mean([ad.predict(m, masked(q, keep)) for m in fits], 0)  # noqa: B023, E731
            clean.append(metrics(y[b], pred(x[b])))
            rng = np.random.default_rng(100 + f.k)
            pc = np.concatenate([pred(corrupt(x[b], te_err, rng)) for _ in range(TEST_DRAWS)])
            cam.append(metrics(np.tile(y[b], TEST_DRAWS), pc))
        mean = lambda ms, k: float(np.mean([m[k] for m in ms]))  # noqa: E731
        rows.append({"inputs": inp, "camera_aug": aug, "features": cfg["features"], "model": cfg["model"],
                     "clean_acc": mean(clean, "accuracy"), "camera_acc": mean(cam, "accuracy"),
                     "camera_bal": mean(cam, "balanced_accuracy"), "camera_sens": mean(cam, "sensitivity"),
                     "camera_spec": mean(cam, "specificity"), "camera_auroc": mean(cam, "auroc")})
    t = pd.DataFrame(rows).sort_values(["camera_bal", "camera_auroc"], ascending=False)
    t.round(4).to_csv(out / "candidates.csv", index=False)
    print(t.round(3).to_string(index=False))
    ok = t[t.clean_acc >= MIN_CLEAN_ACC]
    if ok.empty:
        print("no candidate keeps the clean accuracy")
        return
    b = ok.iloc[0]
    choice = {"inputs": b.inputs, "camera_aug": bool(b.camera_aug),
              "config": {"features": b.features, "model": b.model, "extra": "none"},
              "clean_acc": round(b.clean_acc, 4), "camera_like_acc": round(b.camera_acc, 4),
              "camera_like_bal": round(b.camera_bal, 4)}
    (out / "choice.json").write_text(json.dumps(choice, indent=1))
    print("choice", choice)


if __name__ == "__main__":
    main()
