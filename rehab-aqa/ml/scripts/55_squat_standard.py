"""Squat under UI-PRMD's standard (the one the app teaches): rules alone, or a UI-PRMD model?

One model recipe only, taken unchanged from sit-to-stand (51_sit_to_stand.py SHIP: nine angles,
camera-like copies, size-capped trees, threshold 0.5), so nothing is searched here. Scored on the
released UI-PRMD folds, clean and with simulated camera error from people not used in training,
alone and together with the form rules. With --logs, one model fitted on all UI-PRMD reps is also
replayed on the labelled phone squats (a check only: the rules were set on those recordings).
The E3 hold-out people are not used.

    python scripts/55_squat_standard.py --app <app root> --logs phone/logs --labels phone/labels.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from rehab.canonical import canonical_side
from rehab.cues import cue_values
from rehab.dataset import uiprmd_features
from rehab.evaluate import metrics
from rehab.models.adapters import SmallTreeAdapter
from rehab.rules import rule_failures

EX = "deep_squat"


def _script(name: str):
    sp = importlib.util.spec_from_file_location(name[3:], Path(__file__).with_name(name + ".py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


S, R = _script("51_sit_to_stand"), _script("45_replay_phone")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--logs", default="")
    ap.add_argument("--labels", default="")
    a = ap.parse_args()
    spec = json.loads((Path(a.app) / "assets/models/preprocess_spec.json").read_text())
    rules = spec["exercises"][EX]["rules"]
    inp, cfg = S.SHIP
    keep, ad = S.INPUTS[inp], SmallTreeAdapter()
    fs = uiprmd_features(EX, 3)
    x, y = canonical_side(fs.x, EX, 3)[..., :45], fs.y
    flag = lambda q: np.array([bool(rule_failures(cue_values(r[:, 36:45], r[:, :36]), rules)) for r in q], float)  # noqa: E731
    err, who = S.camera_errors()
    people = sorted(set(who))
    tr, te = err[np.isin(who, people[::2])], err[np.isin(who, people[1::2])]
    res: dict = {}
    for f in fs.folds:
        i, j = f.train_idx, f.test_idx
        assert not set(fs.subjects[i]) & set(fs.subjects[j])
        fits = []
        for s in range(S.SEEDS):
            xt, yt = S.train_xy(x[i], y[i], tr, True, np.random.default_rng(s))
            fits.append(ad.fit(S.masked(xt, keep), yt, cfg, s))
        rng = np.random.default_rng(100 + f.k)
        cam = np.concatenate([S.corrupt(x[j], te, rng) for _ in range(S.TEST_DRAWS)])
        for name, q, t in (("clean UI-PRMD", x[j], y[j]), ("simulated camera", cam, np.tile(y[j], S.TEST_DRAWS))):
            p, r = np.mean([ad.predict(m, S.masked(q, keep)) for m in fits], 0), flag(q)
            for who_decides, v in (("rules", r), ("model", p), ("model or rules", np.maximum(p, r))):
                res.setdefault((name, who_decides), []).append(metrics(t, v))
    for k, ms in res.items():
        print(*k, {q: round(float(np.mean([m[q] for m in ms])), 3) for q in ("accuracy", "sensitivity", "specificity")})
    if not a.logs:
        return
    xt, yt = S.train_xy(x, y, err, True, np.random.default_rng(0))
    m = ad.fit(S.masked(xt, keep), yt, cfg, 0)
    predict = lambda raw: float(ad.predict(m, S.masked(canonical_side(raw[None].astype(np.float32), EX, 3)[..., :45], keep))[0])  # noqa: E731
    labels = json.loads(Path(a.labels).read_text())
    got = []
    for stamp, events in labels.items():
        used = set()
        for w in R.replay(Path(a.logs) / f"{stamp}_{EX}_signal.csv", EX, spec, predict):
            k = [i for i, (t, _) in enumerate(events)
                 if i not in used and w["start_s"] + R.LEAD_MS / 1000 - 0.2 <= t <= w["end_s"]]
            if k:
                used.add(k[0])
                if not w["rejected"]:
                    got.append((events[k[0]][1] == "bad", w["p"] >= 0.5, bool(w["rules_failed"])))
    n, g = sum(map(len, labels.values())), np.array(got)
    for name, v in (("rules", g[:, 2]), ("model", g[:, 1]), ("model or rules", g[:, 1] | g[:, 2])):
        bad = g[:, 0]
        print("phone", name, f"incorrect caught {(v & bad).sum()}/{bad.sum()} correct passed {(~v & ~bad).sum()}/{(~bad).sum()}"
              f" end to end {(v == bad).sum() / n:.1%}")


if __name__ == "__main__":
    main()
