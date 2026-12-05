"""Check the UI-PRMD form rules (rehab.spec.DEFAULT_RULES) on the datasets.

The rules follow UI-PRMD's definition of non-optimal movement (Vakanski et al. 2018,
Table 1), with the head and toes where needed, each at the tightest round bound that every correct UI-PRMD rep passes. For
each exercise and rule this reports, on UI-PRMD (Kinect) and REHAB24-6 (BlazePose,
the app's camera), the range of the feature over correct and incorrect reps, how many
correct reps pass and how many incorrect reps fail. It also reports the E1 accuracy
(mean over folds) of the model alone and of model + rules, from the out-of-fold
predictions of --tag.

    python scripts/48_uiprmd_standard.py --tag v7_lopo

Writes results/uiprmd_standard/rules.csv and e1_with_rules.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from rehab.config import RESULTS_DIR
from rehab.cues import cue_values
from rehab.dataset import rehab24_blazepose_features, uiprmd_features
from rehab.extra_joints import uiprmd_extra
from rehab.rules import rule_failures
from rehab.spec import DEFAULT_RULES


def values(x: np.ndarray, extra: np.ndarray) -> list[dict[str, float]]:
    return [cue_values(r[:, 36:45], r[:, :36], e) for r, e in zip(x, extra)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v7_lopo")
    args = ap.parse_args()
    out = RESULTS_DIR / "uiprmd_standard"
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(RESULTS_DIR / "e1" / args.tag / "small_trees_predictions.csv")
    rows, e1 = [], []
    for ex, rules in DEFAULT_RULES.items():
        u = uiprmd_features(ex)
        sets = [("uiprmd_kinect", u, uiprmd_extra(ex))]
        try:
            r24 = rehab24_blazepose_features(ex, camera="app")
            sets.append(("rehab24_blazepose_app", r24, r24.extra))
        except Exception:  # noqa: BLE001  (REHAB24-6 has no sit-to-stand)
            pass
        for name, fs, extra in sets:
            vals = values(fs.x, extra)
            y = np.asarray(fs.y) == 1
            for r in rules:
                v = np.array([d[r["feature"]] for d in vals])
                fail = np.array([bool(rule_failures(d, [r])) for d in vals])
                rows.append({"exercise": ex, "data": name, "feature": r["feature"],
                             "bound": f"min {r['min']}" if "min" in r else f"max {r['max']}",
                             "correct_min": v[~y].min(), "correct_max": v[~y].max(),
                             "incorrect_min": v[y].min(), "incorrect_max": v[y].max(),
                             "correct_pass": int((~fail[~y]).sum()), "correct_n": int((~y).sum()),
                             "incorrect_fail": int(fail[y].sum()), "incorrect_n": int(y.sum())})
            fail_any = np.array([bool(rule_failures(d, rules)) for d in vals])
            rows.append({"exercise": ex, "data": name, "feature": "ALL", "bound": "",
                         "correct_pass": int((~fail_any[~y]).sum()), "correct_n": int((~y).sum()),
                         "incorrect_fail": int(fail_any[y].sum()), "incorrect_n": int(y.sum())})
            if name == "uiprmd_kinect":
                d = preds[preds.exercise == ex].copy()
                d["rule"] = d.rep_id.map(dict(zip(map(str, fs.rep_ids), fail_any)))
                assert d.rule.notna().all(), f"{ex}: predictions do not match the UI-PRMD reps"
                d["rule"] = d.rule.astype(bool)
                yy = d.y == 1
                for thr_name, thr in (("tuned_threshold", d.threshold), ("threshold_0.5", 0.5)):
                    model = d.p >= thr
                    both = model | d.rule

                    def acc(z: pd.Series) -> float:
                        return float(d.assign(c=(z == yy)).groupby("fold").c.mean().mean())

                    e1.append({"exercise": ex, "threshold": thr_name, "acc_model": acc(model),
                               "acc_model_rules": acc(both), "sens_model": float(model[yy].mean()),
                               "sens_model_rules": float(both[yy].mean()),
                               "spec_model": float((~model[~yy]).mean()),
                               "spec_model_rules": float((~both[~yy]).mean()),
                               "rule_only_fails": int((d.rule & ~model).sum())})
    pd.DataFrame(rows).round(3).to_csv(out / "rules.csv", index=False)
    pd.DataFrame(e1).round(4).to_csv(out / "e1_with_rules.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(pd.DataFrame(e1).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
