"""E1, proposal V-D: one model trained on all four exercises together.

The exercise is given to the model as a one-hot input: for the TCN it is joined to
the pooled features (rehab.models.tcn, ``n_exercises``); for the trees it is appended
to the per-rep features. For each released fold of each exercise, the test people of
that fold are removed from the training data of *every* exercise, so nobody is in
both training and test. Nested CV inside each fold is the same as in E1
(rehab.nested_cv), on the pooled four-exercise training set.

Writes results/e1/<tag>/joint_<model>_predictions.csv in the E1 format; resumable
(one file per finished fold under partial/).

    python scripts/18_run_joint.py --model small_trees --tag joint
    python scripts/18_run_joint.py --model tcn --folds deep_squat:0,deep_squat:1 --tag joint
"""

from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.models.adapters import SmallTreeAdapter
from rehab.nested_cv import run_outer_fold

N_EX = len(EXERCISES)


class JointTreeAdapter(SmallTreeAdapter):
    """Size-capped trees on the per-rep features plus the exercise one-hot."""

    name = "joint_small_trees"

    def _feats(self, x, cfg) -> np.ndarray:
        x = np.asarray(x)
        return np.concatenate([super()._feats(x[..., :-N_EX], cfg), x[:, 0, -N_EX:]], 1)


def load_all():
    xs, ys, subs, ids, exs, folds = [], [], [], [], [], []
    off = 0
    for e, ex in enumerate(EXERCISES):
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, fs.dims)[..., :45]
        hot = np.zeros((len(x), x.shape[1], N_EX), np.float32)
        hot[..., e] = 1.0
        xs.append(np.concatenate([x, hot], -1))
        ys.append(fs.y)
        subs.append(fs.subjects)
        ids.append(fs.rep_ids)
        exs += [ex] * len(x)
        folds += [(ex, f.k, off + np.asarray(f.test_idx)) for f in fs.folds]
        off += len(x)
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(subs), np.concatenate(ids),
            np.array(exs), folds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small_trees", choices=["small_trees", "tcn"])
    ap.add_argument("--folds", default="", help="comma list exercise:k (default all 23)")
    ap.add_argument("--select", default="", help="inner criterion (default: accuracy for trees, auroc for tcn)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tag", default="joint")
    args = ap.parse_args()
    if args.model == "small_trees":
        adapter, select = JointTreeAdapter(), args.select or "accuracy"
    else:
        from rehab.train import TCNAdapter  # noqa: PLC0415  (imports TensorFlow)

        adapter, select = TCNAdapter(grid_name="v2", n_exercises=N_EX), args.select or "auroc"
    name = f"joint_{args.model}"
    out = RESULTS_DIR / "e1" / args.tag
    part_dir = out / "partial"
    part_dir.mkdir(parents=True, exist_ok=True)
    x, y, subjects, rep_ids, exercise, folds = load_all()
    only = {(a, int(b)) for a, b in (f.split(":") for f in args.folds.split(",") if f)}
    print(f"[{name}] x={x.shape}, {len(folds)} folds")
    t0 = time.time()
    for ex, k, test_idx in folds:
        if only and (ex, k) not in only:
            continue
        part = part_dir / f"{name}_{ex}_fold{k}.csv"
        if part.exists():
            continue
        test_people = set(subjects[test_idx])
        train_idx = np.flatnonzero(~np.isin(subjects, list(test_people)))
        fold = SimpleNamespace(k=k, train_idx=train_idx, test_idx=test_idx, test_subjects=tuple(test_people))
        print(f"{ex} fold {k}: train {len(train_idx)} reps (all exercises), test {len(test_idx)}")
        r = run_outer_fold(adapter, x, y, subjects, fold, n_seeds=args.seeds, select=select)
        pd.DataFrame([{
            "model": name, "exercise": ex, "fold": k, "rep_id": rep_ids[i], "subject": subjects[i],
            "y": int(y[i]), "p": float(p), "threshold": r.threshold, "config": json.dumps(r.config),
            "epochs": r.epochs, "inner_score": r.inner_score, "select": select,
        } for i, p in zip(r.test_idx, r.p_test)]).to_csv(part, index=False)
    parts = sorted(part_dir.glob(f"{name}_*.csv"))
    if len(parts) == len(folds):
        df = pd.concat([pd.read_csv(p) for p in parts])
        df.to_csv(out / f"{name}_predictions.csv", index=False)
        print(f"[{name}] wrote {len(df)} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
