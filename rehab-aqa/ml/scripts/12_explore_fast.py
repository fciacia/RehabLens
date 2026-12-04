"""Fast exploration on the 23 released UI-PRMD folds: feature sets x classifiers.

Exploration only: hyperparameters are fixed and every variant is scored on the
outer test folds, so picking the best row here is a model-selection choice that
must be re-checked with nested CV (scripts/13_run_e1_v2.py) before it is reported.

    python scripts/12_explore_fast.py --tag explore
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.evaluate import metrics


# ---------------------------------------------------------------- features
def stats_feats(x: np.ndarray) -> np.ndarray:
    """Per-channel stats of all channels and their velocities: [N, C * 16]."""
    v = np.diff(x, axis=1)
    t = x.shape[1]
    out = []
    for a in (x, v):
        q = np.percentile(a, [10, 50, 90], axis=1)
        out += [a.min(1), a.max(1), np.ptp(a, 1), a.mean(1), a.std(1),
                a.argmax(1) / (t - 1), a.argmin(1) / (t - 1), *q]
    return np.concatenate(out, 1)


def traj_feats(x: np.ndarray, n: int = 20) -> np.ndarray:
    """Trajectory downsampled to n points per channel (segment means): [N, C * n]."""
    seg = np.array_split(np.arange(x.shape[1]), n)
    return np.concatenate([x[:, s].mean(1) for s in seg], 1)


def delta_feats(x: np.ndarray, n0: int = 5) -> np.ndarray:
    """Stats of the change from the rep's own start pose (first n0 frames)."""
    return stats_feats(x - x[:, :n0].mean(1, keepdims=True))


FEATURES = {
    "stats+delta": lambda x: np.concatenate([stats_feats(x), delta_feats(x)], 1),
    "delta": delta_feats,
    "stats": stats_feats,
    "traj": traj_feats,
    "stats+traj": lambda x: np.concatenate([stats_feats(x), traj_feats(x)], 1),
}


# ---------------------------------------------------------------- models
def make_model(name: str, seed: int):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: PLC0415
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    if name == "rf":
        return RandomForestClassifier(500, class_weight="balanced", random_state=seed, n_jobs=-1)
    if name == "et":
        return ExtraTreesClassifier(1000, class_weight="balanced", random_state=seed, n_jobs=-1,
                                    max_features="sqrt")
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))
    if name == "lgbm":
        from lightgbm import LGBMClassifier  # noqa: PLC0415

        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=5,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                              class_weight="balanced", random_state=seed, verbose=-1, n_jobs=4)
    if name == "ens":
        from sklearn.ensemble import VotingClassifier  # noqa: PLC0415

        return VotingClassifier([(m, make_model(m, seed)) for m in ("rf", "et", "lgbm")], voting="soft")
    if name == "ens_et_lgbm":
        from sklearn.ensemble import VotingClassifier  # noqa: PLC0415

        return VotingClassifier([(m, make_model(m, seed)) for m in ("et", "lgbm")], voting="soft")
    raise ValueError(name)


def subject_center(f: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Transductive: subtract each person's mean feature vector (uses unlabelled reps of that person)."""
    out = f.copy()
    for s in np.unique(subjects):
        m = subjects == s
        out[m] -= f[m].mean(0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=",".join(FEATURES))
    ap.add_argument("--models", default="rf,et,lr,lgbm")
    ap.add_argument("--modes", default="per_ex,joint", help="per_ex | joint (pooled with exercise one-hot)")
    ap.add_argument("--subject-center", default="0", help="comma list of 0/1")
    ap.add_argument("--canonical", type=int, default=0, help="1 = mirror reps to the canonical working side")
    ap.add_argument("--tag", default="explore")
    args = ap.parse_args()

    data = {ex: uiprmd_features(ex, 3) for ex in EXERCISES}
    if args.canonical:
        for ex, d in data.items():
            d.x = canonical_side(d.x, ex, 3)
    out_dir = RESULTS_DIR / "e1" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    combos = itertools.product(args.features.split(","), args.models.split(","), args.modes.split(","),
                               [int(c) for c in args.subject_center.split(",")])
    for feat, model, mode, sc in combos:
        t0 = time.time()
        f = {ex: FEATURES[feat](d.x.astype(np.float64)) for ex, d in data.items()}
        if sc:
            f = {ex: subject_center(f[ex], data[ex].subjects) for ex in EXERCISES}
        accs = {}
        for ex in EXERCISES:
            d = data[ex]
            ps, ys = [], []
            for fold in d.folds:
                test_subj = set(fold.test_subjects)
                if mode == "per_ex":
                    xtr, ytr = f[ex][fold.train_idx], d.y[fold.train_idx]
                    xte = f[ex][fold.test_idx]
                else:
                    xs, ys_ = [], []
                    for j, ex2 in enumerate(EXERCISES):
                        keep = ~np.isin(data[ex2].subjects, list(test_subj))  # pitfall 5
                        onehot = np.zeros((keep.sum(), len(EXERCISES)))
                        onehot[:, j] = 1
                        xs.append(np.concatenate([f[ex2][keep], onehot], 1))
                        ys_.append(data[ex2].y[keep])
                    xtr, ytr = np.concatenate(xs), np.concatenate(ys_)
                    oh = np.zeros((len(fold.test_idx), len(EXERCISES)))
                    oh[:, EXERCISES.index(ex)] = 1
                    xte = np.concatenate([f[ex][fold.test_idx], oh], 1)
                m = make_model(model, 0).fit(xtr, ytr)
                p = m.predict_proba(xte)[:, 1]
                yt = d.y[fold.test_idx]
                fm = metrics(yt, p, 0.5)
                rows.append(dict(features=feat, model=model, mode=mode, subject_center=sc, exercise=ex,
                                 fold=fold.k, **{k: fm[k] for k in ("accuracy", "sensitivity", "specificity", "auroc")}))
                for i, pi in zip(fold.test_idx, p):
                    preds.append(dict(features=feat, model=model, mode=mode, subject_center=sc, exercise=ex,
                                      fold=fold.k, rep_id=d.rep_ids[i], y=int(d.y[i]), p=float(pi)))
                ps.append(p)
                ys.append(yt)
            accs[ex] = np.mean([r["accuracy"] for r in rows[-len(d.folds):]])
        mean = np.mean(list(accs.values()))
        print(f"{feat:11s} {model:5s} {mode:6s} sc={sc}  " + "  ".join(f"{e[:5]}={a:.3f}" for e, a in accs.items())
              + f"  MEAN={mean:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(out_dir / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
