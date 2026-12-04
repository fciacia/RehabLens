"""Exploration: cross-person consistent feature selection + simple classifiers.

Selection uses the outer fold's training people only. Hyperparameters here are
scored on the outer folds, so this is exploration; a chosen setting must be
re-run with nested CV before it is reported.
"""

from __future__ import annotations

import itertools

import numpy as np

from rehab.canonical import canonical_side
from rehab.config import EXERCISES
from rehab.consistent_select import select_consistent
from rehab.dataset import uiprmd_features
from rehab.evaluate import metrics
from rehab.models.adapters import _tree_model
from rehab.rep_features import rep_features


def lr_model():
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def main() -> None:
    data = {}
    for ex in EXERCISES:
        d = uiprmd_features(ex, 3)
        d.x = canonical_side(d.x, ex, 3)
        data[ex] = d
    for feat, k, model in itertools.product(("stats+delta", "delta"), (10, 30, 100, 300), ("lr", "rf", "et")):
        accs = {}
        for ex, d in data.items():
            f = rep_features(d.x, feat)
            fa = []
            for fold in d.folds:
                tr, te = fold.train_idx, fold.test_idx
                keep = select_consistent(f[tr], d.y[tr], d.subjects[tr], k)
                m = lr_model() if model == "lr" else _tree_model(model, 0)
                m.fit(f[tr][:, keep], d.y[tr])
                fa.append(metrics(d.y[te], m.predict_proba(f[te][:, keep])[:, 1], 0.5)["accuracy"])
            accs[ex] = np.mean(fa)
        print(f"{feat:11s} k={k:3d} {model:3s} " + " ".join(f"{a:.3f}" for a in accs.values())
              + f"  MEAN={np.mean(list(accs.values())):.3f}", flush=True)


if __name__ == "__main__":
    main()
