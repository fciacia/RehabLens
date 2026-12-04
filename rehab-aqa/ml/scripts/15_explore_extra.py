"""Exploration: add head and toe landmarks (rehab.extra_joints) to the feature models.

Scored on the outer folds (exploration); re-run with nested CV before reporting.
"""

from __future__ import annotations

import itertools

import numpy as np

from rehab.canonical import canonical_side, needs_mirror
from rehab.config import EXERCISES
from rehab.dataset import uiprmd_features
from rehab.evaluate import metrics
from rehab.extra_joints import EXTRA, mirror_extra, uiprmd_extra
from rehab.models.adapters import _tree_model
from rehab.rep_features import rep_features


def load(ex: str, which: tuple[str, ...]):
    d = uiprmd_features(ex, 3)
    m = needs_mirror(d.x, ex, 3)
    x = canonical_side(d.x, ex, 3)
    e = uiprmd_extra(ex)
    e[m] = mirror_extra(e[m])
    cols = [3 * EXTRA.index(w) + k for w in which for k in range(3)]
    return d, np.concatenate([x, e[..., cols]], -1) if cols else x, e


def main() -> None:
    d, _, e = load("deep_squat", EXTRA)
    head_y = e[..., 1].mean()
    print(f"sanity: mean head y in body frame = {head_y:.2f} torso lengths (shoulders are at ~1.0)")
    for which, feat, model in itertools.product((("head", "l_toe", "r_toe"), ("l_toe", "r_toe"), ("head",)),
                                                ("stats", "delta"), ("rf", "et", "lgbm", "et+lgbm")):
        accs = {}
        for ex in EXERCISES:
            d, x, _ = load(ex, which)
            f = rep_features(x, feat)
            fa = []
            for fold in d.folds:
                tr, te = fold.train_idx, fold.test_idx
                m = _tree_model(model, 0).fit(f[tr], d.y[tr])
                fa.append(metrics(d.y[te], m.predict_proba(f[te])[:, 1], 0.5)["accuracy"])
            accs[ex] = np.mean(fa)
        print(f"{'+'.join(which):16s} {feat:6s} {model:8s} " + " ".join(f"{a:.3f}" for a in accs.values())
              + f"  MEAN={np.mean(list(accs.values())):.3f}", flush=True)


if __name__ == "__main__":
    main()
