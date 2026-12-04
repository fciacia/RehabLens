"""Cross-person consistent feature selection (fold-internal, training people only).

For each feature, compute Cohen's d (incorrect vs correct) separately within each
training person. A feature is kept when its effect has the same sign for every
person; features are ranked by the smallest |d| across people (the effect that
holds even for the least typical person). With only 5-9 training people per
fold, this favours differences that should also hold for an unseen person,
instead of quirks of one or two individuals.
"""

from __future__ import annotations

import numpy as np


def per_person_d(f: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """``[n_people, n_features]`` Cohen's d within each person (NaN if a class is missing)."""
    out = []
    for s in np.unique(subjects):
        m = subjects == s
        a, b = f[m & (y == 1)], f[m & (y == 0)]
        if len(a) < 2 or len(b) < 2:
            continue
        sd = np.sqrt(0.5 * (a.var(0, ddof=1) + b.var(0, ddof=1))) + 1e-9
        out.append((a.mean(0) - b.mean(0)) / sd)
    return np.array(out)


def consistency_score(f: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Signed min-|d| across people; 0 where the sign is not shared by everyone."""
    d = per_person_d(f, y, subjects)
    same = (np.sign(d) == np.sign(d[0])).all(0)
    return np.where(same, np.abs(d).min(0), 0.0)


def select_consistent(f: np.ndarray, y: np.ndarray, subjects: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-``k`` consistent features (fewer if fewer are consistent)."""
    s = consistency_score(f, y, subjects)
    order = np.argsort(-s)
    keep = order[: k]
    return keep[s[keep] > 0] if (s[keep] > 0).any() else order[:k]
