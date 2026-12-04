"""Per-repetition feature vectors from raw features ``[N, T, C]`` (all 45 channels).

Found on the released UI-PRMD folds (2026-12-03, scripts/12_explore_fast.py):
summary statistics over *all* channels and their velocities beat the 9-angle
summary of :mod:`rehab.baselines.summary`, and statistics of the change from the
rep's own start pose ("delta") transfer better across people for inline lunge.
Every feature uses one repetition only, so the app can compute it live.
"""

from __future__ import annotations

import numpy as np


def stats_feats(x: np.ndarray) -> np.ndarray:
    """Per-channel stats of the signal and its velocity: ``[N, C * 2 * 10]``."""
    x = np.asarray(x, np.float64)
    v = np.diff(x, axis=1)
    t = x.shape[1]
    out = []
    for a in (x, v):
        q = np.percentile(a, [10, 50, 90], axis=1)
        out += [a.min(1), a.max(1), np.ptp(a, 1), a.mean(1), a.std(1),
                a.argmax(1) / (t - 1), a.argmin(1) / (t - 1), *q]
    return np.concatenate(out, 1)


def delta_feats(x: np.ndarray, n0: int = 5) -> np.ndarray:
    """Stats of the change from the rep's own start pose (mean of the first ``n0`` frames)."""
    x = np.asarray(x, np.float64)
    return stats_feats(x - x[:, :n0].mean(1, keepdims=True))


def traj_feats(x: np.ndarray, n: int = 20) -> np.ndarray:
    """Trajectory downsampled to ``n`` segment means per channel: ``[N, C * n]``."""
    x = np.asarray(x, np.float64)
    seg = np.array_split(np.arange(x.shape[1]), n)
    return np.concatenate([x[:, s].mean(1) for s in seg], 1)


FEATURE_SETS = {
    "stats": stats_feats,
    "delta": delta_feats,
    "stats+delta": lambda x: np.concatenate([stats_feats(x), delta_feats(x)], 1),
    "traj": traj_feats,
    "stats+traj": lambda x: np.concatenate([stats_feats(x), traj_feats(x)], 1),
}


def rep_features(x: np.ndarray, name: str) -> np.ndarray:
    return FEATURE_SETS[name](x)
