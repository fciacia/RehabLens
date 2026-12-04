"""Canonical working side: mirror reps so the active limb is always on the same side.

Label-free and per repetition, so the app can apply it live. Uses raw (not
z-scored) features ``[N, T, 12*d + 9]`` in the body frame.

* inline_lunge: the front leg is the one whose ankle is further forward (+z in
  the body frame); canonical = right leg in front.
* shoulder_abduction: the moving arm is the one with the larger shoulder-angle
  range; canonical = right arm.
* deep_squat, sit_to_stand: symmetric, left unchanged.

Found 2026-12-03: in UI-PRMD inline lunge, subject s01 leads with the left leg and
the other five people with the right, so a model trained on the others never sees
s01's side.
"""

from __future__ import annotations

import numpy as np

from rehab.joint_maps import MIRROR_PERM
from rehab.kinematics import ANGLE_MIRROR_PERM

# Angle channel offsets within the 9 angles.
_L_SHOULDER, _R_SHOULDER = 2, 3


def mirror(x: np.ndarray, dims: int = 3) -> np.ndarray:
    """Mirror raw features: swap L/R joints and angles, negate x."""
    n_pos = 12 * dims
    pos = x[..., :n_pos].reshape(*x.shape[:-1], 12, dims)[..., list(MIRROR_PERM), :].copy()
    pos[..., 0] *= -1.0
    ang = x[..., n_pos:][..., list(ANGLE_MIRROR_PERM)]
    return np.concatenate([pos.reshape(*x.shape[:-1], n_pos), ang], -1)


def needs_mirror(x: np.ndarray, exercise: str, dims: int = 3) -> np.ndarray:
    """Boolean ``[N]``: which reps are on the non-canonical side."""
    n = x.shape[0]
    n_pos = 12 * dims
    if exercise == "inline_lunge" and dims == 3:
        l_ank_z = x[:, :, 10 * dims + 2].mean(1)
        r_ank_z = x[:, :, 11 * dims + 2].mean(1)
        return l_ank_z > r_ank_z
    if exercise == "shoulder_abduction":
        a = x[:, :, n_pos:]
        return np.ptp(a[:, :, _L_SHOULDER], 1) > np.ptp(a[:, :, _R_SHOULDER], 1)
    return np.zeros(n, bool)


def canonical_side(x: np.ndarray, exercise: str, dims: int = 3) -> np.ndarray:
    m = needs_mirror(x, exercise, dims)
    out = np.array(x, copy=True)
    if m.any():
        out[m] = mirror(x[m], dims)
    return out
