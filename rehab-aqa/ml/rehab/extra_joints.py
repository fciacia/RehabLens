"""Extra landmarks beyond the 12 shared joints (ablation: feet and head).

The extra joints go through the same steps as the shared ones: causal
Butterworth filter, then the body frame (origin, rotation and scale) of the
*12 shared joints*, so the main features are untouched. Output ``[100, 3 * E]``.

Correspondence with BlazePose / ML Kit (approximate for the head):

=========  ====================  ==========================
extra      UI-PRMD Kinect index  BlazePose index
=========  ====================  ==========================
head       4 (head)              0 (nose)  -- different point on the head
l_toe      17 (L toes)           31 (left foot index)
r_toe      21 (R toes)           32 (right foot index)
=========  ====================  ==========================
"""

from __future__ import annotations

import numpy as np

from rehab.config import DATA_DIR
from rehab.io_uiprmd import load_uiprmd
from rehab.joint_maps import UIPRMD_KINECT_22
from rehab.preprocess import normalise, resample_frames, sosfilt_causal, to_canonical
from rehab.spec import build_spec

EXTRA = ("head", "l_toe", "r_toe")
UIPRMD_EXTRA = {"head": 4, "l_toe": 17, "r_toe": 21}
BLAZEPOSE_EXTRA = {"head": 0, "l_toe": 31, "r_toe": 32}
EXTRA_MIRROR_PERM = (0, 2, 1)
CACHE = DATA_DIR / "cache"


def extra_features(shared: np.ndarray, extra: np.ndarray, spec: dict, n_pad: int = 0) -> np.ndarray:
    """``shared [T,12,3]`` + ``extra [T,E,3]`` (canonical frame) -> ``[100, 3E]``.

    ``n_pad`` leading frames are filter warm-up only and are dropped after filtering,
    exactly as ``preprocess_rep`` does with ``start_ms``.
    """
    j = np.concatenate([shared, extra], 1).astype(np.float64)
    n, nj, _ = j.shape
    flat = sosfilt_causal(j.reshape(n, -1), np.array(spec["butter"]["sos"]), np.array(spec["butter"]["zi"]))
    flat = flat[n_pad:]
    n = flat.shape[0]
    jn = normalise(flat.reshape(n, nj, 3), spec["rotation_ref_frames"])
    return resample_frames(jn[:, 12:].reshape(n, -1), spec["out_frames"]).astype(np.float32)


def uiprmd_extra(exercise: str) -> np.ndarray:
    """``[N, 100, 9]`` extra-joint channels for one UI-PRMD exercise (cached)."""
    path = CACHE / f"uiprmd_{exercise}_extra_v1.npy"
    if path.exists():
        return np.load(path)
    spec = build_spec(dims=3)
    ds = load_uiprmd(exercise, verify=False)
    idx = [UIPRMD_EXTRA[e] for e in EXTRA]
    out = []
    for r in ds.reps:
        shared = to_canonical(r.joints[:, list(UIPRMD_KINECT_22["shared"])], "uiprmd_kinect")
        extra = to_canonical(r.joints[:, idx], "uiprmd_kinect")
        out.append(extra_features(shared, extra, spec))
    x = np.stack(out)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x


def mirror_extra(e: np.ndarray) -> np.ndarray:
    """Mirror ``[..., 3E]`` extra channels: swap L/R toes, negate x."""
    p = e.reshape(*e.shape[:-1], len(EXTRA), 3)[..., list(EXTRA_MIRROR_PERM), :].copy()
    p[..., 0] *= -1.0
    return p.reshape(e.shape)
