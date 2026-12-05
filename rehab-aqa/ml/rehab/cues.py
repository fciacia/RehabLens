"""Cue features (M5, item 3.4); mirrored in lib/core/aqa/cue_engine.dart.

Each cue feature is one number per repetition, taken from the rep's peak angles
(min / max of each angle channel over the 100 preprocessed frames). The spec's
``cue_ref`` holds its mean and SD over *correct* reps; the app cues the feature that
is furthest outside that range.
"""

from __future__ import annotations

import numpy as np

from rehab.kinematics import ANGLE_NAMES

CUE_FEATURES = {
    "deep_squat": ("knee_min", "hip_min", "trunk_max"),
    "inline_lunge": ("knee_min", "trunk_max"),
    "sit_to_stand": ("knee_max", "trunk_max"),
    "shoulder_abduction": ("shoulder_max", "elbow_min", "trunk_max"),
}


def cue_values(angles: np.ndarray) -> dict[str, float]:
    """``angles`` [T, 9] in ANGLE_NAMES order -> cue feature values."""
    a = {n: angles[:, i] for i, n in enumerate(ANGLE_NAMES)}
    moving = "l" if np.ptp(a["l_shoulder"]) >= np.ptp(a["r_shoulder"]) else "r"
    return {
        "knee_min": float(min(a["l_knee"].min(), a["r_knee"].min())),
        "knee_max": float(min(a["l_knee"].max(), a["r_knee"].max())),
        "knee_range": float(max(np.ptp(a["l_knee"]), np.ptp(a["r_knee"]))),
        "hip_min": float(min(a["l_hip"].min(), a["r_hip"].min())),
        "trunk_max": float(a["trunk_lean"].max()),
        "shoulder_max": float(max(a["l_shoulder"].max(), a["r_shoulder"].max())),
        "elbow_min": float(a[f"{moving}_elbow"].min()),
    }
