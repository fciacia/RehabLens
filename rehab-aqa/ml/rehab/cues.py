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


def hip_below_knee(positions: np.ndarray) -> float:
    """Deepest point of the hips relative to the knees: max over frames of mid-knee y
    minus mid-hip y, in torso lengths, from the normalised positions ``[T, 36]``
    (12 joints x 3, y = the standing trunk). Above 0 = the hips went below the knees,
    i.e. past parallel (UI-PRMD deep squat). Twin: preprocess.dart positionPeaks."""
    return position_features(positions)["hip_below_knee"]


def position_features(positions: np.ndarray) -> dict[str, float]:
    """UI-PRMD (Vakanski et al. 2018, Table 1) criteria from the rep's normalised
    positions ``[T, 36]`` (pelvis origin, torso = 1, x = hip line, y = standing trunk,
    z = facing). ``[T, 24]`` (2D) is read with z = 0. Twin: preprocess.dart positionPeaks.

    * hip_below_knee: max of mid-knee y - mid-hip y (> 0 = past parallel).
    * side_tilt: max sideways lean of the trunk (mid-hip -> mid-shoulder) in the
      x-y plane, degrees.
    * pelvis_tilt: max change of the hip line's elevation from the first 5 frames,
      degrees ("pelvis rises 5 deg or more").
    * hands_height: the lower wrist's height, torso lengths above the pelvis, at its
      10th percentile over the rep (not the minimum: on the phone crossed wrists dip
      for a moment; phone test 6 Dec 2026). Arms crossed: well above 0; hands in the
      lap or on the chair: about 0 or below.
    * weight_shift: max sideways offset of mid-hip from mid-ankle, torso lengths.
    * trunk_flex: max angle of the trunk from the standing trunk (+y), degrees. Unlike
      trunk_max (against the camera's vertical) it does not depend on camera tilt.
    """
    j = np.asarray(positions, dtype=np.float64).reshape(len(positions), 12, -1)
    if j.shape[2] == 2:
        j = np.concatenate([j, np.zeros_like(j[..., :1])], axis=2)
    mid = lambda a, b: (j[:, a] + j[:, b]) / 2  # noqa: E731
    hip, sh, knee, ankle = mid(6, 7), mid(0, 1), mid(8, 9), mid(10, 11)
    t = sh - hip
    d = j[:, 6] - j[:, 7]
    obl = np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))
    return {
        "hip_below_knee": float((knee[:, 1] - hip[:, 1]).max()),
        "side_tilt": float(np.abs(np.degrees(np.arctan2(t[:, 0], t[:, 1]))).max()),
        "pelvis_tilt": float(np.abs(obl - obl[:5].mean()).max()),
        "hands_height": float(np.percentile(np.minimum(j[:, 4, 1], j[:, 5, 1]), 10)),
        "weight_shift": float(np.abs(hip[:, 0] - ankle[:, 0]).max()),
        "trunk_flex": float(np.degrees(np.arccos(np.clip(
            t[:, 1] / np.maximum(np.linalg.norm(t, axis=1), 1e-12), -1, 1))).max()),
    }


def extra_point_features(positions: np.ndarray, extra: np.ndarray, valid=(True, True, True)) -> dict[str, float]:
    """UI-PRMD criteria that need the head and toes (rehab.extra_joints.EXTRA order:
    head, l_toe, r_toe), from the rep's normalised positions ``[T, 12 * d]`` and extra
    points ``[T, 3 * d]`` in the same body frame. A feature is left out when a point it
    needs is not ``valid``. Changes are measured from the mean of the first 5 frames, so
    the point used for the head (Kinect head, ML Kit nose) does not matter.
    Twin: preprocess.dart extraPointFeatures.

    * heel_lift: max rise of the ankles above the toes, torso lengths ("heels on the
      floor"; there is no heel point in UI-PRMD).
    * front_foot_sideways: max sideways (x) move of the front toe, torso lengths
      ("lateral deviation in forward step"). Front = the toe further forward (z).
    * head_side / head_fwd: max sideways / forward tilt of the head about the
      mid-shoulder, degrees ("head in neutral position").
    """
    t = len(positions)
    j = np.asarray(positions, dtype=np.float64).reshape(t, 12, -1)
    e = np.asarray(extra, dtype=np.float64).reshape(t, 3, -1)
    if j.shape[2] == 2:
        j = np.concatenate([j, np.zeros_like(j[..., :1])], axis=2)
        e = np.concatenate([e, np.zeros_like(e[..., :1])], axis=2)
    head, lt, rt = e[:, 0], e[:, 1], e[:, 2]
    out = {}
    if valid[1] and valid[2]:
        hl = ((j[:, 10, 1] - lt[:, 1]) + (j[:, 11, 1] - rt[:, 1])) / 2
        out["heel_lift"] = float((hl - hl[:5].mean()).max())
        ft = lt if lt[:, 2].mean() > rt[:, 2].mean() else rt
        out["front_foot_sideways"] = float(np.abs(ft[:, 0] - ft[:5, 0].mean()).max())
    if valid[0]:
        v = head - (j[:, 0] + j[:, 1]) / 2
        side = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
        fwd = np.degrees(np.arctan2(v[:, 2], v[:, 1]))
        out["head_side"] = float(np.abs(side - side[:5].mean()).max())
        out["head_fwd"] = float(np.abs(fwd - fwd[:5].mean()).max())
    return out


RAISED_SHOULDER_DEG = 120.0


def cue_values(angles: np.ndarray, positions: np.ndarray | None = None, extra: np.ndarray | None = None,
               extra_valid=(True, True, True)) -> dict[str, float]:
    """``angles`` [T, 9] in ANGLE_NAMES order -> cue feature values. With the rep's
    normalised ``positions`` [T, 36] also the position features (position_features);
    with the rep's extra points [T, 9] (head, toes) also extra_point_features."""
    a = {n: angles[:, i] for i, n in enumerate(ANGLE_NAMES)}
    moving = "l" if np.ptp(a["l_shoulder"]) >= np.ptp(a["r_shoulder"]) else "r"
    # Elbow while the arm is raised (shoulder >= RAISED_SHOULDER_DEG): on the phone the
    # elbow reads bent for a moment as the arm swings, though straight at the top (phone
    # test 5 Dec 2026). No raised frame: the whole rep.
    raised = a[f"{moving}_shoulder"] >= RAISED_SHOULDER_DEG
    elbow = a[f"{moving}_elbow"][raised] if raised.any() else a[f"{moving}_elbow"]
    return {
        "knee_min": float(min(a["l_knee"].min(), a["r_knee"].min())),
        "knee_max": float(min(a["l_knee"].max(), a["r_knee"].max())),
        "knee_range": float(max(np.ptp(a["l_knee"]), np.ptp(a["r_knee"]))),
        "hip_min": float(min(a["l_hip"].min(), a["r_hip"].min())),
        "trunk_max": float(a["trunk_lean"].max()),
        "shoulder_max": float(max(a["l_shoulder"].max(), a["r_shoulder"].max())),
        "elbow_min": float(elbow.min()),
        **(position_features(positions) if positions is not None else {}),
        **(extra_point_features(positions, extra, extra_valid)
           if positions is not None and extra is not None else {}),
    }
