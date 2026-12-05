"""Builds and loads ``preprocess_spec.json``, the single source of truth shared with Dart."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt_zi

from rehab.joint_maps import BLAZEPOSE_33, SHARED_JOINTS
from rehab.kinematics import ANGLE_NAMES, THREE_POINT_ANGLES

SPEC_VERSION = 1

# Segmenter settings per exercise. Squat, lunge and abduction were tuned on REHAB24-6 BlazePose
# by scripts/31_segmenter_sim.py (4 Dec 2026, F1 0.99 / 0.96 / 0.97 on the non-hold-out people);
# sit-to-stand keeps the hand-set values (not in REHAB24-6).
# signal: which angle drives the state machine; inverted: True when the angle *rises*
# during the movement; start: phase the person begins in. rest_deg: the nominal resting
# angle the thresholds were set for. The app tracks the person's own resting angle and
# lowers the thresholds by the same margins when it reads lower (rep_segmenter.dart), so
# counting survives a depth-scale error or a body that does not fully straighten.
# Rules (rehab/rules.py): bounds on cue features that make a rep incorrect whatever the
# model says. Squat: knee_min above 130 deg = too shallow (REHAB24-6 correct squats reach
# at most 106.5-120.2 deg across the cameras, non-hold-out people). A shallow rep (one
# that never reached bottom_deg) is also incorrect: no correct squat of the 195 annotated
# REHAB24-6 reps or of the phone tests was shallow (phone test 2, 4 Dec 2026).
# knee_range (max - min knee angle in the rep) below 55 deg is also too shallow: correct
# REHAB24-6 squats (app camera, non-hold-out) move >= 57.9 deg, the phone tests' too-shallow
# squats <= 49 and good ones >= 77 (phone test 4, 4 Dec 2026).
DEFAULT_RULES = {"deep_squat": [{"feature": "knee_min", "max": 130.0},
                                {"feature": "knee_range", "min": 55.0},
                                {"feature": "knee_min", "if_shallow": True}]}

DEFAULT_SEGMENTER = {
    "deep_squat": {"signal": "mean_knee", "rest_deg": 175.0, "inverted": False, "start": "up",
                   "enter_deg": 155.0, "bottom_deg": 140.0, "exit_deg": 160.0,
                   "min_rep_ms": 800, "max_rep_ms": 10000, "shallow_min_hip_drop": 0.10,
                   "shallow_max_sideways": 0.25,
                   # A dip of >= shallow_deg below the resting level that never reaches the
                   # bottom is a (too-shallow) rep, judged instead of ignored (phone test,
                   # 4 Dec 2026; rehab/segmenter.py).
                   "shallow_deg": 10.0},
    "inline_lunge": {"signal": "front_knee", "rest_deg": 175.0, "inverted": False, "start": "up",
                     "enter_deg": 145.0, "bottom_deg": 140.0, "exit_deg": 150.0,
                     "min_rep_ms": 800, "max_rep_ms": 10000},
    "sit_to_stand": {"signal": "mean_knee", "rest_deg": 90.0, "inverted": True, "start": "down",
                     "enter_deg": 110.0, "bottom_deg": 150.0, "exit_deg": 105.0,
                     "min_rep_ms": 800, "max_rep_ms": 10000},
    "shoulder_abduction": {"signal": "max_shoulder", "rest_deg": 15.0, "inverted": True, "start": "up",
                           "enter_deg": 35.0, "bottom_deg": 50.0, "exit_deg": 30.0,
                           "min_rep_ms": 800, "max_rep_ms": 12000},
}


# Quality gating per exercise: a list of groups, each a list of alternative joint sets.
# A frame counts as missing unless, for every group, all joints of at least one
# alternative have confidence >= conf_threshold. Joints outside the groups may be hidden:
# in side view BlazePose / ML Kit still estimate the far limbs, with low visibility,
# and requiring all 12 joints rejected 100% of side-view REHAB24-6 reps (EDA iv).
_LEG = {s: [f"{s}_shoulder", f"{s}_hip", f"{s}_knee", f"{s}_ankle"] for s in "lr"}
_ARM = {s: [f"{s}_shoulder", f"{s}_elbow", f"{s}_hip"] for s in "lr"}
DEFAULT_QUALITY = {
    "deep_squat": [[_LEG["l"], _LEG["r"]]],
    "sit_to_stand": [[_LEG["l"], _LEG["r"]]],
    # The lunge uses both legs (front-knee signal), plus one shoulder for the trunk.
    "inline_lunge": [[["l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle"]],
                     [["l_shoulder"], ["r_shoulder"]]],
    "shoulder_abduction": [[_ARM["l"], _ARM["r"]]],
}


def quality_indices(names_groups: list) -> list:
    """Joint names -> shared-joint indices, keeping the group/alternative nesting."""
    return [[[SHARED_JOINTS.index(n) for n in alt] for alt in group] for group in names_groups]


def butter_sos(order: int, cutoff_hz: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    return sos, sosfilt_zi(sos)


def build_spec(
    order: int = 4,
    cutoff_hz: float = 6.0,
    target_hz: float = 30.0,
    dims: int = 3,
    zscore: dict | None = None,
    exercises: dict | None = None,
) -> dict:
    sos, zi = butter_sos(order, cutoff_hz, target_hz)
    angles = [{"name": n, "a": SHARED_JOINTS[a], "b": SHARED_JOINTS[b], "c": SHARED_JOINTS[c]}
              for n, a, b, c in THREE_POINT_ANGLES]
    angles.append({"name": "trunk_lean", "type": "vertical", "from": "mid_hip", "to": "mid_shoulder"})
    assert [a["name"] for a in angles] == list(ANGLE_NAMES)
    ex = {k: {"threshold": 0.5, "cue_ref": {}, "segmenter": dict(v),
              "quality": quality_indices(DEFAULT_QUALITY[k]), "rules": list(DEFAULT_RULES.get(k, []))}
          for k, v in DEFAULT_SEGMENTER.items()}
    if exercises:
        for k, v in exercises.items():
            ex.setdefault(k, {}).update(v)
    return {
        "version": SPEC_VERSION,
        "joints": list(SHARED_JOINTS),
        "mlkit_index": list(BLAZEPOSE_33["shared"]),
        "conf_threshold": 0.5,
        # Camera sources only (BlazePose / ML Kit image landmarks): their depth is on a
        # much larger scale than x, y. 0.25 halves the angle error vs mocap on REHAB24-6
        # (scripts/24_fit_z_scale.py: 10.8 vs 22.6 deg mean). Re-check on ML Kit output.
        "z_scale": 0.25,
        "max_gap_frames": 5,
        "max_missing_frac": 0.2,
        "target_hz": target_hz,
        "pre_pad_frames": 15,
        "max_pose_jump": 0.2,
        "butter": {"order": order, "cutoff_hz": cutoff_hz, "sos": sos.tolist(), "zi": zi.tolist()},
        "rotation_ref_frames": 10,
        "out_frames": 100,
        "dims": dims,
        "channels": 12 * dims + len(ANGLE_NAMES),
        "angles": angles,
        "zscore": zscore or {"mean": None, "std": None},
        "exercises": ex,
    }


def save_spec(spec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1))


def load_spec(path: Path) -> dict:
    return json.loads(Path(path).read_text())
