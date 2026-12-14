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
# Rules (rehab/rules.py): bounds on cue features (rehab.cues). They make a rep incorrect
# only for RULES_DECIDE exercises; elsewhere they are logged and can supply the cue. All four exercises follow UI-PRMD's definition of
# non-optimal movement (Vakanski et al. 2018, Table 1), each criterion that the app's 12
# joints can measure, at the tightest round bound that every correct UI-PRMD rep passes
# (316 correct reps, Kinect; results/uiprmd_standard.md). Rules on trunk lean or tilt are
# no tighter than REHAB24-6's camera (BlazePose) correct reps allow (>= 91% pass), since
# a phone camera measures them less exactly than Kinect.
# * deep_squat, "unable to squat past parallel": hips below the knees
#   (hip_below_knee > 0; correct UI-PRMD 0.51-0.94). Replaces the REHAB24-6-based depth
#   rules (knee_min > 130, knee range < 55, shallow rep), which it implies.
# * inline_lunge, "unable to maintain upright trunk posture": trunk lean <= 25 deg
#   (correct <= 21.7) and sideways tilt <= 15 deg (correct <= 10.0).
# * sit_to_stand, "unable to maintain upright trunk posture" <= 40 deg (correct <= 38.9);
#   "uses arms": the lower wrist stays >= 0.15 torso lengths above the pelvis at its
#   10th percentile over the rep, not in the lap or pushing off (correct >= 1.10; phone
#   5-6 Dec 2026: arms crossed read 0.22-0.39, hands in the lap <= 0.03, so UI-PRMD's
#   1.0 failed crossed arms; the percentile ignores the moment crossed wrists dip, but
#   also misses a push-off shorter than a tenth of the rep); "shifts weight to one leg": mid-hip within 0.55 torso
#   lengths of mid-ankle sideways (correct <= 0.52; REHAB24-6 side-camera correct squats
#   and lunges <= 0.36).
# * shoulder_abduction, "less than 160 deg of abduction": >= 150 deg as the app measures
#   it (elbow-shoulder-hip; correct UI-PRMD >= 150.9, a third of them below 160); "keeping
#   the elbow straight": >= 135 deg while the arm is raised (shoulder >= 120 deg; correct
#   >= 148.7; over the whole rep the phone reads the elbow bent as the arm swings); "unable to maintain upright trunk
#   posture": trunk lean <= 20 deg and sideways tilt <= 10 deg.
# With the head and toes (extra points, rehab.cues.extra_point_features; ML Kit nose and
# foot index, UI-PRMD Kinect head and toes):
# * deep_squat, "trunk flexion greater than 30 deg": trunk <= 65 deg from the
#   standing trunk (trunk_flex). The literal 30 deg fails half of UI-PRMD's own correct
#   squats (their trunk_flex reaches 62.8), so the bound is the tightest they all pass.
# * inline_lunge, "lateral deviation in forward step": the front foot moves <= 1.15
#   torso lengths sideways (correct UI-PRMD <= 0.86; REHAB24-6 camera correct <= 1.13).
# * shoulder_abduction, "head in neutral position": head tilts <= 27 deg sideways and
#   <= 21 deg forward about the shoulders (correct <= 26.7 / 20.1).
# Heels ("heels on the floor" is in UI-PRMD's description of a correct squat, not its list
# of errors) are not checked: the rise of the ankle above the toe grows with squat depth
# (phone test 5 Dec 2026: correct deep squats 0.13-0.24, shallow 0.04-0.06), and so does
# BlazePose's heel above toe (REHAB24-6 correct squats up to 0.18, incorrect up to 0.18).
# Not measurable, or not separating correct from incorrect UI-PRMD reps: knee valgus
# (squat, sit-to-stand: a side camera cannot see the knees move inward, and even
# UI-PRMD's front-view Kinect knee/ankle width ratio does not separate); lunge rear knee
# to the floor; sit-to-stand knee valgus
# and "pelvis rises 5 deg or more" (pelvis_tilt is measurable on Kinect, correct <= 12.2,
# but from the app's side camera the hip line lies along the noisy depth axis: correct
# REHAB24-6 squats reach 17 deg at the 95th percentile, up to 22); abduction arm out of
# plane. Squat depth: a dip that never reaches the knee bottom angle counts as a
# (shallow) rep only if the hips drop >= 0.16 torso lengths (shallow_min_hip_drop; phone
# test 5 Dec 2026: real shallow squats dropped >= 0.18, turning round 0.14).
DEFAULT_RULES = {
    "deep_squat": [{"feature": "hip_below_knee", "min": 0.0}, {"feature": "trunk_flex", "max": 65.0}],
    "inline_lunge": [{"feature": "trunk_max", "max": 25.0}, {"feature": "side_tilt", "max": 15.0},
                     {"feature": "front_foot_sideways", "max": 1.15}],
    "sit_to_stand": [{"feature": "trunk_max", "max": 40.0}, {"feature": "hands_height", "min": 0.15},
                     {"feature": "weight_shift", "max": 0.55}],
    "shoulder_abduction": [{"feature": "shoulder_max", "min": 150.0}, {"feature": "elbow_min", "min": 135.0},
                           {"feature": "trunk_max", "max": 20.0}, {"feature": "side_tilt", "max": 10.0},
                           {"feature": "head_side", "max": 27.0}, {"feature": "head_fwd", "max": 21.0}],
}

DEFAULT_SEGMENTER = {
    "deep_squat": {"signal": "mean_knee", "rest_deg": 175.0, "inverted": False, "start": "up",
                   "enter_deg": 155.0, "bottom_deg": 140.0, "exit_deg": 160.0,
                   "min_rep_ms": 800, "max_rep_ms": 10000, "shallow_min_hip_drop": 0.16,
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


# Exercises judged by their rules alone (the model's P is only logged). Elsewhere the model
# alone decides and the rules can supply the cue. Squat: its camera labels contradict the
# UI-PRMD standard the app teaches (scripts/54_squat_phone_check.py, 55_squat_standard.py).
RULES_DECIDE: tuple[str, ...] = ("deep_squat",)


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
              "quality": quality_indices(DEFAULT_QUALITY[k]), "rules": list(DEFAULT_RULES.get(k, [])),
              "rules_decide": k in RULES_DECIDE, "model_verdict": k not in RULES_DECIDE}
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
