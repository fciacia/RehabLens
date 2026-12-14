from rehab.rules import rule_failures, verdict


def test_rule_failures():
    rules = [{"feature": "knee_min", "max": 130.0}, {"feature": "trunk_max", "max": 60.0}]
    assert rule_failures({"knee_min": 140.0, "trunk_max": 30.0}, rules) == ["knee_min"]
    assert rule_failures({"knee_min": 95.0, "trunk_max": 70.0}, rules) == ["trunk_max"]
    assert rule_failures({"knee_min": float("nan")}, rules) == []
    assert rule_failures({"knee_min": 10.0}, [{"feature": "knee_min", "min": 20.0}]) == ["knee_min"]


def test_shallow_rule():
    rules = [{"feature": "knee_min", "max": 130.0}, {"feature": "knee_min", "if_shallow": True}]
    assert rule_failures({"knee_min": 125.0}, rules) == []
    assert rule_failures({"knee_min": 125.0}, rules, shallow=True) == ["knee_min"]
    assert rule_failures({"knee_min": 140.0}, rules, shallow=True) == ["knee_min"]


def test_past_parallel_rule():
    import numpy as np

    from rehab.cues import cue_values, hip_below_knee

    def rep(depth):  # normalised positions: hips at y = 0, knees drop from -1 to -1 + depth at the bottom
        j = np.zeros((100, 12, 3))
        j[:, 8:10, 1] = -1 + (depth + 1) * np.sin(np.linspace(0, np.pi, 100))[:, None]
        return j.reshape(100, 36)

    assert abs(hip_below_knee(rep(0.2)) - 0.2) < 1e-3 and hip_below_knee(rep(-0.4)) < 0
    rules = [{"feature": "hip_below_knee", "min": 0.0}]
    angles = np.full((100, 9), 90.0)
    assert rule_failures(cue_values(angles, rep(-0.4)), rules) == ["hip_below_knee"]
    assert rule_failures(cue_values(angles, rep(0.2)), rules) == []


def _synthetic_rep():
    """Same rep as test/core/aqa/cue_engine_test.dart _syntheticRep: standing still, then
    at frame 50 the trunk leans sideways, the left hip rises, a hand drops and the feet
    move sideways under the hips."""
    import numpy as np

    j = np.zeros((100, 12, 3))
    j[:, 0] = (0.2, 1, 0); j[:, 1] = (-0.2, 1, 0)        # shoulders
    j[:, 4] = (0.2, 1.1, 0.2); j[:, 5] = (-0.2, 1.1, 0.2)  # wrists crossed on the chest
    j[:, 6] = (0.1, 0, 0); j[:, 7] = (-0.1, 0, 0)        # hips
    j[:, 8] = (0.1, -1, 0); j[:, 9] = (-0.1, -1, 0)      # knees
    j[:, 10] = (0.1, -2, 0); j[:, 11] = (-0.1, -2, 0)    # ankles
    j[50, 0:2, 0] += 0.1
    j[50, 6, 1] += 0.02
    j[50, 4, 1] = 0.3
    j[50, 10:12, 0] -= 0.3
    return j.reshape(100, 36)


def _synthetic_extra():
    """Head and toes for _synthetic_rep (twin: cue_engine_test.dart _syntheticExtra): at
    frame 50 the head moves sideways and forward, the toes drop (heels rise) and the
    right (front) toe moves sideways."""
    import numpy as np

    e = np.zeros((100, 3, 3))
    e[:, 0] = (0, 1.4, 0)
    e[:, 1] = (0.1, -2.05, 0.2); e[:, 2] = (-0.1, -2.05, 0.2)
    e[50, 0] += (0.2, 0, 0.1)
    e[50, 1:3, 1] = -2.15
    e[50, 2, 0] += 0.4
    return e.reshape(100, 9)


def test_extra_point_features_match_their_definitions():
    import math

    from rehab.cues import extra_point_features

    f = extra_point_features(_synthetic_rep(), _synthetic_extra())
    assert abs(f["head_side"] - math.degrees(math.atan2(0.1, 0.4))) < 1e-6
    assert abs(f["head_fwd"] - math.degrees(math.atan2(0.1, 0.4))) < 1e-6
    assert abs(f["heel_lift"] - 0.1) < 1e-9
    assert abs(f["front_foot_sideways"] - 0.4) < 1e-9
    g = extra_point_features(_synthetic_rep(), _synthetic_extra(), (False, True, True))
    assert "head_side" not in g and "heel_lift" in g


def test_position_features_match_their_definitions():
    import math

    from rehab.cues import position_features

    f = position_features(_synthetic_rep())
    assert abs(f["side_tilt"] - math.degrees(math.atan2(0.1, 0.99))) < 1e-6
    assert abs(f["pelvis_tilt"] - math.degrees(math.atan2(0.02, 0.2))) < 1e-6
    assert abs(f["hands_height"] - 1.1) < 1e-9  # 10th percentile: the one-frame dip to 0.3 is ignored
    assert abs(f["weight_shift"] - 0.3) < 1e-9
    assert abs(f["hip_below_knee"] - -1.0) < 1e-9
    assert abs(f["trunk_flex"] - math.degrees(math.atan2(0.1, 0.99))) < 1e-6


def test_every_rule_names_a_cue_feature():
    import json
    from pathlib import Path

    import numpy as np

    from rehab.cues import cue_values
    from rehab.spec import DEFAULT_RULES

    import pytest

    names = set(cue_values(np.full((100, 9), 90.0), _synthetic_rep(), _synthetic_extra()))
    path = Path(__file__).parents[2] / "assets/models/preprocess_spec.json"
    app = json.loads(path.read_text()) if path.exists() else None
    for ex, rules in DEFAULT_RULES.items():
        assert {r["feature"] for r in rules} <= names, ex
        if app is not None:
            assert rules == app["exercises"][ex]["rules"], ex
    if app is None:
        pytest.skip("app spec not next to ml/ (rules checked against cue features only)")


def test_extra_points_go_through_the_same_body_frame():
    """preprocess_rep(extra=) gives the extra points in the rep's body frame, does not
    change the model input, and marks a mostly hidden point not valid."""
    import numpy as np

    from rehab.preprocess import preprocess_rep
    from rehab.spec import build_spec

    spec = build_spec(dims=3)
    t = np.arange(60)
    j = np.zeros((60, 12, 3))
    j[:, [0, 1, 6, 7, 8, 9, 10, 11], 0] = [0.2, -0.2, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
    j[:, [0, 1], 1] = 1.0
    j[:, [8, 9], 1] = -1.0 + 0.3 * np.sin(t / 10)[:, None]
    j[:, [10, 11], 1] = -2.0
    j[:, [2, 3], 1] = 0.5; j[:, [4, 5], 1] = 0.0
    e = np.zeros((60, 3, 3)); e[:, 0, 1] = 1.4; e[:, 1:, 1] = -2.05
    conf = np.ones((60, 3)); conf[:40, 2] = 0.0
    a = preprocess_rep(j, spec, zscore=False)
    b = preprocess_rep(j, spec, zscore=False, extra=e, extra_conf=conf)
    assert np.allclose(a.raw_features, b.raw_features)
    assert b.extra_features.shape == (100, 9)
    assert abs(b.extra_features[0, 1] - 1.4) < 1e-6        # head 1.4 torso lengths above the pelvis
    assert b.extra_valid == (True, True, False)


def test_rules_decide_only_where_the_spec_says_so():
    ex = {"threshold": 0.5}
    assert verdict(0.2, ex, ["knee_min"])  # default: a failed rule decides
    assert not verdict(0.2, {**ex, "rules_decide": False}, ["knee_min"])
    assert verdict(0.7, {**ex, "rules_decide": False}, [])
    assert not verdict(0.9, {**ex, "model_verdict": False}, [])  # rules alone
