import numpy as np

from rehab.segmenter import run

SPEC = {"signal": "mean_knee", "inverted": False, "enter_deg": 150.0, "bottom_deg": 110.0, "exit_deg": 155.0,
        "min_rep_ms": 800, "max_rep_ms": 10000}


def trace(reps, hi, lo, rep_ms=2000, rest_ms=1000):
    t, out = 0, []
    for _ in range(reps):
        for _ in range(rest_ms // 33):
            out.append((t, hi))
            t += 33
        n = rep_ms // 33
        for i in range(n + 1):
            out.append((t, hi - (hi - lo) * 0.5 * (1 - np.cos(2 * np.pi * i / (rep_ms / 33)))))
            t += 33
    for _ in range(30):
        out.append((t, hi))
        t += 33
    return np.array([a for a, _ in out]), [b for _, b in out]


def test_counts_like_the_dart_segmenter():
    assert len(run(SPEC, *trace(5, 175, 80))) == 5
    assert run(SPEC, *trace(3, 175, 130)) == []
    # compressed range: only the adaptive thresholds (rest_deg) count it
    assert run(SPEC, *trace(5, 120, 30)) == []
    assert len(run({**SPEC, "rest_deg": 175.0}, *trace(5, 120, 30))) == 5
    inv = {**SPEC, "inverted": True, "enter_deg": 40.0, "bottom_deg": 110.0, "exit_deg": 35.0, "rest_deg": 15.0}
    t, v = trace(4, -45, -170)
    assert len(run(inv, t, [-x for x in v])) == 4


def test_high_reading_before_lower_standing_level():
    # Phone test, 4 Dec 2026 (twin of the Dart test): one 174 deg reading, then standing at 156.
    spec = {**SPEC, "enter_deg": 155.0, "bottom_deg": 140.0, "exit_deg": 160.0, "rest_deg": 175.0}
    t, v = trace(5, 156, 30, rest_ms=1500)
    t = np.concatenate([[0, 33, 66], t + 100])
    assert len(run(spec, t, [174.0] * 3 + v)) == 5


def test_shallow_dips_are_reps_only_with_shallow_deg():
    spec = {**SPEC, "enter_deg": 140.0, "bottom_deg": 110.0, "exit_deg": 155.0, "rest_deg": 175.0}
    t, v = trace(4, 165, 145, rep_ms=1000, rest_ms=1500)
    assert run(spec, t, v) == []
    reps = run({**spec, "shallow_deg": 10.0}, t, v)
    assert len(reps) == 4 and all(w.shallow for w in reps)
