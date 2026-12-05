"""Per-exercise rules (spec ``exercises.<ex>.rules``); mirrored in lib/core/aqa/rules.dart.

A rule bounds one cue feature (rehab.cues): ``{"feature": "knee_min", "max": 130}``
fails when the rep's knee_min is above 130 degrees. ``{"feature": "knee_min",
"if_shallow": true}`` fails when the rep segmenter marked the rep shallow (it never
reached the bottom threshold); the feature is then only the cue ("squat deeper").
A rep is incorrect when the model
says so *or* a rule fails. Rules cover errors the training data does not label the way a
physiotherapist would: REHAB24-6's incorrect squats are deeper than its correct ones,
so a model trained on it cannot flag a too-shallow squat (phone test, 4 Dec 2026).
"""

from __future__ import annotations

import math


def rule_failures(values: dict[str, float], rules: list[dict], shallow: bool = False) -> list[str]:
    """Names of the features whose rule fails (in rule order, each once)."""
    out = []
    for r in rules:
        if r.get("if_shallow"):
            fails = shallow
        else:
            v = values.get(r["feature"])
            fails = v is not None and not math.isnan(v) and (
                ("max" in r and v > r["max"]) or ("min" in r and v < r["min"]))
        if fails and r["feature"] not in out:
            out.append(r["feature"])
    return out
