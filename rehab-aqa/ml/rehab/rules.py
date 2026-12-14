"""Per-exercise rules (spec ``exercises.<ex>.rules``); mirrored in lib/core/aqa/rules.dart.

A rule bounds one cue feature (rehab.cues): ``{"feature": "knee_min", "max": 130}``
fails when the rep's knee_min is above 130 degrees. ``{"feature": "knee_min",
"if_shallow": true}`` fails when the rep segmenter marked the rep shallow (it never
reached the bottom threshold); the feature is then only the cue ("squat deeper").
Where the
spec's ``rules_decide`` is true (the default), a rep is incorrect when the model says so
*or* a rule fails; where it is false the model alone decides (proposal V-F) and a failed
rule can only supply the cue: use :func:`verdict`. Rules cover errors the training data does not label the way a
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


def verdict(p: float, ex_spec: dict, failed: list[str]) -> bool:
    """Is the rep incorrect? ``ex_spec`` is the spec's exercise block. Twin:
    AqaVerdict.incorrect (aqa_classifier.dart)."""
    by_model = ex_spec.get("model_verdict", True) and p >= ex_spec["threshold"]
    return bool(by_model or (ex_spec.get("rules_decide", True) and failed))
