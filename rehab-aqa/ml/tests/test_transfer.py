import json

import numpy as np
import pandas as pd

from rehab.transfer import agreement, modal_settings, paired_bootstrap, person_wilcoxon, split_people, unpaired_bootstrap


def _preds(p_of, n_people=6, reps=10, seeds=2, exercises=("a", "b"), seed=0):
    """Long table (exercise, person, seed, rep_id, y, p) with p = p_of(y, rng)."""
    rng = np.random.default_rng(seed)
    rows = []
    for ex in exercises:
        for q in range(n_people):
            y = np.tile([0, 1], reps // 2)
            for s in range(seeds):
                p = p_of(y, rng)
                rows += [{"exercise": ex, "person": f"p{q}", "seed": s, "rep_id": f"{ex}{q}_{i}", "y": int(t),
                          "p": float(v)} for i, (t, v) in enumerate(zip(y, p))]
    return pd.DataFrame(rows)


def test_modal_settings_majority_then_overall_tie_break(tmp_path):
    a, b, c = (json.dumps(x) for x in ({"k": 5}, {"k": 9}, {"k": 7}))
    rows = [("ex1", 0, a), ("ex1", 1, a), ("ex1", 2, b),           # ex1: a by majority
            ("ex2", 0, a), ("ex2", 1, b),                          # ex2: tie a/b -> b (more folds overall)
            ("ex3", 0, b), ("ex3", 1, b), ("ex3", 2, c)]
    pd.DataFrame(rows, columns=["exercise", "fold", "config"]).to_csv(tmp_path / "p.csv", index=False)
    s = modal_settings(tmp_path / "p.csv")
    assert s == {"ex1": {"k": 5}, "ex2": {"k": 9}, "ex3": {"k": 9}}


def test_paired_bootstrap_zero_for_identical_and_positive_for_better():
    good = _preds(lambda y, r: np.where(y == 1, 0.9, 0.1))
    noisy = _preds(lambda y, r: r.uniform(0, 1, len(y)), seed=1)
    same = paired_bootstrap(good, good, n_boot=200)
    assert same["diff"] == 0 and same["ci_lo"] == 0 and same["ci_hi"] == 0
    r = paired_bootstrap(good, noisy, n_boot=300)
    assert r["diff"] > 0.3 and r["ci_lo"] > 0
    u = unpaired_bootstrap(good, noisy, n_boot=300)
    assert abs(u["diff"] - r["diff"]) < 1e-12 and u["ci_lo"] > 0


def test_person_wilcoxon_and_agreement():
    good = _preds(lambda y, r: np.where(y == 1, 0.9, 0.1))
    flipped = good.assign(p=1 - good.p)
    w = person_wilcoxon(good, flipped)
    assert w["n"] == 12 and w["median_diff"] == 1.0 and w["p"] < 0.01
    ag = agreement(good, good)
    assert ag["same_verdict"] == 1.0 and ag["mean_abs_dp"] == 0.0
    assert agreement(good, flipped)["same_verdict"] == 0.0


def test_split_people_alternates_and_is_disjoint():
    tr, te = split_people(["c", "a", "b", "d", "a"])
    assert tr == ["a", "c"] and te == ["b", "d"] and not set(tr) & set(te)
