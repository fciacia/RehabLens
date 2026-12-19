"""Shared pieces of the final E2 (objective 2): from sensor skeletons to BlazePose landmarks.

Used by ``scripts/60_e2_transfer.py`` (real camera landmarks, REHAB24-6) and
``scripts/61_e2_simulated.py`` (real camera error added to UI-PRMD, all four exercises).

Notation used in condition names and in the report:
  K = UI-PRMD Kinect skeletons (depth sensor), S = REHAB24-6 motion capture (lab 3D sensor),
  C = REHAB24-6 BlazePose landmarks from the app's camera view (normal video),
  "A>B" = trained on A, tested on B, "+ft" = after fine-tuning on the training people's camera data.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rehab.config import E3_HOLDOUT, RESULTS_DIR
from rehab.evaluate import metrics
from rehab.stats import holm, paired_wilcoxon

E1_TCN_PREDICTIONS = RESULTS_DIR / "e1" / "v8_lopo_all" / "tcn_predictions.csv"
E1_TREE_PREDICTIONS = RESULTS_DIR / "e1" / "v7_lopo" / "small_trees_predictions.csv"
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auroc")


# ----------------------------------------------------------------------------- settings


def modal_settings(path) -> dict[str, dict]:
    """Per exercise, the setting E1's nested CV chose in most outer folds (UI-PRMD only, so no
    REHAB24-6 person influences it). Ties go to the setting chosen most often over all 23 folds,
    then to the first in sorted order."""
    d = pd.read_csv(path).groupby(["exercise", "fold"]).config.first().reset_index()
    overall = Counter(d.config)
    out = {}
    for ex, g in d.groupby("exercise"):
        c = Counter(g.config)
        out[str(ex)] = json.loads(max(sorted(c), key=lambda k: (c[k], overall[k])))
    return out


# ----------------------------------------------------------------------------- data


@dataclass
class Paired:
    """REHAB24-6 reps present in motion capture *and* in BlazePose (3D and 2D), same order.

    Every condition of E2 is scored on these reps, so differences between conditions come from
    the input and the training, never from a different set of reps or labels."""

    exercise: str
    mocap: np.ndarray      # [N, 100, 45]
    camera: np.ndarray     # [N, 100, 45] BlazePose, app camera view, z scaled as in the app
    camera2d: np.ndarray   # [N, 100, 33] BlazePose x, y only
    y: np.ndarray          # [N] 1 = incorrect
    subjects: np.ndarray   # [N]
    rep_ids: np.ndarray    # [N]
    counts: dict           # reps per source before pairing, and how many were left out


def paired_rehab(ex: str, holdout=E3_HOLDOUT, canonical: str = "each") -> Paired:
    """``canonical``: "each" = every source picks its own canonical side from its own input, as
    the app does from the camera; "mocap" = all sources mirrored by the motion-capture decision
    (used for error curves, so the error is measured on the same limb); "none" = raw."""
    from rehab.canonical import canonical_side, mirror, needs_mirror  # noqa: PLC0415
    from rehab.dataset import rehab24_blazepose_features, rehab24_mocap_features  # noqa: PLC0415

    mo, b3, b2 = rehab24_mocap_features(ex), rehab24_blazepose_features(ex), rehab24_blazepose_features(ex, dims=2)
    srcs = (mo, b3, b2)
    keep = [set(s.rep_ids[~np.isin(s.subjects, list(holdout))].tolist()) for s in srcs]
    common = sorted(set.intersection(*keep))
    take = []
    for s in srcs:
        at = {r: i for i, r in enumerate(s.rep_ids.tolist())}
        take.append(np.array([at[r] for r in common], int))
    y, subj = mo.y[take[0]].astype(int), mo.subjects[take[0]]
    for s, t in zip(srcs[1:], take[1:]):
        assert (s.y[t].astype(int) == y).all(), "labels differ between sources"
        assert (s.subjects[t] == subj).all(), "people differ between sources"
    assert not set(subj.tolist()) & set(holdout), "a hold-out person got in"
    m, c, c2 = mo.x[take[0]][..., :45], b3.x[take[1]][..., :45], b2.x[take[2]][..., :33]
    if canonical == "each":
        m, c, c2 = canonical_side(m, ex, 3), canonical_side(c, ex, 3), canonical_side(c2, ex, 2)
    elif canonical == "mocap":
        f = needs_mirror(m, ex, 3)
        m, c, c2 = (np.where(f[:, None, None], mirror(a, d), a) for a, d in ((m, 3), (c, 3), (c2, 2)))
    elif canonical != "none":
        raise ValueError(canonical)
    counts = {"mocap": len(keep[0]), "blazepose_3d": len(keep[1]), "blazepose_2d": len(keep[2]),
              "paired": len(common)}
    return Paired(ex, m.astype(np.float32), c.astype(np.float32), c2.astype(np.float32), y, subj,
                  np.array(common), counts)


def camera_error_curves(source_ex: str, holdout=E3_HOLDOUT) -> tuple[np.ndarray, np.ndarray]:
    """Real camera error curves ``[N, 100, 45]``: BlazePose minus motion capture of the same
    REHAB24-6 rep, both on the motion capture's canonical side; and the person of each curve."""
    p = paired_rehab(source_ex, holdout, canonical="mocap")
    return (p.camera - p.mocap).astype(np.float32), p.subjects


def split_people(people) -> tuple[list[str], list[str]]:
    """Alternate people in sorted order: (curves for training, curves for testing)."""
    s = sorted(set(people))
    return s[::2], s[1::2]


# ----------------------------------------------------------------------------- scores


def mean_over_seeds(g: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Metrics of each seed's single model, averaged (the app runs one model, not an ensemble)."""
    ms = [metrics(h.y.values, h.p.values, threshold) for _, h in g.groupby("seed")]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in METRICS} | {"n": int(len(g) / g.seed.nunique())}


def person_accuracy(g: pd.DataFrame, threshold: float = 0.5) -> pd.Series:
    """Accuracy of each person's reps, mean over seeds. Index: (exercise, person)."""
    ok = ((g.p >= threshold).astype(int) == g.y).astype(float)
    return g.assign(ok=ok).groupby(["exercise", "person", "seed"]).ok.mean().groupby(["exercise", "person"]).mean()


def _counts(g: pd.DataFrame, threshold: float) -> dict:
    """{exercise: {person: (correct per seed [S], n)}}."""
    ok = ((g.p >= threshold).astype(int) == g.y).astype(int)
    g = g.assign(ok=ok)
    out: dict = {}
    for (ex, person), h in g.groupby(["exercise", "person"]):
        per_seed = h.groupby("seed").ok.sum().sort_index().to_numpy(float)
        out.setdefault(ex, {})[person] = (per_seed, len(h) / h.seed.nunique())
    return out


def _mean_acc(counts: dict, sample: dict) -> float:
    accs = []
    for ex, people in sample.items():
        c = np.sum([counts[ex][q][0] for q in people], 0)
        n = np.sum([counts[ex][q][1] for q in people])
        accs.append(float(np.mean(c / n)))
    return float(np.mean(accs))


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, threshold: float = 0.5, n_boot: int = 4000,
                     seed: int = 0) -> dict:
    """Difference A - B of accuracy (pooled reps per exercise, mean over seeds, then mean over
    exercises), with a 95% CI from resampling people within each exercise; the same resample is
    used for A and B, because both are scored on the same people's reps."""
    ca, cb = _counts(a, threshold), _counts(b, threshold)
    assert {e: set(v) for e, v in ca.items()} == {e: set(v) for e, v in cb.items()}, "not the same people"
    full = {ex: sorted(v) for ex, v in ca.items()}
    point = _mean_acc(ca, full) - _mean_acc(cb, full)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        smp = {ex: list(rng.choice(ps, len(ps), replace=True)) for ex, ps in full.items()}
        diffs.append(_mean_acc(ca, smp) - _mean_acc(cb, smp))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def unpaired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, threshold: float = 0.5, n_boot: int = 4000,
                       seed: int = 0) -> dict:
    """As :func:`paired_bootstrap` for conditions scored on different people (UI-PRMD vs REHAB24-6):
    people are resampled independently in A and in B."""
    ca, cb = _counts(a, threshold), _counts(b, threshold)
    fa, fb = {ex: sorted(v) for ex, v in ca.items()}, {ex: sorted(v) for ex, v in cb.items()}
    point = _mean_acc(ca, fa) - _mean_acc(cb, fb)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sa = {ex: list(rng.choice(ps, len(ps), replace=True)) for ex, ps in fa.items()}
        sb = {ex: list(rng.choice(ps, len(ps), replace=True)) for ex, ps in fb.items()}
        diffs.append(_mean_acc(ca, sa) - _mean_acc(cb, sb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def person_wilcoxon(a: pd.DataFrame, b: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Wilcoxon signed-rank over all (exercise, person) test folds together, on per-person
    accuracy (mean over seeds), as E1 tests over its 23 folds."""
    pa, pb = person_accuracy(a, threshold), person_accuracy(b, threshold)
    pa, pb = pa.align(pb, join="inner")
    return paired_wilcoxon(pa.to_numpy(), pb.to_numpy())


def agreement(a: pd.DataFrame, b: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Label-free effect of changing only the input: the same fitted model (same seed) on the
    same reps given as A and as B. Share of reps whose verdict is unchanged, mean |change in
    P(incorrect)| and Spearman correlation of P, each averaged over seeds."""
    k = ["exercise", "person", "seed", "rep_id"]
    m = a[k + ["p"]].merge(b[k + ["p"]], on=k, suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b), "conditions do not cover the same reps"
    same, dp, rho = [], [], []
    for _, g in m.groupby("seed"):
        same.append(float(((g.p_a >= threshold) == (g.p_b >= threshold)).mean()))
        dp.append(float((g.p_a - g.p_b).abs().mean()))
        rho.append(float(spearmanr(g.p_a, g.p_b).statistic) if g.p_a.nunique() > 1 and g.p_b.nunique() > 1
                   else np.nan)
    return {"same_verdict": float(np.mean(same)), "mean_abs_dp": float(np.mean(dp)),
            "spearman": float(np.nanmean(rho)) if not np.all(np.isnan(rho)) else np.nan}


def compare(pred: pd.DataFrame, pairs: list[tuple[str, str, str]], paired: bool = True) -> pd.DataFrame:
    """Rows: (name, A, B) -> difference with CI and Wilcoxon p (Holm over the rows, per model)."""
    rows = []
    for model, d in pred.groupby("model"):
        rs = []
        for name, ca, cb in pairs:
            a, b = d[d.condition == ca], d[d.condition == cb]
            if a.empty or b.empty:
                continue
            r = {"model": model, "comparison": name, "a": ca, "b": cb}
            r |= (paired_bootstrap if paired else unpaired_bootstrap)(a, b)
            if paired:
                w = person_wilcoxon(a, b)
                r |= {"n_folds": w["n"], "median_fold_diff": w["median_diff"], "p": w["p"]}
            rs.append(r)
        ps = [r["p"] for r in rs if "p" in r]
        for r, q in zip([r for r in rs if "p" in r], holm(ps) if ps else []):
            r["p_holm"] = q
        rows.extend(rs)
    return pd.DataFrame(rows)
