"""Independent check of the numbers the report uses (E1 final table, E2, E2c).

Recomputes them from the saved predictions with separate code: its own accuracy, sensitivity,
specificity and AUROC (Mann-Whitney ranks, not scikit-learn), its own Holm step and its own
person bootstrap. It does not call rehab.evaluate or rehab.transfer. It also checks the data
rules that make the numbers valid:
  * the E3 hold-out people (REHAB24-6 people 5 and 7) are in no E2 or E2c prediction;
  * every test rep belongs to its fold's test person, and a fold's test people are not among its
    training people (UI-PRMD released folds, REHAB24-6 leave one person out);
  * every rep is scored once per model, condition and seed, with its dataset label;
  * conditions compared as paired cover exactly the same reps;
  * E2 and E2c fit the same Kinect models on the same folds (their K>K predictions agree).

    python scripts/62_verify_results.py

Writes results/verification/verify_results.txt and exits 1 if any check fails.
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from rehab.config import E3_HOLDOUT, EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.io_rehab24 import load_segmentation

OUT = RESULTS_DIR / "verification"
TOL = 1e-9
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# ----------------------------------------------------------------------------- own metrics

def auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC as the Mann-Whitney U of P(incorrect) for incorrect vs correct reps (mid-ranks)."""
    y = np.asarray(y).astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.asarray(p, float))
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(y, p, thr=0.5) -> dict:
    y = np.asarray(y).astype(int)
    hit = (np.asarray(p, float) >= np.asarray(thr, float)).astype(int)
    pos, neg = y == 1, y == 0
    return {"accuracy": float((hit == y).mean()),
            "sensitivity": float(hit[pos].mean()) if pos.any() else float("nan"),
            "specificity": float(1 - hit[neg].mean()) if neg.any() else float("nan"),
            "auroc": auc(y, p)}


def holm_adjust(p: list[float]) -> np.ndarray:
    """Holm step-down: sorted p_(j) times (m - j + 1), made monotone, capped at 1."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


# ----------------------------------------------------------------------------- E1

def verify_e1() -> None:
    print("\n== E1, final table (results/e1/report_final) ==")
    d = RESULTS_DIR / "e1" / "report_final"
    pred = pd.concat([pd.read_csv(p) for p in sorted(d.glob("*_predictions.csv"))], ignore_index=True)
    summ = pd.read_csv(d / "summary.csv")
    models = sorted(pred.model.unique())
    # Released folds: the test people of each fold are its predictions' people; none of them trains it.
    ok_folds, ok_once, ok_label, n_reps = True, True, True, {}
    for ex in EXERCISES:
        u = uiprmd_features(ex, 3)
        label = dict(zip(u.rep_ids.tolist(), u.y.tolist()))
        subj = dict(zip(u.rep_ids.tolist(), u.subjects.tolist()))
        n_reps[ex] = len(u.rep_ids)
        for f in u.folds:
            tr, te = set(u.subjects[f.train_idx].tolist()), set(u.subjects[f.test_idx].tolist())
            ok_folds &= not (tr & te)
            for m in models:
                g = pred[(pred.model == m) & (pred.exercise == ex) & (pred.fold == f.k)]
                ok_folds &= set(g.subject) == te and set(g.rep_id) == set(u.rep_ids[f.test_idx].tolist())
        for m in models:
            g = pred[(pred.model == m) & (pred.exercise == ex)]
            ok_once &= len(g) == n_reps[ex] and g.rep_id.is_unique
            ok_label &= bool((g.y.to_numpy() == g.rep_id.map(label).to_numpy()).all())
            ok_label &= bool((g.subject.to_numpy() == g.rep_id.map(subj).to_numpy()).all())
    check("E1 each fold's test people are the released fold's, never in its training people", ok_folds)
    check("E1 every UI-PRMD rep scored exactly once per model", ok_once,
          ", ".join(f"{ex} {n}" for ex, n in n_reps.items()))
    check("E1 labels and people match the dataset", ok_label)
    thr_const = all(g.threshold.nunique() == 1 for _, g in pred.groupby(["model", "exercise", "fold"]))
    check("E1 one threshold per model and fold (chosen before the fold's test people are seen)", thr_const)

    worst = 0.0
    for label, tuned in (("threshold_0.5", False), ("tuned_threshold", True)):
        rows = []
        for (m, ex, k), g in pred.groupby(["model", "exercise", "fold"]):
            thr = g.threshold.to_numpy() if tuned else 0.5
            rows.append({"model": m, "exercise": ex, "fold": k, **scores(g.y, g.p, thr)})
        ft = pd.DataFrame(rows)
        for m, gm in ft.groupby("model"):
            ref = summ[(summ.threshold == label) & (summ.model == m)].iloc[0]
            mine = {f"acc_{ex}": gm[gm.exercise == ex].accuracy.mean() for ex in EXERCISES}
            mine["acc_mean_of_exercises"] = np.mean(list(mine.values()))
            mine |= {"sensitivity": gm.sensitivity.mean(), "specificity": gm.specificity.mean(),
                     "auroc": gm.auroc.mean()}
            for k, v in mine.items():
                worst = max(worst, abs(v - ref[k]))
        # Wilcoxon of the small trees against every other model, Holm within each metric
        w = pd.read_csv(d / f"wilcoxon_small_trees_{label}.csv")
        ft = ft.sort_values(["exercise", "fold"])
        a = ft[ft.model == "small_trees"]
        for metric in ("accuracy", "sensitivity"):
            ps, names = [], []
            for m in sorted(set(models) - {"small_trees"}):
                b = ft[ft.model == m]
                ps.append(wilcoxon_p(a[metric].to_numpy(), b[metric].to_numpy()))
                names.append(m)
            for m, p, q in zip(names, ps, holm_adjust(ps)):
                r = w[(w.vs == m) & (w.metric == metric)].iloc[0]
                worst = max(worst, abs(p - r.p), abs(q - r.p_holm))
    check("E1 summary, fold metrics, Wilcoxon p and Holm p recomputed", worst < 1e-6, f"max |diff| {worst:.2e}")
    s = summ[summ.threshold == "threshold_0.5"].set_index("model")
    print("   E1 at 0.5, mean of exercises: " + ", ".join(
        f"{m} {s.loc[m, 'acc_mean_of_exercises']:.3f}" for m in s.sort_values("acc_mean_of_exercises").index[::-1]))


# ----------------------------------------------------------------------------- E2

def e2_reference() -> tuple[dict, dict]:
    seg = load_segmentation()
    return {r.rep_id: r.subject for r in seg}, {r.rep_id: r.label for r in seg}


def pooled_by_seed(g: pd.DataFrame) -> dict:
    """E2 convention: each seed's reps of one exercise pooled, then the mean over seeds."""
    per = [scores(h.y, h.p) for _, h in g.groupby("seed")]
    return {k: float(np.nanmean([s[k] for s in per])) for k in per[0]}


def person_counts(g: pd.DataFrame) -> dict:
    ok = ((g.p >= 0.5).astype(int) == g.y).astype(int)
    out = {}
    for (ex, q), h in g.assign(ok=ok).groupby(["exercise", "person"]):
        out.setdefault(ex, {})[q] = (h.groupby("seed").ok.sum().sort_index().to_numpy(float),
                                     len(h) / h.seed.nunique())
    return out


def boot_ci(a: pd.DataFrame, b: pd.DataFrame, paired: bool, n_boot: int = 4000, seed: int = 20261219):
    """Person bootstrap of mean-over-exercises accuracy A - B (own implementation and seed)."""
    ca, cb = person_counts(a), person_counts(b)
    rng = np.random.default_rng(seed)

    def acc(c, ex, people):
        cor = np.sum([c[ex][q][0] for q in people], 0)
        n = np.sum([c[ex][q][1] for q in people])
        return float(np.mean(cor / n))

    point = np.mean([acc(ca, ex, list(ca[ex])) for ex in ca]) - np.mean([acc(cb, ex, list(cb[ex])) for ex in cb])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        da, db = [], []
        for ex in ca:
            pa = list(rng.choice(sorted(ca[ex]), len(ca[ex])))
            pb = pa if paired else list(rng.choice(sorted(cb[ex]), len(cb[ex])))
            da.append(acc(ca, ex, pa))
            db.append(acc(cb, ex, pb))
        diffs[i] = np.mean(da) - np.mean(db)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def person_acc(g: pd.DataFrame) -> pd.Series:
    ok = ((g.p >= 0.5).astype(int) == g.y).astype(float)
    return g.assign(ok=ok).groupby(["exercise", "person", "seed"]).ok.mean().groupby(["exercise", "person"]).mean()


def verify_e2() -> pd.DataFrame:
    print("\n== E2, real camera (results/e2_final) ==")
    d = pd.read_csv(RESULTS_DIR / "e2_final" / "predictions.csv.gz")
    d["person"] = d.person.astype(str)
    subj, label = e2_reference()
    rehab = d[d.condition != "K>K"]
    kk = d[d.condition == "K>K"]
    holdout = set(E3_HOLDOUT)
    check("E2 hold-out people absent (by fold person and by each rep's own person)",
          not (set(rehab.person) & holdout) and not (set(rehab.rep_id.map(subj)) & holdout)
          and not any(r.startswith("rehab24") for r in kk.rep_id))
    check("E2 every REHAB24-6 test rep belongs to its fold's test person",
          bool((rehab.rep_id.map(subj) == rehab.person).all()))
    check("E2 labels match REHAB24-6 Segmentation.csv", bool((rehab.rep_id.map(label) == rehab.y).all()))
    once = rehab.groupby(["model", "condition", "seed"]).rep_id.apply(lambda s: s.is_unique).all()
    sets = rehab.groupby(["model", "exercise", "condition"]).rep_id.apply(frozenset)
    same = all(len(set(g.tolist())) == 1 for _, g in sets.groupby(level=[0, 1]))
    check("E2 each rep scored once per model, condition and seed; every condition on the same reps",
          bool(once) and same, f"{rehab.rep_id.nunique()} reps, "
          + ", ".join(f"{ex} {n}" for ex, n in rehab.groupby('exercise').rep_id.nunique().items()))
    ok_k = True
    for ex in ("deep_squat", "inline_lunge", "shoulder_abduction"):
        u = uiprmd_features(ex, 3)
        s = dict(zip(u.rep_ids.tolist(), u.subjects.tolist()))
        for f in u.folds:
            ok_k &= not (set(u.subjects[f.train_idx].tolist()) & set(u.subjects[f.test_idx].tolist()))
        g = kk[kk.exercise == ex]
        ok_k &= bool((g.rep_id.map(s) == g.person).all())
        ok_k &= all(len(h) == len(u.rep_ids) and h.rep_id.is_unique for _, h in g.groupby(["model", "seed"]))
    check("E2 K>K: UI-PRMD released folds, each rep once per seed, test people not in training", ok_k)

    summ = pd.read_csv(RESULTS_DIR / "e2_final" / "summary.csv")
    worst = 0.0
    mine_rows = []
    for (m, ex, c), g in d.groupby(["model", "exercise", "condition"]):
        mine = pooled_by_seed(g)
        mine_rows.append({"model": m, "exercise": ex, "condition": c, **mine})
        ref = summ[(summ.model == m) & (summ.exercise == ex) & (summ.condition == c)].iloc[0]
        worst = max(worst, *(abs(mine[k] - ref[k]) for k in mine))
    mine_t = pd.DataFrame(mine_rows)
    for (m, c), g in mine_t.groupby(["model", "condition"]):
        ref = summ[(summ.model == m) & (summ.exercise == "mean") & (summ.condition == c)].iloc[0]
        worst = max(worst, abs(g.accuracy.mean() - ref.accuracy), abs(g.auroc.mean() - ref.auroc))
    check("E2 accuracy, sensitivity, specificity, AUROC recomputed (per exercise and mean)", worst < TOL,
          f"max |diff| {worst:.2e}")

    cmp_ = pd.read_csv(RESULTS_DIR / "e2_final" / "comparisons.csv")
    worst_pt, worst_p, ci_rows = 0.0, 0.0, []
    for m, cm in cmp_.groupby("model", sort=False):
        paired = cm[cm.n_folds.notna()]
        ps = []
        for r in paired.itertuples():
            a = rehab[(rehab.model == m) & (rehab.condition == r.a)]
            b = rehab[(rehab.model == m) & (rehab.condition == r.b)]
            pa, pb = person_acc(a).align(person_acc(b), join="inner")
            ps.append(wilcoxon_p(pa.to_numpy(), pb.to_numpy()))
            pt, lo, hi = boot_ci(a, b, paired=True)
            worst_pt = max(worst_pt, abs(pt - r.diff))
            ci_rows.append((m, r.comparison, r.diff, r.ci_lo, r.ci_hi, lo, hi, r.p_holm))
        for r, p, q in zip(paired.itertuples(), ps, holm_adjust(ps)):
            worst_p = max(worst_p, abs(p - r.p), abs(q - r.p_holm))
        for r in cm[cm.n_folds.isna()].itertuples():
            a = d[(d.model == m) & (d.condition == r.a)]
            b = d[(d.model == m) & (d.condition == r.b)]
            pt, lo, hi = boot_ci(a, b, paired=False)
            worst_pt = max(worst_pt, abs(pt - r.diff))
            ci_rows.append((m, r.comparison, r.diff, r.ci_lo, r.ci_hi, lo, hi, np.nan))
    check("E2 differences recomputed", worst_pt < TOL, f"max |diff| {worst_pt:.2e}")
    check("E2 Wilcoxon p (20 person folds) and Holm p recomputed", worst_p < 1e-9, f"max |diff| {worst_p:.2e}")
    ci = pd.DataFrame(ci_rows, columns=["model", "comparison", "diff", "ci_lo", "ci_hi", "my_lo", "my_hi", "p_holm"])
    ci["max_bound_gap"] = np.maximum((ci.ci_lo - ci.my_lo).abs(), (ci.ci_hi - ci.my_hi).abs())
    ci["same_side_of_0"] = ((ci.ci_lo > 0) == (ci.my_lo > 0)) & ((ci.ci_hi < 0) == (ci.my_hi < 0))
    check("E2 95% CIs reproduced by a second bootstrap (other seed): bounds within 0.02",
          bool((ci.max_bound_gap < 0.02).all()), f"largest gap {ci.max_bound_gap.max():.4f}")
    check("E2 every CI keeps or excludes 0 in both bootstraps", bool(ci.same_side_of_0.all()),
          "; ".join(f"{r.model}: {r.comparison}" for r in ci[~ci.same_side_of_0].itertuples()) or "")

    ag = pd.read_csv(RESULTS_DIR / "e2_final" / "agreement.csv")
    worst = 0.0
    for r in ag.itertuples():
        a = rehab[(rehab.model == r.model) & (rehab.exercise == r.exercise) & (rehab.condition == r.a)]
        b = rehab[(rehab.model == r.model) & (rehab.exercise == r.exercise) & (rehab.condition == r.b)]
        k = ["person", "seed", "rep_id"]
        mm = a[k + ["p"]].merge(b[k + ["p"]], on=k, suffixes=("_a", "_b"))
        same = np.mean([((h.p_a >= 0.5) == (h.p_b >= 0.5)).mean() for _, h in mm.groupby("seed")])
        dp = np.mean([(h.p_a - h.p_b).abs().mean() for _, h in mm.groupby("seed")])
        worst = max(worst, abs(same - r.same_verdict), abs(dp - r.mean_abs_dp))
    check("E2 label-free agreement (same verdict, mean |change in P|) recomputed", worst < TOL,
          f"max |diff| {worst:.2e}")
    return kk


# ----------------------------------------------------------------------------- E2c

def verify_e2c(kk_e2: pd.DataFrame) -> None:
    print("\n== E2c, simulated camera on UI-PRMD (results/e2_simulated) ==")
    base = RESULTS_DIR / "e2_simulated"
    d = pd.concat([pd.read_csv(p) for p in sorted((base / "partial").glob("*.csv"))], ignore_index=True)
    import json
    design = json.loads((base / "design.json").read_text())
    ok = True
    for ex, c in design["curves"].items():
        tr, te = set(c["train_curve_people"]), set(c["test_curve_people"])
        ok &= not (tr & te) and not ((tr | te) & set(E3_HOLDOUT))
    check("E2c camera error curves: training and test curve people disjoint, no hold-out person", ok)
    ok_f, ok_once = True, True
    for ex in EXERCISES:
        u = uiprmd_features(ex, 3)
        lab = dict(zip(u.rep_ids.tolist(), u.y.tolist()))
        for f in u.folds:
            te = set(u.subjects[f.test_idx].tolist())
            ok_f &= not (set(u.subjects[f.train_idx].tolist()) & te)
            g = d[(d.exercise == ex) & (d.fold == f.k)]
            ok_f &= set(g.person) == te and bool((g.rep_id.map(lab) == g.y).all())
        for (m, c, s), g in d[d.exercise == ex].groupby(["model", "condition", "seed"]):
            draws = g.draw.nunique()
            ok_once &= len(g) == len(u.rep_ids) * draws and not g.duplicated(["rep_id", "draw"]).any()
    check("E2c test people are the released fold's and not in its training people; labels match", ok_f)
    check("E2c every rep scored once per model, condition, seed and draw", ok_once)

    rows = []
    for (m, ex, k, c), g in d.groupby(["model", "exercise", "fold", "condition"]):
        per = [scores(h.y, h.p) for _, h in g.groupby("seed")]
        rows.append({"model": m, "exercise": ex, "fold": k, "condition": c,
                     **{q: float(np.nanmean([s[q] for s in per])) for q in per[0]}})
    fm = pd.DataFrame(rows)
    summ = pd.read_csv(base / "summary.csv")
    t = fm.groupby(["model", "condition", "exercise"])[["accuracy", "sensitivity", "specificity", "auroc"]].mean()
    worst = 0.0
    for (m, c, ex), r in t.iterrows():
        ref = summ[(summ.model == m) & (summ.condition == c) & (summ.exercise == ex)].iloc[0]
        worst = max(worst, *(abs(r[q] - ref[q]) for q in ("accuracy", "sensitivity", "specificity", "auroc")))
    for (m, c), g in t.reset_index().groupby(["model", "condition"]):
        ref = summ[(summ.model == m) & (summ.condition == c) & (summ.exercise == "mean")].iloc[0]
        worst = max(worst, abs(g.accuracy.mean() - ref.accuracy))
    check("E2c metrics recomputed (fold means, as E1)", worst < TOL, f"max |diff| {worst:.2e}")

    cmp_ = pd.read_csv(base / "comparisons.csv")
    worst = 0.0
    for m, cm in cmp_.groupby("model", sort=False):
        ps = []
        for r in cm.itertuples():
            a = fm[(fm.model == m) & (fm.condition == r.a)].set_index(["exercise", "fold"]).accuracy
            b = fm[(fm.model == m) & (fm.condition == r.b)].set_index(["exercise", "fold"]).accuracy
            a, b = a.align(b, join="inner")
            ps.append(wilcoxon_p(a.to_numpy(), b.to_numpy()))
            worst = max(worst, abs((a - b).groupby(level=0).mean().mean() - r.diff))
        for r, p, q in zip(cm.itertuples(), ps, holm_adjust(ps)):
            worst = max(worst, abs(p - r.p), abs(q - r.p_holm))
    check("E2c differences, Wilcoxon p (23 folds) and Holm p recomputed", worst < 1e-9, f"max |diff| {worst:.2e}")

    # The Kinect models of E2 (K>K) and E2c (K>K) are the same fits: same data, settings and seeds.
    k2 = d[d.condition == "K>K"][["model", "exercise", "seed", "rep_id", "p"]]
    k1 = kk_e2[["model", "exercise", "seed", "rep_id", "p"]]
    mm = k1.merge(k2, on=["model", "exercise", "seed", "rep_id"], suffixes=("_e2", "_e2c"))
    gap = mm.assign(g=(mm.p_e2 - mm.p_e2c).abs()).groupby("model").g.max()
    flips = mm.assign(f=(mm.p_e2 >= 0.5) != (mm.p_e2c >= 0.5)).groupby("model").f.sum()
    check("E2 and E2c K>K: same reps", len(mm) == len(k1), f"{len(mm)} of {len(k1)}")
    check("E2 and E2c K>K: small trees identical (deterministic refit)", gap.get("small_trees", 1.0) < 1e-9,
          f"max |dP| {gap.get('small_trees', np.nan):.2e}")
    check("E2 and E2c K>K: TCN reproduced by the second run (seeded, one CPU thread)",
          gap.get("tcn", 1.0) < 1e-4, f"max |dP| {gap.get('tcn', np.nan):.2e}, verdicts flipped "
          f"{int(flips.get('tcn', 0))} of {int((mm.model == 'tcn').sum())}")
    lunge = d[(d.condition == "K>K") & (d.exercise == "inline_lunge") & (d.model == "small_trees")]
    pooled = pooled_by_seed(lunge)["accuracy"]
    e2_val = pd.read_csv(RESULTS_DIR / "e2_final" / "summary.csv").query(
        "model == 'small_trees' and exercise == 'inline_lunge' and condition == 'K>K'").accuracy.iloc[0]
    check("E2c lunge K>K pooled over reps equals E2's (they differ only in fold-mean vs pooled averaging)",
          abs(pooled - e2_val) < TOL, f"pooled {pooled:.4f} vs E2 {e2_val:.4f}")


def main() -> int:
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with redirect_stdout(Tee()):
        verify_e1()
        kk = verify_e2()
        verify_e2c(kk)
        print(f"\n{'ALL CHECKS PASSED' if not FAILS else f'{len(FAILS)} CHECK(S) FAILED: ' + '; '.join(FAILS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_results.txt").write_text(buf.getvalue())
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
