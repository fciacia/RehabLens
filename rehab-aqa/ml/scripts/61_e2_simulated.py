"""E2c (objective 2, all four exercises): the Kinect model under real camera error, before and
after fine-tuning, scored with UI-PRMD's own labels on its 23 released folds.

Why: the real-camera test (scripts/60_e2_transfer.py) runs on REHAB24-6, which has no
sit-to-stand and defines an incorrect squat differently from UI-PRMD. Here the task and the labels
stay UI-PRMD's and only the input gets the camera's error. The error is real, borrowed from
REHAB24-6 (as scripts/51_sit_to_stand.py did for sit-to-stand alone): for every REHAB24-6 rep,
BlazePose minus motion capture of the same rep (100 frames x 45 channels, both on the motion
capture's canonical side) is one camera error curve. Adding a curve to a UI-PRMD rep gives a
camera-like rep with a known label.

Design fixed on 19 Dec 2026 before any run:
* Curves come from the REHAB24-6 development people only (the E3 hold-out is never loaded), from
  the same exercise; sit-to-stand borrows the squat's (side view, same joints moving).
* Curve people are split, alternating in sorted order, into training curves and test curves, so a
  camera-like test rep never carries an error curve that fine-tuning saw.
* Settings: each exercise's E1 modal setting (rehab.transfer.modal_settings), as in script 60.
* Conditions per released fold (test people never in training):
    K>K        trained on clean Kinect reps, tested on clean reps            reference
    K>K~C      the same models on camera-like test reps                     before fine-tuning
    K>K~C+ft   fine-tuned on the training reps + 4 camera-like copies       after fine-tuning
    K+ft>K     the fine-tuned models on clean test reps                     cost on clean input
  TCN: fine-tuning = 30 more epochs at lr 3e-4 (base z-score kept). Trees: refit on the training
  reps + 4 camera-like copies.
* 5 camera-like draws per test rep, 5 seeds, threshold 0.5. Wilcoxon over the 23 folds (Holm), as E1.

    python scripts/61_e2_simulated.py run --models small_trees,tcn --workers 10
    python scripts/61_e2_simulated.py summary
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.config import E3_HOLDOUT, EXERCISES, FIG_DIR, RESULTS_DIR
from rehab.evaluate import metrics
from rehab.stats import holm, paired_wilcoxon
from rehab.transfer import camera_error_curves, split_people

OUT = RESULTS_DIR / "e2_simulated"
SEEDS, COPIES, TEST_DRAWS = 5, 4, 5
CURVE_SOURCE = {"deep_squat": "deep_squat", "inline_lunge": "inline_lunge", "sit_to_stand": "deep_squat",
                "shoulder_abduction": "shoulder_abduction"}


def _e2():
    """scripts/60_e2_transfer.py as a module (settings, model families, epochs)."""
    p = Path(__file__).with_name("60_e2_transfer.py")
    sp = importlib.util.spec_from_file_location("e2_transfer", p)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def curves(ex: str):
    err, who = camera_error_curves(CURVE_SOURCE[ex])
    assert not set(who.tolist()) & set(E3_HOLDOUT)
    tr_people, te_people = split_people(who)
    return err[np.isin(who, tr_people)], err[np.isin(who, te_people)], tr_people, te_people


def job(a) -> None:
    model, ex, k = a
    path = OUT / "partial" / f"{model}_{ex}_{k}.csv"
    if path.exists():
        return
    e2 = _e2()
    if model == "tcn":
        e2._tf_threads()
    from rehab.canonical import canonical_side  # noqa: PLC0415
    from rehab.dataset import uiprmd_features  # noqa: PLC0415

    t0 = time.time()
    u = uiprmd_features(ex, 3)
    x = canonical_side(u.x, ex, 3)[..., :45].astype(np.float32)
    f = u.folds[k]
    a_, b_ = f.train_idx, f.test_idx
    assert not set(u.subjects[a_]) & set(u.subjects[b_])
    tr_err, te_err, _, _ = curves(ex)
    fam = e2.Fam(model, e2.settings()[model][ex], 3)
    rows = []

    def add(cond, p, y, subj, rid, s, draw=-1):
        rows.extend({"model": model, "exercise": ex, "fold": k, "condition": cond, "seed": s, "draw": draw,
                     "person": q, "rep_id": r, "y": int(t), "p": float(v)} for q, r, t, v in zip(subj, rid, y, p))

    yb, sb, rb = u.y[b_], u.subjects[b_], u.rep_ids[b_]
    for s in range(SEEDS):
        rng = np.random.default_rng(1000 * k + s)
        test_cam = [x[b_] + te_err[np.random.default_rng(10_000 + 100 * k + d).integers(0, len(te_err), len(b_))]
                    for d in range(TEST_DRAWS)]  # the same camera-like test reps for every seed and model
        m = fam.fit(x[a_], u.y[a_], s, e2.PRETRAIN_EPOCHS)
        add("K>K", fam.predict(m, x[b_]), yb, sb, rb, s)
        for d, xt in enumerate(test_cam):
            add("K>K~C", fam.predict(m, xt), yb, sb, rb, s, d)
        cam_copies = [x[a_] + tr_err[rng.integers(0, len(tr_err), len(a_))] for _ in range(COPIES)]
        xf = np.concatenate([x[a_]] + cam_copies).astype(np.float32)
        yf = np.tile(u.y[a_], COPIES + 1)
        if model == "tcn":
            mf = ("tcn", fam.ad.finetune(m[1], xf, yf, 100 + s, epochs=e2.FT_EPOCHS))
        else:
            mf = ("trees", fam.ad.fit(xf, yf, fam.cfg, s), xf, yf)
        add("K+ft>K", fam.predict(mf, x[b_]), yb, sb, rb, s)
        for d, xt in enumerate(test_cam):
            add("K>K~C+ft", fam.predict(mf, xt), yb, sb, rb, s, d)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[{model}/{ex}/fold {k}] {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


def run(args) -> None:
    from rehab.dataset import uiprmd_features  # noqa: PLC0415

    (OUT / "partial").mkdir(parents=True, exist_ok=True)
    design = {}
    for ex in EXERCISES:
        tr, te, ptr, pte = curves(ex)
        design[ex] = {"curves_from": CURVE_SOURCE[ex], "train_curves": len(tr), "test_curves": len(te),
                      "train_curve_people": ptr, "test_curve_people": pte,
                      "median_abs_angle_error_deg": np.round(np.median(np.abs(te[..., 36:]), axis=(0, 1)), 2).tolist()}
    (OUT / "design.json").write_text(json.dumps({"seeds": SEEDS, "copies": COPIES, "test_draws": TEST_DRAWS,
                                                 "settings": _e2().settings(), "curves": design}, indent=1))
    todo = [(m, ex, k) for m in args.models.split(",") for ex in EXERCISES
            for k in range(len(uiprmd_features(ex, 3).folds))
            if not (OUT / "partial" / f"{m}_{ex}_{k}.csv").exists()]
    todo.sort(key=lambda j: j[0] != "tcn")
    print(f"{len(todo)} jobs", flush=True)
    if args.workers <= 1:
        for j in todo:
            job(j)
    else:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(job, todo):
                pass


def fold_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """Per (model, exercise, fold, condition): metrics of each seed's model (all draws pooled), mean over seeds."""
    rows = []
    for (m, ex, k, c), g in d.groupby(["model", "exercise", "fold", "condition"]):
        ms = [metrics(h.y.values, h.p.values, 0.5) for _, h in g.groupby("seed")]
        rows.append({"model": m, "exercise": ex, "fold": k, "condition": c,
                     **{q: float(np.nanmean([x[q] for x in ms])) for q in
                        ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "auroc")}})
    return pd.DataFrame(rows)


PAIRS = [("camera loss before fine-tuning (K>K - K>K~C)", "K>K", "K>K~C"),
         ("gain from fine-tuning (K>K~C+ft - K>K~C)", "K>K~C+ft", "K>K~C"),
         ("camera loss after fine-tuning (K>K - K>K~C+ft)", "K>K", "K>K~C+ft"),
         ("cost of fine-tuning on clean input (K>K - K+ft>K)", "K>K", "K+ft>K")]


def summary(args) -> None:
    d = pd.concat([pd.read_csv(p) for p in sorted((OUT / "partial").glob("*.csv"))], ignore_index=True)
    fm = fold_metrics(d)
    fm.to_csv(OUT / "fold_metrics.csv", index=False)
    t = fm.groupby(["model", "condition", "exercise"])[["accuracy", "balanced_accuracy", "sensitivity", "specificity",
                                                        "f1", "auroc"]].mean().reset_index()
    mean = t.groupby(["model", "condition"])[["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1",
                                              "auroc"]].mean().reset_index().assign(exercise="mean")
    t = pd.concat([t, mean], ignore_index=True)
    t.to_csv(OUT / "summary.csv", index=False)
    rows = []
    for m, g in fm.groupby("model"):
        rs = []
        for name, a, b in PAIRS:
            pa = g[g.condition == a].set_index(["exercise", "fold"]).accuracy
            pb = g[g.condition == b].set_index(["exercise", "fold"]).accuracy
            pa, pb = pa.align(pb, join="inner")
            w = paired_wilcoxon(pa.to_numpy(), pb.to_numpy())
            # mean over exercises of the mean over folds, as the E1 tables
            diff = float((pa - pb).groupby(level=0).mean().mean())
            rng = np.random.default_rng(0)
            ex_folds = {ex: (pa - pb).loc[ex].to_numpy() for ex in pa.index.get_level_values(0).unique()}
            boots = [np.mean([rng.choice(v, len(v)).mean() for v in ex_folds.values()]) for _ in range(4000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rs.append({"model": m, "comparison": name, "a": a, "b": b, "diff": diff, "ci_lo": lo, "ci_hi": hi,
                       "n_folds": w["n"], "median_fold_diff": w["median_diff"], "p": w["p"]})
        for r, q in zip(rs, holm([r["p"] for r in rs])):
            r["p_holm"] = q
        rows.extend(rs)
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "comparisons.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.pivot_table(index=["model", "condition"], columns="exercise", values="accuracy").round(3))
    print(t.pivot_table(index=["model", "condition"], columns="exercise", values="sensitivity").round(3))
    print(c.round(4).to_string(index=False))
    figure(t)


def figure(t: pd.DataFrame) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    (FIG_DIR / "e2_final").mkdir(parents=True, exist_ok=True)
    conds = ["K>K", "K>K~C", "K>K~C+ft", "K+ft>K"]
    names = {"deep_squat": "Squat", "inline_lunge": "Lunge", "sit_to_stand": "Sit-to-stand",
             "shoulder_abduction": "Abduction", "mean": "Mean"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, model in zip(axes, ("tcn", "small_trees")):
        s = t[(t.model == model) & t.condition.isin(conds)]
        piv = s.pivot(index="exercise", columns="condition", values="accuracy").reindex(list(names))[conds]
        piv.index = [names[i] for i in piv.index]
        piv.plot.bar(ax=ax, rot=0, width=0.8)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_ylim(0, 1)
        ax.set_title({"tcn": "TCN (proposed)", "small_trees": "Small trees"}[model])
        ax.set_ylabel("Accuracy (threshold 0.5)")
        ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "e2_final" / "e2c_simulated.png", dpi=200)
    plt.savefig(FIG_DIR / "e2_final" / "e2c_simulated.pdf")
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--models", default="small_trees,tcn")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
