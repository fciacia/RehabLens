"""E2 (M4): from depth sensor to BlazePose, on REHAB24-6 (proposal Table 4).

Exercises shared with UI-PRMD: deep squat, inline lunge, shoulder abduction. The E3
hold-out people (rehab.config.E3_HOLDOUT) are left out of everything here. Evaluation is
leave-one-person-out (LOSO) on REHAB24-6, threshold 0.5, two seeds averaged.

Conditions (model = feature trees "stats/et" and TCN v2 "canonical + delta"):
  mocap_scratch      REHAB mocap, LOSO                 -> ceiling on these reps
  blaze_scratch      REHAB BlazePose (app camera), LOSO -> mocap - this = camera cost (E2a)
  blaze2d_scratch    as above with x, y only (2.6)
  zeroshot           trained on all UI-PRMD, tested on REHAB BlazePose (E2b)
  zeroshot_mocap     trained on all UI-PRMD, tested on REHAB mocap (dataset shift without camera)
  finetune           UI-PRMD model fine-tuned on the REHAB BlazePose training people, LOSO (E2b)
                     (trees: UI-PRMD + REHAB training people pooled)

Writes results/e2/predictions.csv, results/e2/e2_summary.csv and figures in results/figs/e2/.

    python scripts/40_run_e2.py [--models trees,tcn] [--exercises deep_squat]
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import E3_HOLDOUT, FIG_DIR, RESULTS_DIR
from rehab.dataset import loso_folds, rehab24_blazepose_features, rehab24_mocap_features, uiprmd_features
from rehab.evaluate import metrics, subject_bootstrap_ci
from rehab.models.adapters import FeatureTreeAdapter

E2_EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")
TREE_CFG = {"features": "stats", "model": "et", "extra": "none"}
TCN_CFG = {"filters": 24, "kernel_size": 7, "dropout": 0.3, "lr": 1e-3}
SCRATCH_EPOCHS, PRETRAIN_EPOCHS, FT_EPOCHS = 60, 40, 30


def keep(s):
    m = ~np.isin(s.subjects, E3_HOLDOUT)
    return s.x[m], s.y[m], s.subjects[m], s.rep_ids[m]


class Runner:
    def __init__(self, model: str, dims: int, seeds: int):
        self.model, self.dims, self.seeds = model, dims, seeds
        if model == "tcn":
            from rehab.train import TCNAdapter  # noqa: PLC0415

            self.tcn = TCNAdapter(dims=dims, delta=True, grid_name="v2")
        else:
            self.trees = FeatureTreeAdapter()

    def fit_predict(self, xtr, ytr, xte, epochs=SCRATCH_EPOCHS):
        ps = []
        for s in range(self.seeds):
            if self.model == "tcn":
                f = self.tcn.fit(xtr, ytr, TCN_CFG, s, epochs=epochs)
                ps.append(self.tcn.predict(f, xte))
            else:
                f = self.trees.fit(xtr, ytr, TREE_CFG, s)
                ps.append(self.trees.predict(f, xte))
        return np.mean(ps, 0)

    def pretrain(self, x, y):
        return [self.tcn.fit(x, y, TCN_CFG, s, epochs=PRETRAIN_EPOCHS) for s in range(self.seeds)]

    def finetune_predict(self, bases, xtr, ytr, xte):
        return np.mean([self.tcn.predict(self.tcn.finetune(b, xtr, ytr, 100 + s, epochs=FT_EPOCHS), xte)
                        for s, b in enumerate(bases)], 0)


def loso(runner, x, y, subj, fn=None):
    p = np.zeros(len(y))
    for f in loso_folds(subj):
        p[f.test_idx] = (fn or runner.fit_predict)(x[f.train_idx], y[f.train_idx], x[f.test_idx])
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="trees,tcn")
    ap.add_argument("--exercises", default=",".join(E2_EXERCISES))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if "tcn" in args.models:
        import tensorflow as tf  # noqa: PLC0415

        tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TF_THREADS", "2")))
        tf.config.threading.set_inter_op_parallelism_threads(1)

    out = RESULTS_DIR / "e2"
    (out / "partial").mkdir(parents=True, exist_ok=True)
    for model in args.models.split(","):
        for ex in args.exercises.split(","):
            part = out / "partial" / f"{model}_{ex}{args.tag}.csv"
            if part.exists():
                print(f"[{model}/{ex}] done earlier")
                continue
            t0, rows = time.time(), []
            u = uiprmd_features(ex, 3)
            ux = canonical_side(u.x, ex, 3)
            mo = rehab24_mocap_features(ex)
            bp = rehab24_blazepose_features(ex)
            b2 = rehab24_blazepose_features(ex, dims=2)
            mx, my, ms, mr = keep(mo)
            bx, by, bs, br = keep(bp)
            b2x, b2y, b2s, b2r = keep(b2)
            mx, bx, b2x = canonical_side(mx, ex, 3), canonical_side(bx, ex, 3), canonical_side(b2x, ex, 2)

            r3, r2 = Runner(model, 3, args.seeds), Runner(model, 2, args.seeds)

            def add(cond, y, p, subj, rid):
                rows.extend({"model": model, "exercise": ex, "condition": cond, "subject": s, "rep_id": r,
                             "y": int(t), "p": float(q)} for t, q, s, r in zip(y, p, subj, rid))

            add("mocap_scratch", my, loso(r3, mx, my, ms), ms, mr)
            add("blaze_scratch", by, loso(r3, bx, by, bs), bs, br)
            add("blaze2d_scratch", b2y, loso(r2, b2x, b2y, b2s), b2s, b2r)
            if model == "tcn":
                bases = r3.pretrain(ux, u.y)
                add("zeroshot", by, np.mean([r3.tcn.predict(b, bx) for b in bases], 0), bs, br)
                add("zeroshot_mocap", my, np.mean([r3.tcn.predict(b, mx) for b in bases], 0), ms, mr)
                add("finetune", by, loso(r3, bx, by, bs, lambda a, b, c: r3.finetune_predict(bases, a, b, c)), bs, br)
            else:
                add("zeroshot", by, r3.fit_predict(ux, u.y, bx), bs, br)
                add("zeroshot_mocap", my, r3.fit_predict(ux, u.y, mx), ms, mr)

                def pooled(a, b, c):
                    return r3.fit_predict(np.concatenate([ux, a]), np.concatenate([u.y, b]), c)

                add("finetune", by, loso(r3, bx, by, bs, pooled), bs, br)
            pd.DataFrame(rows).to_csv(part, index=False)
            d = pd.DataFrame(rows)
            accs = d.groupby("condition").apply(lambda g: ((g.p >= 0.5) == g.y).mean(), include_groups=False)
            print(f"[{model}/{ex}] {time.time() - t0:.0f}s " + " ".join(f"{k}={v:.3f}" for k, v in accs.items()),
                  flush=True)

    parts = sorted((out / "partial").glob("*.csv"))
    if not parts:
        return
    d = pd.concat([pd.read_csv(p) for p in parts])
    d.to_csv(out / "predictions.csv", index=False)
    summ = []
    for (m, e, c), g in d.groupby(["model", "exercise", "condition"]):
        mt = metrics(g.y.values, g.p.values, 0.5)
        per_person = g.groupby("subject").apply(lambda h: ((h.p >= 0.5) == h.y).mean(), include_groups=False)
        lo, hi = subject_bootstrap_ci(g.y, g.p, 0.5, g.subject)  # resamples people
        summ.append({"model": m, "exercise": e, "condition": c, "n": len(g), "people": g.subject.nunique(),
                     "accuracy": mt["accuracy"], "acc_person_mean": per_person.mean(),
                     "sensitivity": mt["sensitivity"], "specificity": mt["specificity"], "auroc": mt["auroc"],
                     "acc_ci_lo": lo, "acc_ci_hi": hi})
    s = pd.DataFrame(summ)
    s.to_csv(out / "e2_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["model", "condition"], columns="exercise", values="accuracy").round(3))
    figures(s)


def figures(s: pd.DataFrame) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    (FIG_DIR / "e2").mkdir(parents=True, exist_ok=True)
    for name, conds in {"camera_cost": ["mocap_scratch", "blaze_scratch", "blaze2d_scratch"],
                        "finetune_gain": ["zeroshot", "blaze_scratch", "finetune"]}.items():
        sub = s[s.condition.isin(conds)]
        fig, axes = plt.subplots(1, sub.model.nunique(), figsize=(5 * sub.model.nunique(), 3.6), squeeze=False)
        for ax, (m, g) in zip(axes[0], sub.groupby("model")):
            t = g.pivot(index="exercise", columns="condition", values="accuracy")[conds]
            t.plot.bar(ax=ax, rot=0)
            ax.set_ylim(0, 1)
            ax.axhline(0.5, color="grey", lw=0.8, ls=":")
            ax.set_title(f"{m}: {name.replace('_', ' ')}")
            ax.set_ylabel("LOSO accuracy")
            ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "e2" / f"{name}.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
