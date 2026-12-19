"""E2, final (objective 2): how well the model still works when its input changes from sensor
skeletons to BlazePose landmarks taken from normal video, before and after fine-tuning.

Design fixed on 19 Dec 2026, before any run of this script. It replaces the first E2
(scripts/40_run_e2.py), which trained a separate model on each input and so never measured
the same model on a new input, and whose UI-PRMD transfer mixed the camera with the two
datasets' different definitions of an incorrect repetition.

Data: REHAB24-6 development people (E3 hold-out people 5 and 7 are never loaded), squat, lunge,
abduction. Only reps present in BOTH motion capture and BlazePose are used (rehab.transfer.
paired_rehab), so every condition is scored on the same reps with the same labels. UI-PRMD
(Kinect, a depth sensor) as in E1.

Models: the two lightweight models of objective 1, each exercise with the setting E1's nested
CV chose most often on UI-PRMD (rehab.transfer.modal_settings). No REHAB24-6 person is used to
choose a setting, an epoch count or a threshold:
  tcn          the proposed TCN (canonical side, delta channels, augmentation), 60 epochs from
               scratch, 40 on UI-PRMD, fine-tuning 30 epochs at lr 3e-4 (as the first E2)
  small_trees  the size-capped trees of E1; trees cannot be fine-tuned, so "+ft" refits them on
               the source data plus the training people's camera reps

Conditions, leave one person out (the test person is never in training, fine-tuning or the
z-score statistics):
  E2a, the camera alone (same reps, same labels)
    S>S          trained on motion capture, tested on motion capture        sensor ceiling
    S>C          the SAME fitted models, tested on BlazePose                before fine-tuning
    S>C+ft       those models fine-tuned on the training people's BlazePose after fine-tuning
    C>C          trained on BlazePose only                                  camera-only reference
    C2>C2        as C>C with x, y only (2D ablation)
  E2b, the depth-sensor (Kinect) model moved to REHAB24-6
    K>K          UI-PRMD released folds (E1 protocol), same settings        reference
    K>S          trained on all UI-PRMD, tested on motion capture           new dataset, no camera
    K>C          the same models on BlazePose                               before fine-tuning
    K>C+ft       fine-tuned on the training people's BlazePose              after fine-tuning
    K>S+ft       fine-tuned on the training people's motion capture, tested on motion capture
    K>S>C+ft     ... then on their BlazePose, tested on BlazePose           the app's lunge recipe

Threshold 0.5 (AUROC is threshold-free). 5 seeds; every seed's predictions are kept and scores
are means over single models. Statistics in `summary` (rehab.transfer): person-resampled 95% CIs
of differences, Wilcoxon over the 20 person folds of the three exercises (Holm), and the share of
reps whose verdict is unchanged when only the input changes.

    python scripts/60_e2_transfer.py run --models small_trees,tcn --workers 10
    python scripts/60_e2_transfer.py summary
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from rehab.config import E3_HOLDOUT, FIG_DIR, RESULTS_DIR
from rehab.transfer import (E1_TCN_PREDICTIONS, E1_TREE_PREDICTIONS, agreement, compare, mean_over_seeds,
                            modal_settings, paired_rehab)

EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")
SEEDS = 5
SCRATCH_EPOCHS, PRETRAIN_EPOCHS, FT_EPOCHS = 60, 40, 30
OUT = RESULTS_DIR / "e2_final"
CONDITIONS = ("S>S", "S>C", "S>C+ft", "C>C", "C2>C2", "K>K", "K>S", "K>C", "K>C+ft", "K>S+ft", "K>S>C+ft")


def settings() -> dict:
    return {"tcn": modal_settings(E1_TCN_PREDICTIONS), "small_trees": modal_settings(E1_TREE_PREDICTIONS)}


class Fam:
    """fit / finetune / predict for one model family and input dimension."""

    def __init__(self, model: str, cfg: dict, dims: int = 3):
        self.model, self.cfg = model, cfg
        if model == "tcn":
            from rehab.train import TCNAdapter  # noqa: PLC0415

            self.ad = TCNAdapter(dims=dims, delta=True)
        else:
            from rehab.models.adapters import SmallTreeAdapter  # noqa: PLC0415

            self.ad = SmallTreeAdapter()

    def fit(self, x, y, seed, epochs=SCRATCH_EPOCHS):
        if self.model == "tcn":
            return ("tcn", self.ad.fit(x, y, self.cfg, seed, epochs=epochs))
        return ("trees", self.ad.fit(x, y, self.cfg, seed), x, y)

    def finetune(self, base, x, y, seed):
        """TCN: continue training (base z-score kept). Trees: refit on base data + new data."""
        if base[0] == "tcn":
            return ("tcn", self.ad.finetune(base[1], x, y, seed, epochs=FT_EPOCHS))
        xb, yb = np.concatenate([base[2], x]), np.concatenate([base[3], y])
        return ("trees", self.ad.fit(xb, yb, self.cfg, seed), xb, yb)

    def predict(self, f, x) -> np.ndarray:
        return np.asarray(self.ad.predict(f[1], x), float).reshape(-1)


def _tf_threads() -> None:
    import tensorflow as tf  # noqa: PLC0415

    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TF_THREADS", "1")))
    tf.config.threading.set_inter_op_parallelism_threads(1)


def job(a) -> None:
    """One (model, exercise, test person) of REHAB24-6, or one (model, exercise, UI-PRMD fold)."""
    model, ex, unit = a
    path = OUT / "partial" / f"{model}_{ex}_{unit.replace(':', '')}.csv"
    if path.exists():
        return
    if model == "tcn":
        _tf_threads()
    t0, rows = time.time(), []
    cfg = settings()[model][ex]

    def add(cond, p, y, person, rep_ids, seed, fold=-1):
        rows.extend({"model": model, "exercise": ex, "condition": cond, "person": q, "fold": fold, "seed": seed,
                     "rep_id": r, "y": int(t), "p": float(v)} for q, r, t, v in zip(person, rep_ids, y, p))

    from rehab.canonical import canonical_side  # noqa: PLC0415
    from rehab.dataset import uiprmd_features  # noqa: PLC0415

    u = uiprmd_features(ex, 3)
    ux = canonical_side(u.x, ex, 3)[..., :45].astype(np.float32)
    fam = Fam(model, cfg, 3)
    if unit.startswith("uiprmd:"):  # K>K on one released fold
        f = u.folds[int(unit.split(":")[1])]
        assert not set(u.subjects[f.train_idx]) & set(u.subjects[f.test_idx])
        for s in range(SEEDS):
            m = fam.fit(ux[f.train_idx], u.y[f.train_idx], s, PRETRAIN_EPOCHS)
            add("K>K", fam.predict(m, ux[f.test_idx]), u.y[f.test_idx], u.subjects[f.test_idx],
                u.rep_ids[f.test_idx], s, f.k)
    else:
        d = paired_rehab(ex)
        te, tr = d.subjects == unit, d.subjects != unit
        assert te.any() and unit not in set(d.subjects[tr].tolist()) and unit not in E3_HOLDOUT
        fam2 = Fam(model, cfg, 2)
        yt, yte, who, rid = d.y[tr], d.y[te], d.subjects[te], d.rep_ids[te]
        for s in range(SEEDS):
            ms = fam.fit(d.mocap[tr], yt, s)                                   # S
            add("S>S", fam.predict(ms, d.mocap[te]), yte, who, rid, s)
            add("S>C", fam.predict(ms, d.camera[te]), yte, who, rid, s)
            add("S>C+ft", fam.predict(fam.finetune(ms, d.camera[tr], yt, 100 + s), d.camera[te]), yte, who, rid, s)
            add("C>C", fam.predict(fam.fit(d.camera[tr], yt, s), d.camera[te]), yte, who, rid, s)
            add("C2>C2", fam2.predict(fam2.fit(d.camera2d[tr], yt, s), d.camera2d[te]), yte, who, rid, s)
            mk = fam.fit(ux, u.y, s, PRETRAIN_EPOCHS)                          # K, all UI-PRMD people
            add("K>S", fam.predict(mk, d.mocap[te]), yte, who, rid, s)
            add("K>C", fam.predict(mk, d.camera[te]), yte, who, rid, s)
            add("K>C+ft", fam.predict(fam.finetune(mk, d.camera[tr], yt, 100 + s), d.camera[te]), yte, who, rid, s)
            mks = fam.finetune(mk, d.mocap[tr], yt, 50 + s)
            add("K>S+ft", fam.predict(mks, d.mocap[te]), yte, who, rid, s)
            add("K>S>C+ft", fam.predict(fam.finetune(mks, d.camera[tr], yt, 100 + s), d.camera[te]), yte, who, rid, s)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[{model}/{ex}/{unit}] {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


def jobs(models) -> list[tuple]:
    from rehab.dataset import uiprmd_features  # noqa: PLC0415

    out = []
    for ex in EXERCISES:
        people = sorted(set(paired_rehab(ex).subjects.tolist()))
        n_folds = len(uiprmd_features(ex, 3).folds)
        for m in models:
            out += [(m, ex, p) for p in people] + [(m, ex, f"uiprmd:{k}") for k in range(n_folds)]
    return out


def run(args) -> None:
    (OUT / "partial").mkdir(parents=True, exist_ok=True)
    meta = {"settings": settings(), "seeds": SEEDS, "epochs": {"scratch": SCRATCH_EPOCHS, "uiprmd": PRETRAIN_EPOCHS,
                                                                "finetune": FT_EPOCHS},
            "holdout_never_loaded": list(E3_HOLDOUT),
            "pairing": {ex: paired_rehab(ex).counts for ex in EXERCISES}}
    (OUT / "design.json").write_text(json.dumps(meta, indent=1))
    todo = [j for j in jobs(args.models.split(",")) if not (OUT / "partial" / f"{j[0]}_{j[1]}_{j[2].replace(':', '')}.csv").exists()]
    todo.sort(key=lambda j: (j[0] != "tcn", j[2].startswith("uiprmd")))  # long jobs first
    print(f"{len(todo)} jobs", flush=True)
    if args.workers <= 1:
        for j in todo:
            job(j)
    else:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(job, todo):
                pass


# ----------------------------------------------------------------------------- summary

E2A_PAIRS = [
    ("camera loss before fine-tuning (S>S - S>C)", "S>S", "S>C"),
    ("camera loss after fine-tuning (S>S - S>C+ft)", "S>S", "S>C+ft"),
    ("gain from fine-tuning (S>C+ft - S>C)", "S>C+ft", "S>C"),
    ("fine-tuned vs camera only (S>C+ft - C>C)", "S>C+ft", "C>C"),
    ("camera loss, trained on each (S>S - C>C)", "S>S", "C>C"),
    ("3D vs 2D camera (C>C - C2>C2)", "C>C", "C2>C2"),
]
E2B_PAIRS = [
    ("camera loss of the Kinect model (K>S - K>C)", "K>S", "K>C"),
    ("gain from fine-tuning (K>C+ft - K>C)", "K>C+ft", "K>C"),
    ("gain from fine-tuning, two stages (K>S>C+ft - K>C)", "K>S>C+ft", "K>C"),
    ("camera loss after fine-tuning (K>S+ft - K>S>C+ft)", "K>S+ft", "K>S>C+ft"),
    ("pre-training on UI-PRMD vs camera only (K>C+ft - C>C)", "K>C+ft", "C>C"),
    ("pre-training on UI-PRMD vs motion capture (K>C+ft - S>C+ft)", "K>C+ft", "S>C+ft"),
]
AGREE = [("S>S", "S>C"), ("K>S", "K>C"), ("S>S", "S>C+ft"), ("K>S+ft", "K>S>C+ft")]


def load() -> pd.DataFrame:
    parts = sorted((OUT / "partial").glob("*.csv"))
    d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    d["person"] = d.person.astype(str)
    return d


def summary(args) -> None:
    d = load()
    d.to_csv(OUT / "predictions.csv.gz", index=False, compression="gzip")
    # 1. Per condition and exercise, and the mean over the three exercises.
    rows = []
    for (m, ex, c), g in d.groupby(["model", "exercise", "condition"]):
        rows.append({"model": m, "exercise": ex, "condition": c, **mean_over_seeds(g)})
    t = pd.DataFrame(rows)
    mean = t.groupby(["model", "condition"])[["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1",
                                              "auroc"]].mean().reset_index().assign(exercise="mean")
    t = pd.concat([t, mean], ignore_index=True)
    t.to_csv(OUT / "summary.csv", index=False)
    # 2. Differences with CIs and tests.
    rehab = d[d.condition != "K>K"]
    c1 = compare(rehab, E2A_PAIRS + E2B_PAIRS)
    c2 = compare(d, [("new dataset and labels, no camera (K>K - K>S)", "K>K", "K>S"),
                     ("new dataset, labels and camera (K>K - K>C)", "K>K", "K>C")], paired=False)
    cmp_ = pd.concat([c1, c2], ignore_index=True)
    per_ex = []
    for ex, g in rehab.groupby("exercise"):
        x = compare(g, E2A_PAIRS + E2B_PAIRS).assign(exercise=ex)
        per_ex.append(x.drop(columns=[c for c in ("p", "p_holm", "n_folds", "median_fold_diff") if c in x]))
    cmp_.to_csv(OUT / "comparisons.csv", index=False)
    pd.concat(per_ex, ignore_index=True).to_csv(OUT / "comparisons_per_exercise.csv", index=False)
    # 3. Label-free: same model, same reps, only the input changes.
    ag = []
    for (m, ex), g in rehab.groupby(["model", "exercise"]):
        for a, b in AGREE:
            ag.append({"model": m, "exercise": ex, "a": a, "b": b,
                       **agreement(g[g.condition == a], g[g.condition == b])})
    ag = pd.DataFrame(ag)
    ag.to_csv(OUT / "agreement.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.pivot_table(index=["model", "condition"], columns="exercise", values="accuracy").round(3))
    print(t.pivot_table(index=["model", "condition"], columns="exercise", values="auroc").round(3))
    print(cmp_.round(4).to_string(index=False))
    print(ag.round(3).to_string(index=False))
    figures(t, cmp_)


def figures(t: pd.DataFrame, cmp_: pd.DataFrame) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    (FIG_DIR / "e2_final").mkdir(parents=True, exist_ok=True)
    groups = {"e2a_camera": ["S>S", "S>C", "S>C+ft", "C>C"], "e2b_kinect": ["K>K", "K>S", "K>C", "K>C+ft", "K>S>C+ft"]}
    names = {"deep_squat": "Squat", "inline_lunge": "Lunge", "shoulder_abduction": "Abduction", "mean": "Mean"}
    for gname, conds in groups.items():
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
        plt.savefig(FIG_DIR / "e2_final" / f"{gname}.png", dpi=200)
        plt.savefig(FIG_DIR / "e2_final" / f"{gname}.pdf")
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
