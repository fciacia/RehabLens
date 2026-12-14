"""Phase 2: choose the model for the phone on camera data, nested leave-one-person-out.

For each exercise and model family (size-capped trees, TCN) every development person is
scored once by a model selected and trained on the others (rehab.camera_select). The E3
hold-out people are never loaded. Then the same selection on all development people gives
the recipe, settings and threshold to ship.

    python scripts/50_camera_select.py run --family trees --workers 6
    python scripts/50_camera_select.py run --family tcn --workers 6     # hours
    python scripts/50_camera_select.py seeds --family shipped,trees,tcn --workers 6
    python scripts/50_camera_select.py summary

`run` averages --final-seeds models per test person, but the app ships one model (five
TCNs would break the 80,000-parameter budget). `seeds` refits each fold's chosen model and
keeps every seed's predictions, so `summary` reports and decides on the average score of a
*single* model. (Added on 14 Dec 2026 before any TCN result was seen.)

One JSON per finished job in results/camera_select/partial/, so a stopped run resumes.
Summary rules, fixed before any run (plan of 14 Dec 2026):
  * family = higher nested balanced accuracy at 0.5, ties by AUROC;
  * it replaces the shipped model only if its balanced accuracy is higher;
  * the tuned (sensitivity-favouring) threshold is used unless it costs more than 2 points
    of accuracy against 0.5.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

from rehab.camera_select import TCNFamily, TreeFamily, fit_predict, load_camera_data, select
from rehab.config import E3_HOLDOUT, RESULTS_DIR
from rehab.evaluate import metrics, subject_bootstrap_ci

EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")
OUT = RESULTS_DIR / "camera_select"
# The models shipped on 6 Dec 2026 (assets/models/preprocess_spec.json `trees` blocks).
SHIPPED = {
    "deep_squat": ({"views": "app", "source": "camera"}, {"features": "stats", "model": "et_s", "extra": "none"}),
    "inline_lunge": ({"views": "app", "source": "ui+camera"}, {"features": "delta", "model": "rf_s", "extra": "none"}),
    "shoulder_abduction": ({"views": "app", "source": "camera"},
                           {"features": "stats", "model": "et_s", "extra": "none"}),
}
MAX_ACC_COST = 0.02


def job(a) -> None:
    family, ex, person, seeds, final_seeds = a
    path = OUT / "partial" / f"{family}_{ex}_{person}.json"
    if path.exists():
        return
    if family == "tcn":
        import tensorflow as tf  # noqa: PLC0415

        tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TF_THREADS", "2")))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    t0 = time.time()
    d = load_camera_data(ex, E3_HOLDOUT)
    people = sorted(set(d.app.s.tolist()))
    assert not set(people) & set(E3_HOLDOUT)
    fam = TCNFamily() if family == "tcn" else TreeFamily()
    tr = [q for q in people if q != person]  # person == "final": everyone
    tag = f"[{family}/{ex}/{person}]"
    if family == "shipped":
        recipe, cfg = SHIPPED[ex]
        res = {"recipe": recipe, "config": cfg, "threshold": 0.5, "inner": None}
    else:
        c = select(fam, d, tr, seeds=seeds, log=lambda m: print(tag, m, flush=True))
        res = {"recipe": c.recipe, "config": c.cfg, "threshold": c.threshold, "inner": c.inner}
    if person != "final":
        te = d.app.of([person])
        res["y"] = te.y.astype(int).tolist()
        res["p"] = fit_predict(fam, d, tr, res["recipe"], res["config"], te.x, final_seeds).astype(float).tolist()
    res["seconds"] = round(time.time() - t0)
    path.write_text(json.dumps(res))
    print(tag, "done", {k: v for k, v in res.items() if k not in ("y", "p")}, flush=True)


def run(args) -> None:
    (OUT / "partial").mkdir(parents=True, exist_ok=True)
    jobs = []
    for ex in args.exercises.split(","):
        people = sorted(set(load_camera_data(ex, E3_HOLDOUT).app.s.tolist()))  # also fills the feature cache
        for fam in args.family.split(","):
            ends = people if fam == "shipped" else people + ["final"]
            jobs += [(fam, ex, q, args.seeds, args.final_seeds) for q in ends]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(job, jobs):
            pass


def seeds_job(a) -> None:
    family, ex, person, n = a
    path = OUT / "partial" / f"{family}_{ex}_{person}.json"
    res = json.loads(path.read_text())
    if len(res.get("p_seeds", [])) >= n:
        return
    if family == "tcn":
        import tensorflow as tf  # noqa: PLC0415

        tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TF_THREADS", "2")))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    d = load_camera_data(ex, E3_HOLDOUT)
    fam = TCNFamily() if family == "tcn" else TreeFamily()
    tr = [q for q in sorted(set(d.app.s.tolist())) if q != person]
    te = d.app.of([person])
    assert te.y.astype(int).tolist() == res["y"]
    res["p_seeds"] = [fam.predict(fam.fit(d, tr, res["recipe"], res["config"], s), te.x).astype(float).tolist()
                      for s in range(n)]
    path.write_text(json.dumps(res))
    print(f"[seeds {family}/{ex}/{person}] done", flush=True)


def seeds(args) -> None:
    jobs = [(f, ex, p.stem[len(f"{f}_{ex}_"):], args.final_seeds) for f in args.family.split(",")
            for ex in args.exercises.split(",") for p in sorted((OUT / "partial").glob(f"{f}_{ex}_*.json"))
            if not p.stem.endswith("_final")]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(seeds_job, jobs):
            pass


def load(family: str, ex: str) -> pd.DataFrame:
    rows = []
    for f in sorted((OUT / "partial").glob(f"{family}_{ex}_*.json")):
        person = f.stem[len(f"{family}_{ex}_"):]
        r = json.loads(f.read_text())
        if person != "final":
            seeds_p = list(zip(*r.get("p_seeds", [])))
            rows += [{"family": family, "exercise": ex, "subject": person, "y": y, "p": p, "threshold": r["threshold"],
                      "inner": (r["inner"] or [np.nan])[0],
                      **({f"p{k}": v for k, v in enumerate(seeds_p[i])} if seeds_p else {})}
                     for i, (y, p) in enumerate(zip(r["y"], r["p"]))]
    return pd.DataFrame(rows)


def summary() -> None:
    rows, preds, choice = [], [], {}
    for ex in EXERCISES:
        res = {}
        for fam in ("shipped", "trees", "tcn"):
            g = load(fam, ex)
            if g.empty:
                continue
            preds.append(g)
            for name, thr in (("0.5", np.full(len(g), 0.5)), ("tuned", g.threshold.values)):
                if fam == "shipped" and name == "tuned":
                    continue
                cols = [c for c in g.columns if c[0] == "p" and c[1:].isdigit()]
                if not cols:
                    raise SystemExit(f"{fam}/{ex}: run the `seeds` command first")
                each = []
                for c in cols:  # one shippable model per seed
                    q = metrics(g.y.values, (g[c].values >= thr).astype(float), 0.5)
                    q["auroc"] = metrics(g.y.values, g[c].values)["auroc"]
                    each.append(q)
                keys = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "auroc")
                m = {k: float(np.mean([q[k] for q in each])) for k in keys}
                m["acc_seed_min"], m["acc_seed_max"] = (f(q["accuracy"] for q in each) for f in (min, max))
                m["ens_acc"] = metrics(g.y.values, (g.p.values >= thr).astype(float), 0.5)["accuracy"]
                # 95% CIs over people, averaged over the single models
                cis = np.mean([[subject_bootstrap_ci(g.y, g[c], thr, g.subject, k) for k in keys[:2]]
                               for c in cols], 0)
                ci, bci = cis
                res[fam, name] = m
                rows.append({"exercise": ex, "family": fam, "threshold": name, "n": len(g),
                             "people": g.subject.nunique(),
                             **{k: round(m[k], 4) for k in ("accuracy", "balanced_accuracy", "sensitivity",
                                                            "specificity", "auroc", "acc_seed_min",
                                                            "acc_seed_max", "ens_acc")},
                             "acc_ci_lo": round(ci[0], 3), "acc_ci_hi": round(ci[1], 3),
                             "bal_ci_lo": round(bci[0], 3), "bal_ci_hi": round(bci[1], 3)})
        fams = [f for f in ("trees", "tcn") if (f, "0.5") in res]
        if len(fams) < 2 or ("shipped", "0.5") not in res:
            print(f"{ex}: incomplete, no choice yet")
            continue
        best = max(fams, key=lambda f: (round(res[f, "0.5"]["balanced_accuracy"], 6), res[f, "0.5"]["auroc"]))
        fin = json.loads((OUT / "partial" / f"{best}_{ex}_final.json").read_text())
        better = res[best, "0.5"]["balanced_accuracy"] > res["shipped", "0.5"]["balanced_accuracy"]
        tuned_ok = res[best, "0.5"]["accuracy"] - res[best, "tuned"]["accuracy"] <= MAX_ACC_COST
        choice[ex] = {"replace_shipped": bool(better), "family": best, "recipe": fin["recipe"],
                      "config": fin["config"], "threshold": fin["threshold"] if tuned_ok else 0.5,
                      "threshold_source": "nested CV (F2, specificity >= 0.5)" if tuned_ok else
                      "0.5: the tuned threshold cost more than 2 points of accuracy"}
    OUT.mkdir(parents=True, exist_ok=True)
    if preds:
        pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary.csv", index=False)
    (OUT / "choice.json").write_text(json.dumps(choice, indent=1))
    print(t.to_string(index=False))
    print(json.dumps(choice, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "seeds", "summary"])
    ap.add_argument("--family", default="shipped,trees")
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--seeds", type=int, default=2, help="seeds inside the selection")
    ap.add_argument("--final-seeds", type=int, default=5, help="seeds averaged for the test person")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"run": lambda: run(args), "seeds": lambda: seeds(args), "summary": summary}[args.command]()


if __name__ == "__main__":
    main()
