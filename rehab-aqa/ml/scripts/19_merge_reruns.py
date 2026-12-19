"""Merge the published-model re-runs (scripts/17_rerun_litemv.py) into an E1 comparison.

The re-run driver numbers test reps by their position in DeepRehabPile's fold files.
rehab.io_uiprmd reads the same files in the same order, so position i of fold k is
``fold.test_idx[i]``; this script attaches the rep id and person (needed for the
person-level bootstrap) and checks that every label matches.

    python scripts/19_merge_reruns.py --tag final_compare [--models litemv,motiongru,stgcn]
    python scripts/19_merge_reruns.py --tag final_compare --models stgcn --source stgcn_rerun5 --label stgcn_rerun5

Writes results/e1/<tag>/<label>_predictions.csv (label default <model>_rerun) for each model
whose 23 folds are all present (from <source>/*/ worker folders or <source>/ itself; source
default <model>_rerun). The ST-GCN re-run with the authors' 5 runs per fold (16 Dec 2026)
went to its own folder, stgcn_rerun5, so the first 1-run result stays.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from rehab.config import EXERCISES, RESULTS_DIR
from rehab.io_uiprmd import load_uiprmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final_compare")
    ap.add_argument("--models", default="litemv,motiongru,stgcn")
    ap.add_argument("--source", default="", help="results/e1 folder of the re-run (one model only)")
    ap.add_argument("--label", default="", help="model name in the merged file (one model only)")
    args = ap.parse_args()
    if (args.source or args.label) and "," in args.models:
        ap.error("--source / --label need a single model")
    sets = {ex: load_uiprmd(ex, verify=False) for ex in EXERCISES}
    n_folds = sum(len(s.folds) for s in sets.values())
    for name in args.models.split(","):
        label = args.label or f"{name}_rerun"
        base = RESULTS_DIR / "e1" / (args.source or f"{name}_rerun")
        files = sorted(base.glob(f"*/{name}_predictions.csv")) + sorted(base.glob(f"{name}_predictions.csv"))
        if not files:
            print(f"{name}: no predictions yet")
            continue
        df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["exercise", "fold", "rep_id"])
        have = set(zip(df.exercise, df.fold))
        if len(have) < n_folds:
            print(f"{name}: {len(have)} of {n_folds} folds done; not merged")
            continue
        out = []
        for (ex, k), g in df.groupby(["exercise", "fold"]):
            s = sets[ex]
            fold = next(f for f in s.folds if f.k == k)
            pos = g.rep_id.str.rsplit("/", n=1).str[-1].astype(int).to_numpy()
            assert len(pos) == len(fold.test_idx), f"{name} {ex} fold {k}: {len(pos)} vs {len(fold.test_idx)} reps"
            idx = np.asarray(fold.test_idx)[pos]
            reps = [s.reps[i] for i in idx]
            y = np.array([r.label for r in reps])
            assert (y == g.y.to_numpy()).all(), f"{name} {ex} fold {k}: labels differ, order mismatch"
            g = g.copy()
            g["model"] = label
            g["rep_id"] = [r.rep_id for r in reps]
            g["subject"] = [r.subject for r in reps]
            out.append(g)
        res = pd.concat(out)
        dst = RESULTS_DIR / "e1" / args.tag / f"{label}_predictions.csv"
        res.to_csv(dst, index=False)
        print(f"{name}: wrote {dst} ({len(res)} reps)")


if __name__ == "__main__":
    main()
