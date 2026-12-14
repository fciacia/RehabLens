"""E1: UI-PRMD cross-subject evaluation on the 23 released folds.

Examples:
    python scripts/10_run_e1.py --models rules,random_forest            # fast baselines
    python scripts/10_run_e1.py --models tcn --small                     # smoke run
    python scripts/10_run_e1.py --models tcn                             # full nested CV (hours)
    python scripts/10_run_e1.py --models tcn --dims 2 --tag ablation_2d  # 2D ablation
    python scripts/10_run_e1.py --models tcn --features angles --tag ablation_angles
    python scripts/10_run_e1.py --models feature_trees --canonical --select auroc --tag v2   # E1 v2
    python scripts/10_run_e1.py --models small_trees --canonical --select accuracy --features angles --tag abl_angles
    python scripts/10_run_e1.py --models small_trees --canonical --select accuracy --force-extra toes --tag abl_toes

Writes ``results/e1/<tag>/<model>_predictions.csv`` (one row per test rep).
Summarise with ``scripts/11_summarise_e1.py``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side, needs_mirror
from rehab.config import EXERCISES, RESULTS_DIR
from rehab.dataset import select_channels, uiprmd_features
from rehab.models.adapters import FeatureTreeAdapter, RFAdapter, RulesAdapter, SmallTreeAdapter
from rehab.nested_cv import run_outer_fold


def make_adapter(name: str, dims: int, args):
    if name == "rules":
        return RulesAdapter()
    if name == "random_forest":
        return RFAdapter()
    if name == "feature_trees":
        if args.extra:
            return FeatureTreeAdapter(feature_sets=("stats", "delta"), extras=("none", "head", "head+toes"))
        return FeatureTreeAdapter()
    if name == "small_trees":
        return SmallTreeAdapter(extras=(args.force_extra,)) if args.force_extra else SmallTreeAdapter()
    if name == "tcn":
        from rehab.train import TCNAdapter  # noqa: PLC0415  (imports TensorFlow)

        return TCNAdapter(dims=dims, max_epochs=args.max_epochs, patience=args.patience,
                          augment=args.features == "both", delta=args.delta, grid_name=args.tcn_grid)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="rules,random_forest,tcn")
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--dims", type=int, default=3)
    ap.add_argument("--features", default="both", choices=["both", "positions", "angles"])
    ap.add_argument("--small", action="store_true", help="tiny grid for smoke tests")
    ap.add_argument("--inner-k", type=int, default=3, help="inner CV folds (0 = leave one person out)")
    ap.add_argument("--seeds", type=int, default=2, help="seeds for the final refit (and inner CV)")
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--folds", default="", help="comma list of outer folds to run (default all)")
    ap.add_argument("--canonical", action="store_true", help="mirror reps to the canonical working side")
    ap.add_argument("--select", default="f2", choices=["f2", "auroc", "accuracy"],
                    help="inner-CV criterion for choosing the config")
    ap.add_argument("--extra", action="store_true",
                    help="feature_trees: append head and toe landmarks; nested CV chooses whether to use them")
    ap.add_argument("--force-extra", default="", choices=["", "head", "toes", "head+toes"],
                    help="small_trees: always use these extra landmarks (feet ablation)")
    ap.add_argument("--delta", action="store_true", help="TCN: append start-relative channels")
    ap.add_argument("--tcn-grid", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    out_dir = RESULTS_DIR / "e1" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir = out_dir / "partial"
    part_dir.mkdir(exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    only_folds = {int(f) for f in args.folds.split(",") if f}

    for model_name in args.models.split(","):
        rows = []
        t0 = time.time()
        for ex in args.exercises.split(","):
            fs = uiprmd_features(ex, args.dims)
            raw = canonical_side(fs.x, ex, fs.dims) if args.canonical else fs.x
            x = select_channels(raw, fs.dims, args.features)
            if args.extra or args.force_extra:
                from rehab.extra_joints import mirror_extra, uiprmd_extra  # noqa: PLC0415

                e = uiprmd_extra(ex)
                if args.canonical:
                    m = needs_mirror(fs.x, ex, fs.dims)
                    e[m] = mirror_extra(e[m])
                x = np.concatenate([x, e], -1)
            adapter = make_adapter(model_name, fs.dims, args)
            print(f"[{model_name}] {ex}: x={x.shape}")
            for fold in fs.folds:
                if only_folds and fold.k not in only_folds:
                    continue
                # One file per finished fold, so a crashed run resumes where it stopped.
                part = part_dir / f"{model_name}_{ex}_fold{fold.k}.csv"
                if part.exists():
                    print(f"  fold {fold.k}: resumed from {part.name}")
                    rows.extend(pd.read_csv(part).to_dict("records"))
                    continue
                r = run_outer_fold(adapter, x, fs.y, fs.subjects, fold, small=args.small, n_seeds=args.seeds, inner_k=args.inner_k,
                                   select=args.select)
                fold_rows = [{
                    "model": model_name, "exercise": ex, "fold": r.fold, "rep_id": fs.rep_ids[i],
                    "subject": fs.subjects[i], "y": int(fs.y[i]), "p": float(p),
                    "threshold": r.threshold, "config": json.dumps(r.config), "epochs": r.epochs,
                    "inner_score": r.inner_score, "select": args.select,
                } for i, p in zip(r.test_idx, r.p_test)]
                pd.DataFrame(fold_rows).to_csv(part, index=False)
                rows.extend(fold_rows)
        df = pd.DataFrame(rows)
        path = out_dir / f"{model_name}_predictions.csv"
        df.to_csv(path, index=False)
        print(f"[{model_name}] wrote {path} ({len(df)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
