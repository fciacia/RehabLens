"""M3: E1 nested CV of the distilled TCN (teacher = v3 feature trees, student = TCN v2).

For each outer fold the teacher config is the one v3's nested CV chose for that fold
(results/e1/v3_accuracy), i.e. chosen on that fold's training people only. Inside the
fold, nested CV picks the student config (width, alpha) by inner accuracy, as v3 did.

    python scripts/16_run_distill.py --exercises deep_squat --tag v4_distill
    python scripts/11_summarise_e1.py ...   (same CSV format as 10_run_e1.py)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side, needs_mirror
from rehab.config import EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.extra_joints import mirror_extra, uiprmd_extra
from rehab.nested_cv import run_outer_fold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--teacher-tag", default="v3_accuracy")
    ap.add_argument("--tag", default="v4_distill")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--folds", default="")
    ap.add_argument("--small", action="store_true")
    args = ap.parse_args()

    import tensorflow as tf  # noqa: PLC0415

    n = int(os.environ.get("TF_THREADS", "3"))
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from rehab.distill import DistillTCNAdapter  # noqa: PLC0415

    out = RESULTS_DIR / "e1" / args.tag
    (out / "partial").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    teacher = pd.read_csv(RESULTS_DIR / "e1" / args.teacher_tag / "feature_trees_predictions.csv")
    only = {int(f) for f in args.folds.split(",") if f}

    for ex in args.exercises.split(","):
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, fs.dims)
        e = uiprmd_extra(ex)
        m = needs_mirror(fs.x, ex, fs.dims)
        e[m] = mirror_extra(e[m])
        x = np.concatenate([x, e], -1)
        tcfg = teacher[teacher.exercise == ex].drop_duplicates("fold").set_index("fold").config.to_dict()
        rows = []
        for fold in fs.folds:
            if only and fold.k not in only:
                continue
            part = out / "partial" / f"tcn_distill_{ex}_fold{fold.k}.csv"
            if part.exists():
                rows.extend(pd.read_csv(part).to_dict("records"))
                continue
            t0 = time.time()
            adapter = DistillTCNAdapter(json.loads(tcfg[fold.k]))
            r = run_outer_fold(adapter, x, fs.y, fs.subjects, fold, small=args.small, n_seeds=args.seeds,
                               select="accuracy")
            fr = [{"model": "tcn_distill", "exercise": ex, "fold": r.fold, "rep_id": fs.rep_ids[i],
                   "subject": fs.subjects[i], "y": int(fs.y[i]), "p": float(p), "threshold": r.threshold,
                   "config": json.dumps(r.config), "teacher_config": tcfg[fold.k], "epochs": r.epochs,
                   "inner_score": r.inner_score, "select": "accuracy"} for i, p in zip(r.test_idx, r.p_test)]
            pd.DataFrame(fr).to_csv(part, index=False)
            rows.extend(fr)
            acc = np.mean([(row["p"] >= 0.5) == row["y"] for row in fr])
            print(f"[{ex}] fold {fold.k}: acc@0.5={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if not only:
            pd.DataFrame(rows).to_csv(out / f"tcn_distill_{ex}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
