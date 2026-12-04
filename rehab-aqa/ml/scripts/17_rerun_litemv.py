"""E1 item 1.2: re-run the published deep models (LITEMV, MotionGRU, ST-GCN) with the
authors' code on the released UI-PRMD folds.

The proposal's main measure (Table 2, last row) is sensitivity against a *re-run* of
LITEMV, since the DeepRehabPile release publishes accuracy only; MotionGRU (the
benchmark's "GRU") and ST-GCN are re-run as further reference points (proposal V-D iii).
This driver uses the authors' data loader, classifiers and the hyper-parameters of
their config_hydra.yaml unchanged (5 runs x 1500 epochs, batch 64), and averages the
runs' class probabilities as their runner does. Unlike the runner, it also saves
P(incorrect) per test repetition, in this project's prediction format, so these
models are scored by the same code as every other model.

Writes results/e1/<model>_rerun/<model>_predictions.csv (one block per finished fold;
finished folds are skipped on restart).

    python scripts/17_rerun_litemv.py [--model LITEMV|GRU|STGCN] [--folds DS:0,IL:3] [--runs 5] [--epochs 1500]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deeprehabpile"))

from deep_rehab_pile.classifiers import GRU_CLASSIFIER, LITE_MV_CLASSIFIER, STGCN_CLASSIFIER  # noqa: E402
from deep_rehab_pile.utils import load_classification_data  # noqa: E402

CODES = {"DS": ("deep_squat", 5), "IL": ("inline_lunge", 6), "STS": ("sit_to_stand", 5),
         "SSA": ("shoulder_abduction", 7)}

# config_hydra.yaml estimator_params, unchanged. name = this project's model name.
MODELS = {
    "LITEMV": ("litemv", LITE_MV_CLASSIFIER,
               dict(n_filters=32, kernel_size=40, strides=1, activation="relu")),
    "GRU": ("motiongru", GRU_CLASSIFIER, dict(activation="tanh", hidden_units_gru=128, hidden_units_fc=30)),
    "STGCN": ("stgcn", STGCN_CLASSIFIER,
              dict(n_temporal_convolution_layers=3, n_temporal_filters=64, temporal_kernel_size=None,
                   n_bottleneck_filters=64, activation="relu", dropout_rate=0.25, n_lstm_layers=4,
                   n_lstm_units=None)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "drp_view"))
    ap.add_argument("--model", default="LITEMV", choices=list(MODELS))
    ap.add_argument("--out", default="", help="default results/e1/<model>_rerun")
    ap.add_argument("--folds", default="", help="comma list CODE:fold; default all 23")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500)
    args = ap.parse_args()
    name, cls, params = MODELS[args.model]
    out = Path(args.out or ROOT / "results" / "e1" / f"{name}_rerun")
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"{name}_predictions.csv"
    done = set()
    if pred_path.exists():
        d = pd.read_csv(pred_path)
        done = set(zip(d.exercise, d.fold))
    jobs = ([(c.split(":")[0], int(c.split(":")[1])) for c in args.folds.split(",")] if args.folds
            else [(code, k) for code, (_, n) in CODES.items() for k in range(n)])
    for code, fold in jobs:
        ex = CODES[code][0]
        if (ex, fold) in done:
            continue
        xtr, ytr, xte, yte, info = load_classification_data(
            dataset_name=f"UIPRMD_clf_bn_{code}", root_path=str(Path(args.data) / "classification"),
            fold_number=fold)
        n_dim = info.get("dim", info.get("n_dim"))
        probs = []
        t0 = time.time()
        for run in range(args.runs):
            run_dir = out / "models" / code / f"fold{fold}" / f"run{run}"
            run_dir.mkdir(parents=True, exist_ok=True)
            extra = {"kinematic_tree": info["kinematic_tree"]} if args.model == "STGCN" else {}
            clf = cls(output_dir=str(run_dir) + "/", best_file_name="best_model", init_file_name="init_model",
                      length_TS=info["length_TS"], n_joints=info["n_joints"], n_dim=n_dim, epochs=args.epochs,
                      batch_size=64, **extra, **params)
            clf.fit(X=xtr, y=ytr)
            probs.append(clf.predict_proba(X=xte))
        p = np.mean(probs, axis=0)
        classes = np.unique(np.concatenate([ytr, yte]))
        p1 = p[:, list(classes).index(1)] if 1 in classes else p[:, 1]
        acc = float(np.mean((p1 >= 0.5) == (yte == 1)))
        rows = pd.DataFrame({"model": f"{name}_rerun", "exercise": ex, "fold": fold,
                             "rep_id": [f"uiprmd/{code}/fold{fold}/{i:03d}" for i in range(len(yte))],
                             "y": yte.astype(int), "p": p1, "threshold": 0.5})
        rows.to_csv(pred_path, mode="a", header=not pred_path.exists(), index=False)
        print(f"{code} fold {fold}: accuracy {acc:.3f} ({args.runs} runs, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
