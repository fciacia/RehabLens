"""E3, proposal Table 4: accuracy of the float versus the int8 model, on held-out people.

For each of the 23 released UI-PRMD folds, TCN v2 (the <80k-parameter TCN that the
TFLite path deploys) is refitted on the fold's training people with the config and
epoch count that the nested CV chose for that fold (results/e1/v2_tcn), converted to
float32 and full-integer int8 TFLite (rehab.export; int8 calibrated on training-fold
inputs only), and all three versions (Keras, float32, int8) are scored on the test
people at threshold 0.5.

Writes results/e3/int8_folds.csv (per fold), int8_predictions.csv (per rep) and
int8_summary.json (means and a Wilcoxon test of float32 vs int8 accuracy over folds).

    python scripts/36_int8_folds.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from rehab.canonical import canonical_side
from rehab.config import EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.evaluate import metrics

DELTA_FRAMES = 5


def main() -> None:
    import tensorflow as tf  # noqa: PLC0415

    from rehab.export import run_tflite, to_tflite_float, to_tflite_int8  # noqa: PLC0415
    from rehab.train import TCNAdapter, add_delta  # noqa: PLC0415

    chosen = pd.read_csv(RESULTS_DIR / "e1" / "v2_tcn" / "tcn_predictions.csv").drop_duplicates(["exercise", "fold"])
    out = RESULTS_DIR / "e3"
    out.mkdir(parents=True, exist_ok=True)
    fold_rows, rep_rows = [], []
    for ex in EXERCISES:
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, 3)
        for fold in fs.folds:
            c = chosen[(chosen.exercise == ex) & (chosen.fold == fold.k)].iloc[0]
            cfg, epochs = json.loads(c.config), int(c.epochs)
            tr, te = np.asarray(fold.train_idx), np.asarray(fold.test_idx)
            fit = TCNAdapter(dims=3, delta=True, grid_name="v2").fit(x[tr], fs.y[tr], cfg, 100, epochs=epochs)
            tcn = fit.model
            prep = lambda a: ((add_delta(a, DELTA_FRAMES) - tcn.mean) / tcn.std).astype(np.float32)  # noqa: E731
            fp32 = to_tflite_float(tcn.model)
            int8 = to_tflite_int8(tcn.model, list(prep(x[tr])))
            p = {"keras": tcn.predict(x[te]), "fp32": run_tflite(fp32, prep(x[te])),
                 "int8": run_tflite(int8, prep(x[te]))}
            y = fs.y[te]
            row = {"exercise": ex, "fold": fold.k, "n": len(te), "epochs": epochs, "config": json.dumps(cfg),
                   "kb_fp32": round(len(fp32) / 1024, 1), "kb_int8": round(len(int8) / 1024, 1),
                   "max_abs_fp32_vs_int8": float(np.abs(p["fp32"] - p["int8"]).max()),
                   "flips_fp32_vs_int8": int(((p["fp32"] >= 0.5) != (p["int8"] >= 0.5)).sum())}
            for k, v in p.items():
                m = metrics(y, v, 0.5)
                row[f"acc_{k}"], row[f"sens_{k}"] = m["accuracy"], m["sensitivity"]
            fold_rows.append(row)
            rep_rows += [{"exercise": ex, "fold": fold.k, "rep_id": fs.rep_ids[i], "subject": fs.subjects[i],
                          "y": int(fs.y[i]), **{f"p_{k}": float(v[j]) for k, v in p.items()}}
                         for j, i in enumerate(te)]
            print(ex, fold.k, {k: round(row[f"acc_{k}"], 3) for k in p}, "flips", row["flips_fp32_vs_int8"],
                  flush=True)
            tf.keras.backend.clear_session()
    df = pd.DataFrame(fold_rows)
    df.to_csv(out / "int8_folds.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(out / "int8_predictions.csv", index=False)
    per_ex = df.groupby("exercise")[["acc_keras", "acc_fp32", "acc_int8"]].mean()
    d = df.acc_fp32 - df.acc_int8
    summary = {
        "folds": len(df),
        "acc_mean_of_exercises": per_ex.mean().round(4).to_dict(),
        "acc_by_exercise": per_ex.round(4).to_dict(orient="index"),
        "sens_mean_of_folds": df[["sens_keras", "sens_fp32", "sens_int8"]].mean().round(4).to_dict(),
        "reps_flipped_fp32_vs_int8": int(df.flips_fp32_vs_int8.sum()), "reps": int(df.n.sum()),
        "max_abs_fp32_vs_int8": float(df.max_abs_fp32_vs_int8.max()),
        "wilcoxon_fp32_vs_int8_acc_p": None if (d == 0).all() else float(wilcoxon(df.acc_fp32, df.acc_int8).pvalue),
        "kb_fp32": float(df.kb_fp32.iloc[0]), "kb_int8": float(df.kb_int8.iloc[0]),
    }
    (out / "int8_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
