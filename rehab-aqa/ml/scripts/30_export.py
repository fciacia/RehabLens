"""Export the phone models: one TFLite model per exercise, plus the spec model block.

M1 placeholder: TCN v2 (canonical side + delta channels, <80k params) trained on
all UI-PRMD people of each exercise. The config is the one the nested CV chose
most often (results/e1/v2_tcn), and the epoch count is the median of the per-fold
refit epochs. It will be replaced by the distilled model (M3) through the same
path: only the .tflite files and the spec's model block change.

    python scripts/30_export.py --variant tcn_v2_placeholder

Writes:
  assets/models/aqa_<exercise>_{fp32,int8}.tflite
  assets/models/preprocess_spec.json        (adds exercises.<ex>.model)
  test/fixtures/model_input/<exercise>.json (Dart parity for the model-input steps)
  ml/results/export/<variant>/report.csv    (fp32 vs int8, sizes, params)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side, needs_mirror
from rehab.config import APP_MODELS_DIR, APP_ROOT, EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.spec import build_spec, load_spec, save_spec

FIXTURE_DIR = APP_ROOT / "test" / "fixtures" / "model_input"
DELTA_FRAMES = 5


def chosen_config(ex: str, tag: str) -> tuple[dict, int]:
    p = pd.read_csv(RESULTS_DIR / "e1" / tag / "tcn_predictions.csv")
    p = p[p.exercise == ex].drop_duplicates("fold")
    cfg = Counter(p.config).most_common(1)[0][0]
    return json.loads(cfg), int(np.median(p.epochs))


def main() -> None:
    import tensorflow as tf  # noqa: PLC0415

    from rehab.export import op_names, run_tflite, to_tflite_float, to_tflite_int8  # noqa: PLC0415
    from rehab.models.tcn import trainable_params  # noqa: PLC0415
    from rehab.train import TCNAdapter, add_delta  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="tcn_v2_placeholder")
    ap.add_argument("--from-tag", default="v2_tcn", help="nested-CV run whose chosen configs to reuse")
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = RESULTS_DIR / "export" / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = APP_MODELS_DIR / "preprocess_spec.json"
    spec = load_spec(spec_path) if spec_path.exists() else build_spec()

    rows = []
    for ex in args.exercises.split(","):
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, 3)
        cfg, epochs = chosen_config(ex, args.from_tag)
        adapter = TCNAdapter(dims=3, delta=True, grid_name="v2")
        fit = adapter.fit(x, fs.y, cfg, args.seed, epochs=epochs)
        tcn = fit.model
        xin = ((add_delta(x, DELTA_FRAMES) - tcn.mean) / tcn.std).astype(np.float32)

        fp32 = to_tflite_float(tcn.model)
        int8 = to_tflite_int8(tcn.model, list(xin[:300]))
        p_keras = tcn.predict(x)
        p_fp32 = run_tflite(fp32, xin)
        p_int8 = run_tflite(int8, xin)
        for kind, blob in (("fp32", fp32), ("int8", int8)):
            (APP_MODELS_DIR / f"aqa_{ex}_{kind}.tflite").write_bytes(blob)

        spec["exercises"].setdefault(ex, {})
        spec["exercises"][ex]["threshold"] = 0.5
        spec["exercises"][ex]["model"] = {
            "variant": args.variant,
            "file_int8": f"assets/models/aqa_{ex}_int8.tflite",
            "file_fp32": f"assets/models/aqa_{ex}_fp32.tflite",
            "canonical_side": ex in ("inline_lunge", "shoulder_abduction"),
            "delta_frames": DELTA_FRAMES,
            "channels": int(xin.shape[-1]),
            "zscore": {"mean": tcn.mean.astype(float).tolist(), "std": tcn.std.astype(float).tolist()},
            "config": cfg,
            "epochs": epochs,
            "trained_on": "UI-PRMD Kinect, all people",
        }

        # Fixture: one rep per side (a mirrored one where the exercise has any).
        m = needs_mirror(fs.x, ex, 3)
        picks = [int(np.flatnonzero(~m)[0])] + ([int(np.flatnonzero(m)[0])] if m.any() else [])
        cases = [{
            "rep_id": str(fs.rep_ids[i]),
            "raw": fs.x[i].astype(float).round(7).tolist(),
            "mirrored": bool(m[i]),
            "expected_input": xin[i].astype(float).round(7).tolist(),
            "p_fp32": float(p_fp32[i]),
            "p_int8": float(p_int8[i]),
        } for i in picks]
        (FIXTURE_DIR / f"{ex}.json").write_text(json.dumps({"exercise": ex, "cases": cases}))

        acc = lambda p: float(((p >= 0.5) == fs.y).mean())  # noqa: E731  (training-set fit check only)
        rows.append({
            "exercise": ex, "config": json.dumps(cfg), "epochs": epochs,
            "params": trainable_params(tcn.model),
            "kb_fp32": round(len(fp32) / 1024, 1), "kb_int8": round(len(int8) / 1024, 1),
            "max_abs_keras_vs_fp32": float(np.abs(p_keras - p_fp32).max()),
            "max_abs_fp32_vs_int8": float(np.abs(p_fp32 - p_int8).max()),
            "train_acc_fp32": acc(p_fp32), "train_acc_int8": acc(p_int8),
            "int8_ops": ",".join(op_names(int8)),
        })
        print(rows[-1], flush=True)
        tf.keras.backend.clear_session()

    save_spec(spec, spec_path)
    pd.DataFrame(rows).to_csv(out_dir / "report.csv", index=False)
    print("wrote", spec_path, "and", out_dir / "report.csv")


if __name__ == "__main__":
    main()
