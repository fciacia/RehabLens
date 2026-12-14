"""Phase 3: fit and export the phone models chosen on camera data (50_camera_select.py).

For squat, lunge and abduction:
  * the camera-trained TCN is always exported (float32 + int8), so the proposed model can be
    timed and tested on the phone, replacing the Kinect-only placeholder;
  * the trees are refitted only where choice.json replaces the shipped model with trees;
  * `deploy` and `threshold` follow choice.json. Where the shipped model was not beaten, it
    stays, at its default threshold of 0.5.
All fits use every development person and seed 0 (fixed beforehand); the E3 hold-out people
are never loaded. Sit-to-stand is not touched here.

    python scripts/52_export_camera.py --out <app root>      # then 35_tree_fixtures.py --out <app root>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rehab.camera_select import TCNFamily, TreeFamily, camera_train, load_camera_data
from rehab.canonical import canonical_side, needs_mirror
from rehab.config import E3_HOLDOUT, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.models.adapters import tree_nodes
from rehab.train import add_delta

EXERCISES = ("deep_squat", "inline_lunge", "shoulder_abduction")
SEL = RESULTS_DIR / "camera_select"


def tree_json(model, variant: str, features: str) -> dict:
    """The app's tree format (lib/core/aqa/tree_model.dart), as 42_final_model_e3.py."""
    trees = []
    for est in model.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        trees.append({"feature": t.feature.tolist(), "threshold": [float(q) for q in t.threshold],
                      "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                      "p": [round(float(q), 6) for q in v[:, 1] / np.maximum(v.sum(1), 1e-12)]})
    return {"variant": variant, "features": features, "channels": 45, "n_features": int(model.n_features_in_),
            "nodes": tree_nodes(model), "trees": trees}


def export_tcn(ex: str, d, root: Path, spec: dict) -> None:
    from rehab.export import run_tflite, to_tflite_float, to_tflite_int8  # noqa: PLC0415
    from rehab.models.tcn import PARAM_BUDGET, trainable_params  # noqa: PLC0415

    c = json.loads((SEL / "partial" / f"tcn_{ex}_final.json").read_text())
    people = sorted(set(d.app.s.tolist()))
    tcn = TCNFamily().fit(d, people, c["recipe"], c["config"], 0).model
    params = trainable_params(tcn.model)
    assert params < PARAM_BUDGET
    prep = lambda x: ((add_delta(x) - tcn.mean) / tcn.std).astype(np.float32)  # noqa: E731
    cal = prep(camera_train(d, c["recipe"]["views"], people).x)
    cal = cal[np.random.default_rng(0).permutation(len(cal))[:300]]  # int8 calibration: training reps only
    fp32, int8 = to_tflite_float(tcn.model), to_tflite_int8(tcn.model, list(cal))
    for kind, blob in (("fp32", fp32), ("int8", int8)):
        (root / f"assets/models/aqa_{ex}_{kind}.tflite").write_bytes(blob)
    variant = "tcn_camera_" + c["recipe"]["source"].replace(">", "_") + "_" + c["recipe"]["views"]
    spec["exercises"][ex]["model"] = {
        "variant": variant, "file_int8": f"assets/models/aqa_{ex}_int8.tflite",
        "file_fp32": f"assets/models/aqa_{ex}_fp32.tflite", "canonical_side": True, "delta_frames": 5,
        "channels": int(cal.shape[-1]),
        "zscore": {"mean": tcn.mean.astype(float).tolist(), "std": tcn.std.astype(float).tolist()},
        "config": c["config"], "params": params,
        "trained_on": f"{c['recipe']['source']} ({c['recipe']['views']} view), REHAB24-6 development people",
    }
    # Parity fixture for the Dart model-input steps, on public UI-PRMD reps.
    fs = uiprmd_features(ex, 3)
    m = needs_mirror(fs.x, ex, 3)
    x = canonical_side(fs.x, ex, 3)
    picks = [int(np.flatnonzero(~m)[0])] + ([int(np.flatnonzero(m)[0])] if m.any() else [])
    xin = prep(x[picks])
    pf, pq = run_tflite(fp32, xin), run_tflite(int8, xin)
    pk = tcn.predict(x[picks])
    assert np.abs(pk - pf).max() < 1e-4
    (root / f"test/fixtures/model_input/{ex}.json").write_text(json.dumps({"exercise": ex, "cases": [
        {"rep_id": str(fs.rep_ids[i]), "raw": fs.x[i].astype(float).round(7).tolist(), "mirrored": bool(m[i]),
         "expected_input": xin[k].astype(float).round(7).tolist(), "p_fp32": float(pf[k]), "p_int8": float(pq[k])}
        for k, i in enumerate(picks)]}))
    full = prep(d.app.x)
    print(f"{ex}: {variant} {c['config']} params={params} int8={len(int8) / 1024:.1f} KB "
          f"max|fp32-int8|={np.abs(run_tflite(fp32, full) - run_tflite(int8, full)).max():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="app root holding assets/models/preprocess_spec.json")
    root = Path(ap.parse_args().out)
    (root / "test/fixtures/model_input").mkdir(parents=True, exist_ok=True)
    spec_path = root / "assets/models/preprocess_spec.json"
    spec = json.loads(spec_path.read_text())
    choice = json.loads((SEL / "choice.json").read_text())
    for ex in EXERCISES:
        d = load_camera_data(ex, E3_HOLDOUT)
        assert not set(d.app.s.tolist()) & set(E3_HOLDOUT)
        export_tcn(ex, d, root, spec)
        c, e = choice[ex], spec["exercises"][ex]
        if not c["replace_shipped"]:
            e["deploy"], e["threshold"] = "trees", 0.5
            e["threshold_note"] = "0.5, the default: no candidate beat the shipped trees on camera data (results/camera_select)."
        else:
            e["deploy"] = c["family"]
            e["threshold"] = round(float(c["threshold"]), 4)
            e["threshold_note"] = f"{c['threshold_source']}; results/camera_select, development people only."
            if c["family"] == "trees":
                m = TreeFamily().fit(d, sorted(set(d.app.s.tolist())), c["recipe"], c["config"], 0).model
                assert tree_nodes(m) <= 80_000
                variant = f"camera_{c['config']['model']}_{c['config']['features']}"
                doc = tree_json(m, variant, c["config"]["features"])
                (root / f"assets/models/trees_{ex}.json").write_text(json.dumps(doc, separators=(",", ":")))
                e["trees"] = {"variant": variant, "file": f"assets/models/trees_{ex}.json", "canonical_side": True,
                              "nodes": doc["nodes"], "config": c["config"],
                              "training": f"{c['recipe']['source']} ({c['recipe']['views']})"}
        print(f"{ex}: deploy={e['deploy']} threshold={e['threshold']}")
    spec_path.write_text(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
