"""Export the size-capped tree model (README fallback, M3/M6) for the app.

Per exercise: the config the nested CV chose most often (results/e1/<tag>), refit on
all UI-PRMD people (canonical side, the 45 app channels), written as JSON trees to
assets/models/trees_<exercise>.json with a `trees` block in preprocess_spec.json, and a
parity fixture (raw reps, features, sklearn probabilities) for the Dart evaluator.

    python scripts/34_export_trees.py [--tag v5_small_trees] [--out <app root>]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.canonical import canonical_side
from rehab.config import APP_ROOT, EXERCISES, RESULTS_DIR
from rehab.dataset import uiprmd_features
from rehab.models.adapters import SmallTreeAdapter, tree_nodes
from rehab.rep_features import rep_features


def tree_json(model) -> list[dict]:
    out = []
    for est in model.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p = v[:, 1] / np.maximum(v.sum(1), 1e-12)
        out.append({"feature": t.feature.tolist(), "threshold": [float(x) for x in t.threshold],
                    "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                    "p": [round(float(x), 6) for x in p]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v5_small_trees")
    ap.add_argument("--out", default=str(APP_ROOT))
    args = ap.parse_args()
    root = Path(args.out)
    spec_path = root / "assets" / "models" / "preprocess_spec.json"
    spec = json.loads(spec_path.read_text())
    preds = pd.read_csv(RESULTS_DIR / "e1" / args.tag / "small_trees_predictions.csv")
    (root / "test" / "fixtures" / "trees").mkdir(parents=True, exist_ok=True)
    ad = SmallTreeAdapter()
    for ex in EXERCISES:
        chosen = Counter(preds[preds.exercise == ex].drop_duplicates("fold").config)
        cfg = json.loads(chosen.most_common(1)[0][0])
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, 3)[..., :45]
        fit = ad.fit(x, fs.y, cfg, seed=0)
        m = fit.model
        nodes = tree_nodes(m)
        assert nodes <= 80_000, nodes
        rel = f"assets/models/trees_{ex}.json"
        doc = {"variant": f"small_trees_{cfg['model']}_{cfg['features']}", "features": cfg["features"],
               "channels": 45, "n_features": int(m.n_features_in_), "nodes": nodes, "trees": tree_json(m)}
        (root / rel).write_text(json.dumps(doc, separators=(",", ":")))
        spec["exercises"][ex]["trees"] = {"variant": doc["variant"], "file": rel, "canonical_side": True,
                                          "nodes": nodes, "config": cfg}
        idx = [0, len(x) // 2, len(x) - 1]
        xr = x[idx].astype(np.float64).round(6)  # the fixture stores 6 decimals: score exactly those
        p = ad.predict(fit, xr)
        fix = {"exercise": ex, "raw": xr.tolist(), "p": p.tolist(),
               "features0": rep_features(xr[:1], cfg["features"])[0].tolist()}
        (root / "test" / "fixtures" / "trees" / f"{ex}.json").write_text(json.dumps(fix))
        print(f"{ex}: {cfg} nodes={nodes} file={(root / rel).stat().st_size / 1e6:.2f} MB p={np.round(p, 3)}")
    spec_path.write_text(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
