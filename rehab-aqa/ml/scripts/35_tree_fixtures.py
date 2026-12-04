"""Parity fixtures for the Dart tree evaluator from the tree JSON files in the app.

For each exercise: three reps (UI-PRMD, canonical side, 45 channels, 6 decimals), their
features (rehab.rep_features) and P(incorrect) from a NumPy walk of the exported
trees with float32 features, as sklearn does. (34_export_trees.py checked the JSON
walk against sklearn itself.)

    python scripts/35_tree_fixtures.py --out <app root>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rehab.canonical import canonical_side
from rehab.config import EXERCISES
from rehab.dataset import uiprmd_features
from rehab.rep_features import rep_features


def predict_json(doc: dict, f: np.ndarray) -> float:
    f = f.astype(np.float32)
    ps = []
    for t in doc["trees"]:
        n = 0
        while t["left"][n] != -1:
            n = t["left"][n] if f[t["feature"][n]] <= t["threshold"][n] else t["right"][n]
        ps.append(t["p"][n])
    return float(np.mean(ps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    root = Path(ap.parse_args().out)
    (root / "test" / "fixtures" / "trees").mkdir(parents=True, exist_ok=True)
    for ex in EXERCISES:
        doc = json.loads((root / "assets" / "models" / f"trees_{ex}.json").read_text())
        fs = uiprmd_features(ex, 3)
        x = canonical_side(fs.x, ex, 3)[..., :45]
        xr = x[[0, len(x) // 2, len(x) - 1]].astype(np.float64).round(6)
        feats = rep_features(xr, doc["features"])
        p = [predict_json(doc, f) for f in feats]
        (root / "test" / "fixtures" / "trees" / f"{ex}.json").write_text(json.dumps(
            {"exercise": ex, "raw": xr.tolist(), "p": p, "features0": feats[0].tolist()}))
        print(ex, doc["variant"], np.round(p, 3))


if __name__ == "__main__":
    main()
