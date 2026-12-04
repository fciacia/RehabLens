"""M5 (item 3.4): reference ranges for the app's cues, written into preprocess_spec.json.

For each exercise: mean and SD of every cue feature (rehab.cues) over *correct* reps.
Source: REHAB24-6 BlazePose (app camera, z_scale, E3 hold-out people excluded) where the
exercise exists, as it is camera data like the phone's; UI-PRMD (Kinect) for sit-to-stand.

    python scripts/32_cue_ref.py [--spec ../assets/models/preprocess_spec.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rehab.config import APP_ROOT, E3_HOLDOUT
from rehab.cues import CUE_FEATURES, cue_values
from rehab.dataset import rehab24_blazepose_features, uiprmd_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(APP_ROOT / "assets" / "models" / "preprocess_spec.json"))
    args = ap.parse_args()
    path = Path(args.spec)
    spec = json.loads(path.read_text())
    for ex, feats in CUE_FEATURES.items():
        if ex == "sit_to_stand":
            s = uiprmd_features(ex, 3)
            x, src = s.x[s.y == 0], "uiprmd"
        else:
            s = rehab24_blazepose_features(ex)
            keep = (s.y == 0) & ~np.isin(s.subjects, E3_HOLDOUT)
            x, src = s.x[keep], "rehab24_blazepose"
        vals = [cue_values(r[:, 36:]) for r in x]
        ref = {f: [round(float(np.mean([v[f] for v in vals])), 2), round(float(np.std([v[f] for v in vals])), 2)]
               for f in feats}
        spec["exercises"][ex]["cue_ref"] = ref
        spec["exercises"][ex]["cue_ref_source"] = f"{src}, {len(x)} correct reps"
        print(ex, src, len(x), ref)
    path.write_text(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
