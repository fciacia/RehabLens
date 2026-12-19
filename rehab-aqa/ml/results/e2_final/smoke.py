import json, time
import numpy as np
t0 = time.time()
from rehab.transfer import modal_settings, E1_TCN_PREDICTIONS, E1_TREE_PREDICTIONS, paired_rehab, camera_error_curves
print(json.dumps({"tcn": modal_settings(E1_TCN_PREDICTIONS), "trees": modal_settings(E1_TREE_PREDICTIONS)}), flush=True)
for ex in ("deep_squat", "inline_lunge", "shoulder_abduction"):
    p = paired_rehab(ex)
    people = sorted(set(p.subjects.tolist()))
    print(ex, p.counts, "people", people, "incorrect share", round(float(p.y.mean()), 3), p.mocap.shape, p.camera.shape, p.camera2d.shape, flush=True)
    e, w = camera_error_curves(ex)
    print("   error curves", e.shape, "median |angle err| deg", np.round(np.median(np.abs(e[..., 36:]), axis=(0, 1)), 1), round(time.time() - t0), "s", flush=True)
