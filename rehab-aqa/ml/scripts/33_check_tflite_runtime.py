# Run with the TF 2.12 env (matches the TensorFlowLiteC 2.12 pod in ios/Podfile.lock):
#   ../.venv-tf212/bin/python scripts/33_check_tflite_runtime.py <app root>
"""Load each exported model in the TF Lite 2.12 interpreter (the iOS pod version)
and compare with the probabilities saved by TF 2.20 in the parity fixtures."""
import json, sys, glob, os
import numpy as np
import tensorflow as tf
root = sys.argv[1]
for f in sorted(glob.glob(f"{root}/test/fixtures/model_input/*.json")):
    fx = json.load(open(f)); ex = fx["exercise"]
    for kind in ("fp32", "int8"):
        path = f"{root}/assets/models/aqa_{ex}_{kind}.tflite"
        try:
            it = tf.lite.Interpreter(model_path=path); it.allocate_tensors()
            i, o = it.get_input_details()[0], it.get_output_details()[0]
            errs = []
            for c in fx["cases"]:
                it.set_tensor(i["index"], np.asarray(c["expected_input"], np.float32)[None])
                it.invoke()
                errs.append(abs(float(it.get_tensor(o["index"]).ravel()[0]) - c[f"p_{kind}"]))
            print(f"{ex:20s} {kind}: OK in TFLite {tf.__version__}, max |p - p_tf2.20| = {max(errs):.2e}")
        except Exception as e:
            print(f"{ex:20s} {kind}: FAILED in TFLite {tf.__version__}: {str(e)[:300]}")
