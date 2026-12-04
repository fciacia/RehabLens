"""Run BlazePose (MediaPipe Tasks PoseLandmarker, video mode, `full` model) on REHAB24-6.

By default only the camera that matches the app's placement advice is processed
for each recording (rehab.io_rehab24.camera_for: front for arm abduction, side
for squat and lunge); --all-cameras adds the other one for the robustness extra.

Output per video: data/rehab24_6/blazepose/Ex<k>/<video>-Camera<c>.npz with
  lm     [T, 33, 5] float32  x, y (fractions of the image), z, visibility, presence
  world  [T, 33, 3] float32  metric world landmarks (hip-centred), NaN if no pose
  t_ms   [T] float64         frame time (frame index / fps)
  wh     [2]                 width, height of the frames as given to the model
  found  [T] bool            a pose was detected
NaN landmarks where no pose was found.

    python scripts/20_extract_blazepose.py --workers 6
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rehab.config import DATA_DIR, REHAB24_DIR
from rehab.io_rehab24 import camera_for, load_segmentation, video_path

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
MODEL_PATH = DATA_DIR / "models" / "pose_landmarker_full.task"
OUT_DIR = REHAB24_DIR / "blazepose"


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)  # noqa: S310  (fixed public URL)
    return MODEL_PATH


def out_path(video: Path) -> Path:
    return OUT_DIR / video.parent.name / (video.name.replace("-30fps", "").replace("-transposed", "")
                                          .replace(".mp4", ".npz"))


def extract(video: Path, model: Path, rotate: int = 0) -> tuple[str, int, float]:
    import cv2  # noqa: PLC0415
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks.python import BaseOptions  # noqa: PLC0415
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode  # noqa: PLC0415

    t0 = time.time()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    opts = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                 running_mode=RunningMode.VIDEO, num_poses=1,
                                 min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                                 min_tracking_confidence=0.5)
    lm, world, t_ms, found = [], [], [], []
    wh = None
    with PoseLandmarker.create_from_options(opts) as det:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotate:
                frame = cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                           270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate])
            wh = (frame.shape[1], frame.shape[0])
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ts = i * 1000.0 / fps
            res = det.detect_for_video(img, int(round(ts)))
            if res.pose_landmarks:
                p = res.pose_landmarks[0]
                w = res.pose_world_landmarks[0]
                lm.append([[q.x, q.y, q.z, q.visibility or 0.0, q.presence or 0.0] for q in p])
                world.append([[q.x, q.y, q.z] for q in w])
                found.append(True)
            else:
                lm.append(np.full((33, 5), np.nan))
                world.append(np.full((33, 3), np.nan))
                found.append(False)
            t_ms.append(ts)
            i += 1
    cap.release()
    out = out_path(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, lm=np.asarray(lm, np.float32), world=np.asarray(world, np.float32),
                        t_ms=np.asarray(t_ms), wh=np.asarray(wh), found=np.asarray(found), rotate=rotate)
    return str(out), i, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--all-cameras", action="store_true")
    ap.add_argument("--rotate18", type=int, default=0, help="rotate Camera18 frames (deg clockwise) if needed")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke test)")
    args = ap.parse_args()

    model = ensure_model()
    jobs = {}
    for r in load_segmentation():
        cams = (17, 18) if args.all_cameras else (camera_for(r),)
        for c in cams:
            jobs[video_path(r, c)] = args.rotate18 if c == 18 else 0
    todo = [(v, rot) for v, rot in sorted(jobs.items()) if not out_path(v).exists()]
    if args.limit:
        todo = todo[: args.limit]
    missing = [v for v, _ in todo if not v.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos missing, e.g. {missing[0]}")
    print(f"{len(jobs)} videos needed, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(extract, v, model, rot) for v, rot in todo]
        for f in as_completed(futs):
            path, n, secs = f.result()
            print(f"  {Path(path).name}: {n} frames in {secs:.0f}s ({n / max(secs, 1e-9):.0f} fps)", flush=True)


if __name__ == "__main__":
    main()
