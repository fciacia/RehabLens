"""E3 in the app + ML Kit vs MediaPipe (proposal Table 4 and V-F): frames for the phone.

Writes every frame of the E3 hold-out videos (app camera, people 5 and 7) as JPEG,
scaled to the live camera's size (long side 640 px, ResolutionPreset.medium) and
rotated as for the MediaPipe extraction, so the app's clip test
(Settings > Developer > Run clip test, lib/core/aqa/clip_runner.dart) can run ML Kit
and the full app pipeline on exactly the frames MediaPipe saw.

    python scripts/46_make_clips.py --out <dir>        # then copy <dir> to the app's Documents/clips

Each clip folder: meta.json {exercise, video, fps, n_frames, wh_source} and f_000000.jpg ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rehab.config import E3_HOLDOUT, REHAB24_DIR
from rehab.io_rehab24 import camera_for, load_segmentation, video_path

EXERCISES3 = ("deep_squat", "inline_lunge", "shoulder_abduction")


def main() -> None:
    import cv2  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    rows = [r for r in load_segmentation() if r.subject in E3_HOLDOUT and r.exercise in EXERCISES3]
    vids = {}
    for r in rows:
        vids.setdefault(r.video_id, r)
    for vid, r in sorted(vids.items()):
        v = video_path(r, camera_for(r))
        z = np.load(REHAB24_DIR / "blazepose" / v.parent.name /
                    v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
        rotate = int(z["rotate"])
        d = Path(args.out) / f"{vid}_{r.exercise}"
        d.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i, wh = 0, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotate:
                frame = cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                           270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate])
            wh = (frame.shape[1], frame.shape[0])
            s = args.long_side / max(wh)
            small = cv2.resize(frame, (round(wh[0] * s), round(wh[1] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(d / f"f_{i:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            i += 1
        cap.release()
        assert i == len(z["t_ms"]), f"{vid}: {i} frames vs {len(z['t_ms'])} in the MediaPipe file"
        (d / "meta.json").write_text(json.dumps({"exercise": r.exercise, "video": vid, "fps": fps,
                                                 "n_frames": i, "wh_source": list(wh)}))
        print(d.name, i, "frames", flush=True)


if __name__ == "__main__":
    main()
