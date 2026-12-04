"""REHAB24-6 (Černek et al., 2025): repetitions, labels and mocap skeletons.

Facts checked on the data (2026-12-03):

* ``Segmentation.csv`` is ``;``-separated; one row per repetition with
  ``first_frame``/``last_frame`` in video frames (30 fps).
* ``correctness`` is **1 = correct**, the opposite of the project label, so it is flipped.
* Exercises used: Ex1 arm abduction -> ``shoulder_abduction`` (178 reps, 9 people,
  always the right arm); Ex5 lunge -> ``inline_lunge`` (174 reps, 8 people, front leg
  left 83 / right 91); Ex6 squat -> ``deep_squat`` (195 reps, 9 people, 134 correct /
  61 incorrect). Sit-to-stand has no counterpart (pitfall 7).
* Mocap ``<video>-30fps.npy`` is ``[T, 26, 4]``: metres, y up, 4th column always 1.
  Toes point to +z in the body frame built by ``rehab.preprocess.normalise``, so the
  axes are right-handed like the pipeline's and need no flip. Mocap has one frame
  more than the video; frame indices are taken as aligned.
* ``mocap_erroneous`` marks 4 Ex6 reps with marker errors; they are kept and flagged.
* Camera17 is ``front`` or ``half-profile``; Camera18 is orthogonal (``side`` or
  ``half-profile``) and stored transposed (``-transposed`` in the file name).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from rehab.config import REHAB24_DIR
from rehab.types import Rep

EXERCISE_BY_ID = {1: "shoulder_abduction", 5: "inline_lunge", 6: "deep_squat"}
ID_BY_EXERCISE = {v: k for k, v in EXERCISE_BY_ID.items()}
FPS = 30.0

# Mocap joint indices (joints_names.txt) -> 12 shared joints, in the shared order
# l/r shoulder (LeftArm/RightArm), elbow (ForeArm), wrist (Hand), hip (UpLeg),
# knee (Leg), ankle (Foot).
MOCAP_26 = {
    "shared": (7, 12, 8, 13, 9, 14, 16, 21, 17, 22, 18, 23),
    # extra landmarks as in rehab.extra_joints.EXTRA: head, l_toe, r_toe (toe tips)
    "extra": (4, 20, 25),
}


@dataclass(frozen=True)
class RepRow:
    video_id: str
    rep_no: int
    exercise: str
    person: int
    first_frame: int
    last_frame: int
    cam17_orientation: str
    mocap_erroneous: bool
    subtype: str
    label: int  # 1 = incorrect

    @property
    def subject(self) -> str:
        return f"rehab24_p{self.person:02d}"

    @property
    def rep_id(self) -> str:
        return f"rehab24/{self.video_id}/{self.rep_no:02d}"

    @property
    def ex_dir(self) -> str:
        return f"Ex{ID_BY_EXERCISE[self.exercise]}"


def raw_dir(root: Path | None = None) -> Path:
    return (root or REHAB24_DIR) / "raw"


def load_segmentation(root: Path | None = None) -> list[RepRow]:
    df = pd.read_csv(raw_dir(root) / "Segmentation.csv", sep=";")
    df = df[df.exercise_id.isin(EXERCISE_BY_ID)]
    return [
        RepRow(
            video_id=r.video_id, rep_no=int(r.repetition_number), exercise=EXERCISE_BY_ID[int(r.exercise_id)],
            person=int(r.person_id), first_frame=int(r.first_frame), last_frame=int(r.last_frame),
            cam17_orientation=str(r.cam17_orientation), mocap_erroneous=bool(r.mocap_erroneous),
            subtype="" if pd.isna(r.exercise_subtype) else str(r.exercise_subtype),
            label=1 - int(r.correctness),
        )
        for r in df.itertuples()
    ]


@lru_cache(maxsize=8)
def _mocap(path: str) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def mocap_path(row: RepRow, root: Path | None = None) -> Path:
    return raw_dir(root) / "3d_joints" / row.ex_dir / f"{row.video_id}-30fps.npy"


def video_path(row: RepRow, camera: int, root: Path | None = None) -> Path:
    suffix = "-transposed" if camera == 18 else ""
    return raw_dir(root) / "videos" / row.ex_dir / f"{row.video_id}-Camera{camera}-30fps{suffix}.mp4"


def view_of(row: RepRow, camera: int) -> str:
    """'front' | 'side' | 'half-profile' as seen by the given camera."""
    o = row.cam17_orientation
    if camera == 17:
        return o
    return {"front": "side", "side": "front"}.get(o, o)


def camera_for(row: RepRow) -> int:
    """Camera matching the app's placement advice: front view for arm abduction,
    side view for squat and lunge (half-profile when the person was recorded that way)."""
    want = "front" if row.exercise == "shoulder_abduction" else "side"
    return 17 if view_of(row, 17) == want else 18 if view_of(row, 18) == want else 17


def mocap_window(row: RepRow, pad_frames: int = 15, root: Path | None = None,
                 with_extra: bool = False) -> tuple[np.ndarray, int, np.ndarray | None]:
    """Mocap joints for one rep with up to ``pad_frames`` frames before it (filter warm-up).

    Returns ``(joints [T,12,3] metres, n_pad, extra [T,3,3] or None)``.
    """
    m = _mocap(str(mocap_path(row, root)))
    start = max(0, row.first_frame - pad_frames)
    end = min(len(m), row.last_frame + 1)
    xyz = m[start:end, :, :3]
    extra = xyz[:, list(MOCAP_26["extra"])] if with_extra else None
    return xyz[:, list(MOCAP_26["shared"])].copy(), row.first_frame - start, extra


def to_rep(row: RepRow, joints: np.ndarray, source: str, conf: np.ndarray | None = None,
           t_ms: np.ndarray | None = None, meta: dict | None = None) -> Rep:
    return Rep(rep_id=row.rep_id, subject=row.subject, exercise=row.exercise, label=row.label, source=source,
               joints=joints, conf=conf, t_ms=t_ms,
               meta={"video_id": row.video_id, "mocap_erroneous": row.mocap_erroneous,
                     "subtype": row.subtype, **(meta or {})})
