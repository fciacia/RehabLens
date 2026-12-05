"""Is this pose a person? Twin of lib/core/vision/pose_gate.dart (see there for why).

ML Kit fits a skeleton to objects too (phone test, 4 Dec 2026): tiny, jumping about,
at ~10 fps. The gate locks on after ``lock_frames`` consecutive frames that are big
enough (body scale >= ``min_scale_frac`` x the image's long side), close in time and
agree in place and size; while locked it follows the body while each frame stays near
the last one and about the same size. A frame is used only while locked.

Body scale = max(torso, shoulder width, mean shin length): a squat shortens the torso
in the image but not the shoulders or shins.
"""

from __future__ import annotations

import math

GATE_JOINTS = ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def body_scale(p: dict) -> tuple[tuple[float, float], float]:
    """(mid-hip, body scale) of 2D points keyed by GATE_JOINTS."""
    hip, sh = _mid(p["l_hip"], p["r_hip"]), _mid(p["l_shoulder"], p["r_shoulder"])
    s = max(math.dist(hip, sh), math.dist(p["l_shoulder"], p["r_shoulder"]),
            (math.dist(p["l_knee"], p["l_ankle"]) + math.dist(p["r_knee"], p["r_ankle"])) / 2)
    return hip, s


class PoseGate:
    def __init__(self, min_scale_frac=0.06, lock_frames=5, lock_max_dt_ms=150, lock_jump=0.25,
                 lock_size_change=0.3, hold_ms=500, track_jump=0.5, track_min_size=0.5, track_max_size=2.0):
        self.min_scale_frac, self.lock_frames, self.lock_max_dt_ms = min_scale_frac, lock_frames, lock_max_dt_ms
        self.lock_jump, self.lock_size_change, self.hold_ms = lock_jump, lock_size_change, hold_ms
        self.track_jump, self.track_min_size, self.track_max_size = track_jump, track_min_size, track_max_size
        self.run: list = []
        self.locked = False
        self.ref = 0.0
        self.last = (0, (0.0, 0.0))

    def accept(self, t_ms: int, p: dict, image_long_side: float) -> bool:
        hip, s = body_scale(p)
        if self.locked:
            lt, lh = self.last
            if (t_ms - lt <= self.hold_ms and math.dist(hip, lh) <= self.track_jump * self.ref
                    and self.track_min_size * self.ref <= s <= self.track_max_size * self.ref):
                self.last = (t_ms, hip)
                self.ref = 0.9 * self.ref + 0.1 * s
                return True
            self.locked, self.run = False, []
        if s < self.min_scale_frac * image_long_side:
            self.run = []
            return False
        if self.run:
            pt, ph, ps = self.run[-1]
            if not (t_ms - pt <= self.lock_max_dt_ms and math.dist(hip, ph) <= self.lock_jump * s
                    and abs(s - ps) <= self.lock_size_change * ps):
                self.run = []
        self.run.append((t_ms, hip, s))
        if len(self.run) < self.lock_frames:
            return False
        sizes = sorted(r[2] for r in self.run)
        self.ref = sizes[len(sizes) // 2]
        self.locked, self.last, self.run = True, (t_ms, hip), []
        return True
