"""Python twin of lib/core/aqa/rep_segmenter.dart, for tuning on REHAB24-6 (M4, item 3.2).

Keep the two in step: the driving signal (visible-side knee / shoulder angles), the
median-of-3 filter, the adaptive rest baseline and the hysteresis state machine with
lead / settle margins. tests/test_segmenter.py checks the same synthetic traces as
test/core/aqa/rep_segmenter_test.dart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 1, 2, 3, 6, 7, 8, 9, 10, 11


def _angle3(f: np.ndarray, a: int, b: int, c: int) -> float:
    u, v = f[a] - f[b], f[c] - f[b]
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


def segmenter_signal(signal: str, xyz: np.ndarray, conf: np.ndarray, min_conf: float = 0.5) -> float | None:
    """``xyz`` [12, 3] canonical (z already scaled), ``conf`` [12]."""
    def ok(js):
        return all(conf[j] >= min_conf for j in js)

    if signal == "mean_knee":
        legs = [_angle3(xyz, h, k, a) for h, k, a in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)) if ok((h, k, a))]
        return float(np.mean(legs)) if legs else None
    if signal == "front_knee":
        if not ok((L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)):
            return None
        return min(_angle3(xyz, L_HIP, L_KNEE, L_ANK), _angle3(xyz, R_HIP, R_KNEE, R_ANK))
    if signal == "max_shoulder":
        arms = [_angle3(xyz, e, s, h) for s, e, h in ((L_SH, L_EL, L_HIP), (R_SH, R_EL, R_HIP)) if ok((s, e, h))]
        return max(arms) if arms else None
    raise ValueError(signal)


def body_motion(xyz: np.ndarray, conf: np.ndarray, t_ms: np.ndarray, move_start_ms: float,
                min_conf: float = 0.5) -> tuple[float, float] | None:
    """(drop, sideways) of the mid-hip in a window, in torso lengths (y up): median hip
    height before ``move_start_ms`` minus its lowest point after, and the range of the
    hip's x over the window, both over the median hip-to-shoulder height before.
    ``xyz`` [T, 12, 3] canonical. Twin of aqa_session.dart bodyMotion. A shallow dip
    whose hips do not go down is landmark jitter, and one whose hips travel sideways is
    a step; neither is a rep (spec ``shallow_min_hip_drop``, ``shallow_max_sideways``;
    phone tests, 4 Dec 2026)."""
    ok = (conf[:, [0, 1, 6, 7]] >= min_conf).all(1)
    hip = 0.5 * (xyz[:, 6, 1] + xyz[:, 7, 1])
    sh = 0.5 * (xyz[:, 0, 1] + xyz[:, 1, 1])
    b = ok & (t_ms < move_start_ms)
    a = ok & (t_ms >= move_start_ms)
    if b.sum() < 3 or not a.any():
        return None
    torso = sorted(np.abs(sh[b] - hip[b]))[int(b.sum()) // 2]
    if torso <= 0:
        return None
    x = 0.5 * (xyz[ok, 6, 0] + xyz[ok, 7, 0])
    return (float((sorted(hip[b])[int(b.sum()) // 2] - hip[a].min()) / torso),
            float((x.max() - x.min()) / torso))


def pose_jump(xyz: np.ndarray, conf: np.ndarray, min_conf: float = 0.5) -> float | None:
    """Median frame-to-frame move of the mid-hip, in torso lengths (x, y only). Twin of
    aqa_session.dart poseJump; spec ``max_pose_jump`` (phone test 4, 4 Dec 2026: a pose
    found on and off on an object jumped 0.41 per frame, a person 0.01-0.06)."""
    ok = (conf[:, [0, 1, 6, 7]] >= min_conf).all(1)
    if ok.sum() < 6:
        return None
    hip = 0.5 * (xyz[ok][:, 6, :2] + xyz[ok][:, 7, :2])
    sh = 0.5 * (xyz[ok][:, 0, :2] + xyz[ok][:, 1, :2])
    torso = float(np.sort(np.linalg.norm(sh - hip, axis=1))[ok.sum() // 2])
    jumps = np.sort(np.linalg.norm(np.diff(hip, axis=0), axis=1))
    return None if torso <= 0 else float(jumps[len(jumps) // 2] / torso)


def shallow_is_rep(seg: dict, motion: tuple[float, float] | None) -> bool:
    """Whether a shallow window passes the spec's body-motion checks."""
    if seg.get("shallow_min_hip_drop") is None and seg.get("shallow_max_sideways") is None:
        return True
    if motion is None:
        return False
    drop, side = motion
    return not ((seg.get("shallow_min_hip_drop") is not None and drop < seg["shallow_min_hip_drop"])
                or (seg.get("shallow_max_sideways") is not None and side > seg["shallow_max_sideways"]))


@dataclass
class RepWindow:
    start_ms: int
    end_ms: int
    index: int
    shallow: bool = False  # a dip that never reached the bottom threshold (spec "shallow_deg")


class RepSegmenter:
    def __init__(self, seg: dict, lead_ms: int = 350, settle_ms: int = 400, baseline_ms: int = 3000,
                 hold_ms: int = 700, hold_band: float = 6.0):
        self.seg, self.lead_ms, self.settle_ms, self.baseline_ms = seg, lead_ms, settle_ms, baseline_ms
        self.hold_ms, self.hold_band = hold_ms, hold_band
        self._hold: list[tuple[int, float]] = []
        self._dip: list | None = None  # [start_ms, min s, resting level] of a possible shallow rep
        self._full_end_ms: int | None = None  # end of the last full rep (no shallow dip right after)
        self.inv = bool(seg["inverted"])
        self.state, self.count = "rest", 0
        self._rest_ms = self._start_ms = self._exit_ms = None
        self._recent: list[float] = []
        self._rest: list[tuple[int, float]] = []
        self._base: float | None = None
        self.last_signal: float | None = None

    def _s(self, deg: float) -> float:
        return -deg if self.inv else deg

    def _thr(self, key: str) -> float:
        t = self._s(self.seg[key])
        rest = self.seg.get("rest_deg")
        if rest is None or self._base is None:
            return t
        return min(t, self._base - (self._s(rest) - t))

    def _track(self, t: int, s: float) -> None:
        self._rest.append((t, s))
        while self._rest and t - self._rest[0][0] > self.baseline_ms:
            self._rest.pop(0)
        self._base = max(v for _, v in self._rest)

    def _held_up(self, t: int, s: float, bottom: float, exit_: float) -> int | None:
        """Start time of a steady hold near the resting level (between bottom and exit),
        or None. Catches a person standing still below the exit threshold, e.g. when one
        high reading while walking into place set the resting level too high (phone
        test, 4 Dec 2026: the first 3 of 5 squats merged and timed out)."""
        self._hold.append((t, s))
        while self._hold and t - self._hold[0][0] > self.hold_ms:
            self._hold.pop(0)
        vals = [v for _, v in self._hold]
        if t - self._hold[0][0] < self.hold_ms * 0.9 or min(vals) < (bottom + exit_) / 2 \
                or max(vals) - min(vals) > self.hold_band:
            return None
        return self._hold[0][0]

    # Shallow reps (spec "shallow_deg", squat only): a dip of at least shallow_deg below
    # the resting level that comes back up without reaching the bottom threshold is
    # still a repetition (flagged shallow), so a too-shallow squat is judged, not
    # ignored (phone test, 4 Dec 2026). The resting level here is the median of the
    # rest samples, robust to the jitter that the max-based thresholds tolerate.
    def _rest_level(self) -> float | None:
        if len(self._rest) < 10:
            return None
        v = sorted(x for _, x in self._rest)
        return v[len(v) // 2]

    def _dip_update(self, t: int, s: float) -> None:
        d = self.seg.get("shallow_deg")
        if not d:
            return
        if self._dip is None:
            lvl = self._rest_level()
            quiet = self._full_end_ms is None or t - self._full_end_ms >= self.seg.get("shallow_gap_ms", 600)
            if self.state == "rest" and quiet and lvl is not None and s < lvl - d / 2:
                self._dip = [t, s, lvl]
        else:
            self._dip[1] = min(self._dip[1], s)

    def _dip_close(self, t: int) -> RepWindow | None:
        dip, self._dip = self._dip, None
        d = self.seg.get("shallow_deg")
        if dip is None or not d:
            return None
        start, mn, lvl = dip
        if lvl - mn < d or not (self.seg.get("shallow_min_ms", 200) <= t - start <= self.seg["max_rep_ms"]):
            return None
        self.count += 1
        return RepWindow(start - self.lead_ms, t, self.count, shallow=True)

    def discard_last(self) -> None:
        """Un-count the window just returned (it was found not to be a rep)."""
        self.count = max(0, self.count - 1)

    def _finish(self, end_ms: int) -> RepWindow | None:
        dur = self._exit_ms - self._start_ms
        if dur < self.seg["min_rep_ms"] or dur > self.seg["max_rep_ms"] + self.lead_ms:
            return None
        self.count += 1
        self._full_end_ms = end_ms
        return RepWindow(self._start_ms, end_ms, self.count)

    def update(self, t: int, deg: float | None) -> RepWindow | None:
        if deg is None:
            self.last_signal = None
            return None
        self._recent = (self._recent + [deg])[-3:]
        deg = sorted(self._recent)[len(self._recent) // 2]
        self.last_signal = deg
        s = self._s(deg)
        if self.state == "rest":
            self._track(t, s)
        enter, bottom, exit_ = self._thr("enter_deg"), self._thr("bottom_deg"), self._thr("exit_deg")
        done = None
        if self.state == "settling":
            if s < enter:
                done = self._finish(t)
                self.state = "rest"
            elif t - self._exit_ms >= self.settle_ms:
                self.state = "rest"
                self._rest_ms = t
                self._track(t, s)
                return self._finish(t)
            else:
                self._rest_ms = t
                return None
        if self.state in ("rest", "moving"):
            self._dip_update(t, s)
        if self.state == "rest":
            if s >= exit_:
                self._rest_ms = t
            if s < enter:
                self.state = "moving"
                self._start_ms = (self._rest_ms if self._rest_ms is not None else t) - self.lead_ms
                self._hold = []
            elif self._dip is not None and s >= self._dip[2] - self.seg["shallow_deg"] / 3:
                done = self._dip_close(t)  # back up near the resting level: end of a shallow rep
        elif self.state == "moving":
            if s < bottom:
                self.state = "bottom"
                self._hold = []
                self._dip = None
            elif s >= exit_ or self._held_up(t, s, bottom, exit_) is not None:
                self.state = "rest"  # went back up without reaching the bottom: at most a shallow rep
                self._rest_ms = t  # (an open dip closes once back near the resting level, below)
                if s < exit_:
                    self._rest = []  # resting level is lower than thought: re-estimate it
                    self._base = None
        elif self.state == "bottom":
            held = None if s >= exit_ else self._held_up(t, s, bottom, exit_)
            if s >= exit_ or held is not None:
                self.state = "settling"
                self._exit_ms = t if held is None else held
                if held is not None:
                    self._rest, self._base = [], None
        if self.state in ("moving", "bottom") and self._start_ms is not None and \
                t - self._start_ms > self.seg["max_rep_ms"] + self.lead_ms:
            self.state = "rest"
            self._dip = None
        return done


def run(seg: dict, t_ms: np.ndarray, signal: list[float | None]) -> list[RepWindow]:
    s = RepSegmenter(seg)
    return [w for t, v in zip(t_ms, signal) if (w := s.update(int(t), v)) is not None]


def match(detected: list[tuple[float, float]], truth: list[tuple[float, float]], min_iou: float = 0.3):
    """Greedy one-to-one matching by IoU; returns (true positives, n_detected, n_truth)."""
    used, tp = set(), 0
    for a, b in detected:
        best, bj = 0.0, None
        for j, (c, d) in enumerate(truth):
            if j in used:
                continue
            inter = max(0.0, min(b, d) - max(a, c))
            iou = inter / (max(b, d) - min(a, c))
            if iou > best:
                best, bj = iou, j
        if bj is not None and best >= min_iou:
            used.add(bj)
            tp += 1
    return tp, len(detected), len(truth)
