import math
import random

from rehab.pose_gate import PoseGate


def body(cx, cy, torso=90.0, sw=70.0, shin=80.0):
    return {"l_shoulder": (cx - sw / 2, cy - torso), "r_shoulder": (cx + sw / 2, cy - torso),
            "l_hip": (cx - 15, cy), "r_hip": (cx + 15, cy), "l_knee": (cx - 15, cy + 60),
            "r_knee": (cx + 15, cy + 60), "l_ankle": (cx - 15, cy + 60 + shin), "r_ankle": (cx + 15, cy + 60 + shin)}


def test_person_locks_and_stays_through_a_squat():
    g = PoseGate()
    ok = []
    for i in range(90):
        d = math.sin((i - 30) / 30 * math.pi) if 30 <= i < 60 else 0.0
        ok.append(g.accept(i * 33, body(240, 300 + 60 * d, torso=90 - 67 * d), 640))
    assert not any(ok[:4]) and all(ok[4:])


def test_object_skeleton_never_accepted():
    g, r = PoseGate(), random.Random(1)
    for i in range(140):
        s = 5 + r.random() * 35
        assert not g.accept(i * 100, body(200 + r.random() * 80, 300 + r.random() * 80, s, s * 0.8, s * 0.9), 640)
