"""REHAB24-6 loader: counts, label flip, LOSO folds, mocap features (skipped without data)."""

from __future__ import annotations

import numpy as np
import pytest

from rehab.config import REHAB24_DIR

pytestmark = pytest.mark.skipif(not (REHAB24_DIR / "raw" / "Segmentation.csv").exists(),
                                reason="REHAB24-6 not downloaded")


def test_counts_and_label_flip():
    from rehab.io_rehab24 import load_segmentation

    rows = load_segmentation()
    by = {}
    for r in rows:
        by.setdefault(r.exercise, []).append(r.label)
    # csv: Ex1 90 correct / 88 incorrect, Ex5 78 / 96, Ex6 134 / 61 (correctness 1 = correct)
    assert (len(by["shoulder_abduction"]), sum(by["shoulder_abduction"])) == (178, 88)
    assert (len(by["inline_lunge"]), sum(by["inline_lunge"])) == (174, 96)
    assert (len(by["deep_squat"]), sum(by["deep_squat"])) == (195, 61)


def test_camera_choice():
    from rehab.io_rehab24 import camera_for, load_segmentation, view_of

    for r in load_segmentation():
        cam = camera_for(r)
        if r.cam17_orientation == "front":
            want = "front" if r.exercise == "shoulder_abduction" else "side"
            assert view_of(r, cam) == want


def test_mocap_window_and_features():
    from rehab.dataset import rehab24_mocap_features

    for ex in ("deep_squat", "inline_lunge", "shoulder_abduction"):
        d = rehab24_mocap_features(ex)
        assert d.x.shape[1:] == (100, 45) and d.extra.shape[1:] == (100, 9)
        assert np.isfinite(d.x).all()
        assert len(d.x) + len(d.rejected) == {"deep_squat": 195, "inline_lunge": 174, "shoulder_abduction": 178}[ex]
        for f in d.folds:
            assert not set(d.subjects[f.train_idx]) & set(d.subjects[f.test_idx])
        # standing start pose: shoulders above hips by about one torso length
        sh_y = d.x[:, :5, [1, 4]].mean()
        assert 0.8 < sh_y < 1.2
