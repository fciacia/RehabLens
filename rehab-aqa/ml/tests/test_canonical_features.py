"""Tests for canonical working side, per-rep features and extra landmarks."""

from __future__ import annotations

import numpy as np

from rehab.augment import augment_batch
from rehab.canonical import canonical_side, mirror, needs_mirror
from rehab.extra_joints import mirror_extra
from rehab.rep_features import FEATURE_SETS, rep_features


def _fake(n=4, t=100, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, t, 45)).astype(np.float32)


def test_mirror_is_involution():
    x = _fake()
    np.testing.assert_allclose(mirror(mirror(x)), x, atol=1e-6)


def test_extra_mirror_is_involution():
    e = np.random.default_rng(1).normal(size=(3, 100, 9))
    np.testing.assert_allclose(mirror_extra(mirror_extra(e)), e)


def test_lunge_canonical_puts_front_leg_right():
    x = _fake(2)
    x[0, :, 10 * 3 + 2] = 1.0   # left ankle forward
    x[0, :, 11 * 3 + 2] = -1.0
    x[1, :, 10 * 3 + 2] = -1.0  # right ankle forward
    x[1, :, 11 * 3 + 2] = 1.0
    assert needs_mirror(x, "inline_lunge").tolist() == [True, False]
    c = canonical_side(x, "inline_lunge")
    assert not needs_mirror(c, "inline_lunge").any()
    np.testing.assert_array_equal(c[1], x[1])


def test_symmetric_exercises_unchanged():
    x = _fake()
    for ex in ("deep_squat", "sit_to_stand"):
        np.testing.assert_array_equal(canonical_side(x, ex), x)


def test_mirror_matches_augment_mirror():
    """canonical.mirror must agree with the mirroring used in augmentation (p_mirror=1, no other change)."""
    from rehab.augment import AugmentConfig

    x = _fake(2)
    pos = x[..., :36].reshape(2, 100, 12, 3)
    from rehab.augment import recompute_angles

    x[..., 36:44] = recompute_angles(pos)  # angles consistent with positions
    cfg = AugmentConfig(noise_std=0, rot_y_deg=0, rot_xz_deg=0, scale=(1, 1), time_warp=0, p_mirror=1.0,
                        trunk_noise_deg=0)
    a = augment_batch(x, np.random.default_rng(0), 3, cfg)
    np.testing.assert_allclose(a, mirror(x), atol=1e-3)


def test_feature_shapes_and_finite():
    x = _fake()
    for name in FEATURE_SETS:
        f = rep_features(x, name)
        assert f.shape[0] == 4 and np.isfinite(f).all()


def test_delta_is_offset_invariant():
    x = _fake()
    np.testing.assert_allclose(rep_features(x + 3.0, "delta"), rep_features(x, "delta"), atol=1e-4)
