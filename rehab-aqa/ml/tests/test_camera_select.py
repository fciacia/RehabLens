"""Person separation and selection logic of rehab.camera_select, on synthetic data."""

import numpy as np
import pytest

from rehab.camera_select import CameraData, Source, TreeFamily, camera_train, oof, person_folds, select

PEOPLE = [f"p{i}" for i in range(6)]


def _src(seed, n=8, people=PEOPLE, signal=1.0):
    rng = np.random.default_rng(seed)
    s = np.repeat(people, n)
    y = np.tile([0, 1], len(s) // 2)
    x = rng.normal(0, 0.3, (len(s), 100, 45)).astype(np.float32)
    x[:, :, 5] += signal * y[:, None]
    return Source(x, y, s)


@pytest.fixture
def data():
    return CameraData(app=_src(0), cam17=_src(1), cam18=_src(2), mocap=_src(3), ui=_src(4, people=["u1", "u2"]))


def test_both_views_hold_only_the_training_people(data):
    tr = camera_train(data, "both", PEOPLE[:4])
    assert set(tr.s) == set(PEOPLE[:4])
    assert len(tr.y) == 2 * 4 * 8


@pytest.mark.parametrize("k", [0, 3, 10])
def test_person_folds_partition(k):
    f = person_folds(PEOPLE, k)
    assert sorted(q for g in f for q in g) == PEOPLE
    assert len(f) == (3 if k == 3 else 6)


def test_no_recipe_ever_trains_on_the_test_person(data):
    seen = []

    class Spy(TreeFamily):
        def __init__(self):
            class Ad:
                def fit(_, x, y, cfg, seed):
                    seen.append(x)
                    return None

                def predict(_, fit, x):
                    return np.full(len(x), 0.5)
            self.ad = Ad()

    # Mark each person's reps in every source, then look for the mark in the training data.
    for src in (data.app, data.cam17, data.cam18, data.mocap):
        src.x[:, 0, 0] = [float(q[1:]) + 100 for q in src.s]
    fam = Spy()
    for r in fam.recipes:
        for te in person_folds(PEOPLE, 3):
            seen.clear()
            fam.fit(data, [q for q in PEOPLE if q not in te], r, fam.default, 0)
            marks = set(seen[0][:, 0, 0].tolist())
            assert not marks & {float(q[1:]) + 100 for q in te}, r


def test_select_finds_a_clear_signal(data):
    fam = TreeFamily()
    fam.recipes, fam.configs = fam.recipes[:2], fam.configs[:2]
    c = select(fam, data, PEOPLE, seeds=1, log=lambda m: None)
    assert c.inner[0] > 0.95 and 0 < c.threshold < 1
    y, p = oof(fam, data, PEOPLE, c.recipe, c.cfg, 1, 3)
    assert len(y) == len(data.app.y)
