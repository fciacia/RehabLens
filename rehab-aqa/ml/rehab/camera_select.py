"""Model selection on camera data (REHAB24-6 BlazePose), nested by person.

The shipped trees used the settings that won on UI-PRMD (Kinect), and E2 used one fixed
TCN setting; neither was tuned on camera data. Here each outer test person is scored by a
model whose recipe (training views and source), settings and threshold were all chosen on
the other people only. Testing always uses the app's camera view.

Stage 1 chooses the recipe with default settings, stage 2 the settings for that recipe,
both by balanced accuracy at 0.5 on inner person-grouped folds (ties: AUROC).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rehab.evaluate import choose_threshold, metrics
from rehab.models.adapters import grid

SCRATCH_EPOCHS, PRETRAIN_EPOCHS, FT_EPOCHS = 60, 40, 30  # as E2 (scripts/40_run_e2.py)
VIEWS = ("app", "both")


@dataclass
class Source:
    x: np.ndarray
    y: np.ndarray
    s: np.ndarray  # person of each rep

    def of(self, people) -> "Source":
        m = np.isin(self.s, list(people))
        return Source(self.x[m], self.y[m], self.s[m])


@dataclass
class CameraData:
    """``app``: app-camera reps (the only ones ever tested on); ``cam17`` / ``cam18``: every
    rep from each camera; ``mocap``: the same people's motion capture; ``ui``: UI-PRMD."""

    app: Source
    cam17: Source
    cam18: Source
    mocap: Source
    ui: Source


def concat(*src: Source) -> Source:
    return Source(*(np.concatenate([getattr(a, k) for a in src]) for k in ("x", "y", "s")))


def camera_train(d: CameraData, views: str, people) -> Source:
    """Camera training reps of ``people`` only. "both" = both cameras of the same people, so
    the second view of a test person is never trained on."""
    if views == "app":
        return d.app.of(people)
    if views == "both":
        return concat(d.cam17.of(people), d.cam18.of(people))
    raise ValueError(views)


class TreeFamily:
    name = "trees"
    default = {"features": "stats", "model": "et_s", "extra": "none"}
    recipes = grid(views=VIEWS, source=("camera", "ui+camera", "ui+mocap+camera"))
    configs = grid(features=("stats", "delta", "stats+delta"), model=("et_s", "rf_s"), extra=("none",))

    def __init__(self):
        from rehab.models.adapters import SmallTreeAdapter  # noqa: PLC0415

        self.ad = SmallTreeAdapter()

    def fit(self, d: CameraData, people, recipe: dict, cfg: dict, seed: int):
        tr = camera_train(d, recipe["views"], people)
        if recipe["source"].startswith("ui"):
            tr = concat(d.ui, tr)
        if "mocap" in recipe["source"]:
            tr = concat(d.mocap.of(people), tr)
        return self.ad.fit(tr.x, tr.y, cfg, seed)

    def predict(self, fit, x) -> np.ndarray:
        return self.ad.predict(fit, x)


class TCNFamily:
    name = "tcn"
    default = {"filters": 24, "kernel_size": 7, "dropout": 0.3, "lr": 1e-3}
    recipes = grid(views=VIEWS, source=("camera", "ui>camera", "ui>mocap>camera"))
    configs = grid(filters=(24, 48), kernel_size=(5, 7, 9), dropout=(0.3, 0.5), lr=(1e-3,))

    def __init__(self):
        from rehab.train import TCNAdapter  # noqa: PLC0415  (imports TensorFlow)

        self.ad = TCNAdapter(dims=3, delta=True, grid_name="v2")
        self._ui = {}  # UI-PRMD pre-training does not depend on the REHAB24-6 people

    def fit(self, d: CameraData, people, recipe: dict, cfg: dict, seed: int):
        tr = camera_train(d, recipe["views"], people)
        if recipe["source"] == "camera":
            return self.ad.fit(tr.x, tr.y, cfg, seed, epochs=SCRATCH_EPOCHS)
        key = (tuple(sorted(cfg.items())), seed)
        if key not in self._ui:
            self._ui[key] = self.ad.fit(d.ui.x, d.ui.y, cfg, seed, epochs=PRETRAIN_EPOCHS)
        base = self._ui[key]
        if recipe["source"] == "ui>mocap>camera":
            mo = d.mocap.of(people)
            base = self.ad.finetune(base, mo.x, mo.y, 50 + seed, epochs=FT_EPOCHS)
        return self.ad.finetune(base, tr.x, tr.y, 100 + seed, epochs=FT_EPOCHS)

    def predict(self, fit, x) -> np.ndarray:
        return self.ad.predict(fit, x)


def person_folds(people, k: int) -> list[list[str]]:
    """``people`` in k groups (k = 0 or >= n: one person each), in a fixed order."""
    people = sorted(people)
    k = len(people) if not k else min(k, len(people))
    return [people[i::k] for i in range(k)]


def oof(fam, d: CameraData, people, recipe, cfg, seeds: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold P(incorrect) on the app-view reps of ``people``; mean over seeds."""
    ps, ys = [], []
    for te in person_folds(people, k):
        tr = [q for q in people if q not in te]
        t = d.app.of(te)
        ps.append(np.mean([fam.predict(fam.fit(d, tr, recipe, cfg, s), t.x) for s in range(seeds)], 0))
        ys.append(t.y)
    return np.concatenate(ys), np.concatenate(ps)


def score(y, p) -> tuple[float, float]:
    m = metrics(y, p, 0.5)
    return round(m["balanced_accuracy"], 6), round(float(np.nan_to_num(m["auroc"], nan=0.5)), 6)


@dataclass
class Choice:
    recipe: dict
    cfg: dict
    threshold: float
    inner: tuple[float, float]


def select(fam, d: CameraData, people, seeds: int = 2, k: int = 3, log=print) -> Choice:
    """Recipe, settings and threshold from ``people`` only."""
    best = None
    for r in fam.recipes:
        y, p = oof(fam, d, people, r, fam.default, seeds, k)
        sc = score(y, p)
        log(f"    recipe {r}: bal_acc={sc[0]:.3f} auroc={sc[1]:.3f}")
        if best is None or sc > best[0]:
            best = (sc, r, fam.default, y, p)
    recipe = best[1]
    for c in fam.configs:
        if c == fam.default:
            continue
        y, p = oof(fam, d, people, recipe, c, seeds, k)
        sc = score(y, p)
        log(f"    config {c}: bal_acc={sc[0]:.3f} auroc={sc[1]:.3f}")
        if sc > best[0]:
            best = (sc, recipe, c, y, p)
    sc, recipe, cfg, y, p = best
    return Choice(recipe, cfg, choose_threshold(y, p), sc)


def fit_predict(fam, d: CameraData, people, ch_recipe, cfg, x, seeds: int) -> np.ndarray:
    return np.mean([fam.predict(fam.fit(d, people, ch_recipe, cfg, s), x) for s in range(seeds)], 0)


def load_camera_data(ex: str, holdout) -> CameraData:
    """All REHAB24-6 sources without the E3 ``holdout`` people, mirrored to the canonical side."""
    from rehab.canonical import canonical_side  # noqa: PLC0415
    from rehab.dataset import rehab24_blazepose_features, rehab24_mocap_features, uiprmd_features  # noqa: PLC0415

    def src(f):
        m = ~np.isin(f.subjects, list(holdout))
        return Source(canonical_side(f.x[m], ex, 3)[..., :45], f.y[m], f.subjects[m])

    return CameraData(app=src(rehab24_blazepose_features(ex)), cam17=src(rehab24_blazepose_features(ex, "17")),
                      cam18=src(rehab24_blazepose_features(ex, "18")), mocap=src(rehab24_mocap_features(ex)),
                      ui=src(uiprmd_features(ex, 3)))
