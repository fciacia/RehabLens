"""Distillation of the v3 feature-tree model (teacher) into the TCN (student), M3.

The student is the deployable TCN v2 (canonical side + delta channels, < 80k params,
TFLite). It trains on ``alpha * y + (1 - alpha) * p_teacher``, where ``p_teacher`` is
the teacher's **out-of-fold** probability for each training rep: the teacher is refit
with GroupKFold by person inside the student's own training set, so no rep gets a
teacher score from a model that saw that person. The teacher's config is fixed per
outer fold to the one v3's nested CV chose for that fold (training people only).

The student sees only the 45 main channels (the app's current input); the teacher may
also use the head / toe channels 45..53.
"""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.model_selection import GroupKFold

from rehab.models.adapters import FeatureTreeAdapter, FitResult, grid
from rehab.train import TCNAdapter

N_MAIN = 45


class DistillTCNAdapter(TCNAdapter):
    name = "tcn_distill"
    needs_groups = True

    def __init__(self, teacher_cfg: dict, k_teacher: int = 5, **kw):
        kw.setdefault("delta", True)
        kw.setdefault("grid_name", "v2")
        super().__init__(**kw)
        self.teacher_cfg, self.k_teacher = dict(teacher_cfg), k_teacher
        self.teacher = FeatureTreeAdapter()
        self._cache: dict[str, np.ndarray] = {}

    def configs(self, small: bool = False) -> list[dict]:
        if small:
            return [dict(filters=24, kernel_size=7, dropout=0.3, lr=1e-3, alpha=0.5)]
        # alpha = weight of the true label; 1 - alpha = weight of the teacher.
        return grid(filters=(24, 48), kernel_size=(7,), dropout=(0.3,), lr=(1e-3,), alpha=(0.2, 0.5))

    def teacher_oof(self, x, y, groups, seed: int = 0) -> np.ndarray:
        key = hashlib.sha1(np.ascontiguousarray(x).tobytes() + np.asarray(groups).astype(str).tobytes()
                           + str(seed).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        k = min(self.k_teacher, len(np.unique(groups)))
        p = np.zeros(len(x))
        for tr, va in GroupKFold(n_splits=k).split(x, groups=groups):
            fit = self.teacher.fit(x[tr], y[tr], self.teacher_cfg, seed)
            p[va] = self.teacher.predict(fit, x[va])
        self._cache[key] = p
        return p

    def fit(self, x, y, cfg, seed, x_val=None, y_val=None, epochs=None, groups=None) -> FitResult:
        if groups is None:
            raise ValueError("distillation needs the person of each training rep")
        x, y = np.asarray(x), np.asarray(y, np.float32)
        p_t = self.teacher_oof(x, y, groups, seed)
        target = cfg["alpha"] * y + (1 - cfg["alpha"]) * p_t
        xv = None if x_val is None else np.asarray(x_val)[..., :N_MAIN]
        fit = super().fit(x[..., :N_MAIN], y, cfg, seed, x_val=xv, y_val=y_val, epochs=epochs, target=target)
        fit.extra = {**(fit.extra or {}), "teacher_train_acc": float(((p_t >= 0.5) == y).mean())}
        return fit

    def predict(self, fit: FitResult, x) -> np.ndarray:
        return fit.model.predict(np.asarray(x)[..., :N_MAIN])
