"""Uniform fit/predict interface so every model goes through the same nested CV."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from rehab.baselines.rules import THRESHOLD as RULE_THRESHOLD
from rehab.baselines.rules import fit_rules
from rehab.baselines.summary import summary_features


@dataclass
class FitResult:
    model: object
    best_epoch: int | None = None
    extra: dict = field(default_factory=dict)


def grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


class RulesAdapter:
    name = "rules"
    fixed_threshold = RULE_THRESHOLD  # the rule's own decision; no threshold tuning

    def configs(self, small: bool = False) -> list[dict]:
        return grid(n_rules=(2, 3), pct=(5.0,)) if small else grid(n_rules=(1, 2, 3), pct=(2.5, 5.0, 10.0))

    def fit(self, x, y, cfg, seed, x_val=None, y_val=None, epochs=None) -> FitResult:
        return FitResult(fit_rules(x, y, **cfg))

    def predict(self, fit: FitResult, x) -> np.ndarray:
        return fit.model.score(x)


class RFAdapter:
    name = "random_forest"
    fixed_threshold = None

    def configs(self, small: bool = False) -> list[dict]:
        if small:
            return grid(max_depth=(None,), min_samples_leaf=(2,))
        return grid(max_depth=(None, 4, 8), min_samples_leaf=(1, 3, 5))

    def fit(self, x, y, cfg, seed, x_val=None, y_val=None, epochs=None) -> FitResult:
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1, **cfg)
        rf.fit(summary_features(x), y)
        return FitResult(rf)

    def predict(self, fit: FitResult, x) -> np.ndarray:
        return fit.model.predict_proba(summary_features(x))[:, 1]


def _tree_model(name: str, seed: int):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier  # noqa: PLC0415

    if name == "rf":
        return RandomForestClassifier(500, class_weight="balanced", random_state=seed, n_jobs=-1)
    if name == "et":
        return ExtraTreesClassifier(1000, class_weight="balanced", max_features="sqrt", random_state=seed,
                                    n_jobs=-1)
    if name == "lgbm":
        from lightgbm import LGBMClassifier  # noqa: PLC0415

        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=5,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.3, class_weight="balanced",
                              random_state=seed, verbose=-1, n_jobs=4)
    # Size-capped trees for the phone (JSON export + Dart evaluator): 100 trees of depth
    # <= 8 is at most 100 * 511 = 51,100 nodes, inside the 80,000-parameter budget.
    if name == "et_s":
        return ExtraTreesClassifier(100, max_depth=8, class_weight="balanced", max_features="sqrt",
                                    random_state=seed, n_jobs=2)
    if name == "rf_s":
        return RandomForestClassifier(100, max_depth=8, class_weight="balanced", random_state=seed, n_jobs=2)
    if name == "et+lgbm":
        return VotingClassifier([(m, _tree_model(m, seed)) for m in ("et", "lgbm")], voting="soft")
    raise ValueError(name)


class FeatureTreeAdapter:
    """Per-rep feature vector (:mod:`rehab.rep_features`) + tree ensemble.

    The feature set and the model are both hyperparameters, so nested CV picks
    them inside each outer fold from the training people only.
    """

    name = "feature_trees"
    fixed_threshold = None

    # Input channels 0..44 are the 45 main channels; when extra landmarks are
    # appended (rehab.extra_joints, 3 joints x 3), 45..47 = head, 48..53 = toes.
    EXTRA_COLS = {"none": [], "head": [45, 46, 47], "toes": list(range(48, 54)), "head+toes": list(range(45, 54))}

    def __init__(self, feature_sets=("stats", "delta", "stats+delta"), models=("rf", "et", "lgbm", "et+lgbm"),
                 extras=("none",)):
        self.feature_sets, self.models, self.extras = tuple(feature_sets), tuple(models), tuple(extras)

    def configs(self, small: bool = False) -> list[dict]:
        if small:
            return grid(features=("delta",), model=("rf",), extra=("none",))
        return grid(features=self.feature_sets, model=self.models, extra=self.extras)

    def _feats(self, x, cfg) -> np.ndarray:
        from rehab.rep_features import rep_features  # noqa: PLC0415

        x = np.asarray(x)
        n_main = min(45, x.shape[-1])  # 45 channels in 3D, 33 in 2D (no extras in 2D)
        cols = list(range(n_main)) + self.EXTRA_COLS[cfg.get("extra", "none")]
        return rep_features(np.asarray(x)[..., cols], cfg["features"])

    def fit(self, x, y, cfg, seed, x_val=None, y_val=None, epochs=None) -> FitResult:
        m = _tree_model(cfg["model"], seed)
        m.fit(self._feats(x, cfg), y)
        return FitResult(m, extra={"cfg": cfg})

    def predict(self, fit: FitResult, x) -> np.ndarray:
        return fit.model.predict_proba(self._feats(x, fit.extra["cfg"]))[:, 1]


class SmallTreeAdapter(FeatureTreeAdapter):
    """Deployable fallback (README decision): size-capped trees on the 45 app channels."""

    name = "small_trees"

    def __init__(self, extras=("none",)):
        super().__init__(feature_sets=("stats", "delta", "stats+delta"), models=("et_s", "rf_s"), extras=extras)


def tree_nodes(model) -> int:
    """Total decision-tree nodes of a fitted forest (the size that ships)."""
    return int(sum(e.tree_.node_count for e in model.estimators_))
