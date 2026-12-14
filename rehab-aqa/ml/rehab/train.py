"""TCN training with on-the-fly augmentation and early stopping (Phase 3.2)."""

from __future__ import annotations

import numpy as np

from rehab.augment import augment_batch
from rehab.dataset import zscore_fit
from rehab.models.adapters import FitResult, grid
from rehab.models.tcn import TCNConfig, build_tcn


def add_delta(x: np.ndarray, n0: int = 5) -> np.ndarray:
    """Append the change from the rep's own start pose as extra channels: C -> 2C."""
    x = np.asarray(x, np.float32)
    return np.concatenate([x, x - x[:, :n0].mean(1, keepdims=True)], -1)


def split_exercise(x: np.ndarray, n_exercises: int):
    """Joint model: the exercise one-hot rides along as the last ``n_exercises``
    channels (constant over time). Returns (sequence channels, one-hot [N, E])."""
    x = np.asarray(x, np.float32)
    if not n_exercises:
        return x, None
    return x[..., :-n_exercises], x[:, 0, -n_exercises:]


class TCNModel:
    def __init__(self, model, mean, std, delta: bool = False, n_exercises: int = 0):
        self.model, self.mean, self.std, self.delta = model, mean, std, delta
        self.n_exercises = n_exercises

    def predict(self, x_raw: np.ndarray) -> np.ndarray:
        x_raw, ex = split_exercise(x_raw, self.n_exercises)
        x = add_delta(x_raw) if self.delta else np.asarray(x_raw, np.float32)
        x = (x - self.mean) / self.std
        return np.asarray(self.model(x if ex is None else [x, ex], training=False)).reshape(-1)


def _bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


class TCNAdapter:
    name = "tcn"
    fixed_threshold = None

    def __init__(self, dims: int = 3, max_epochs: int = 150, patience: int = 30, batch_size: int = 16,
                 augment: bool = True, verbose: bool = False, delta: bool = False, grid_name: str = "v1",
                 n_exercises: int = 0):
        """``n_exercises`` > 0: joint model; the last n_exercises input channels are the
        exercise one-hot, fed to the head after pooling (proposal V-D)."""
        self.delta, self.grid_name, self.n_exercises = delta, grid_name, n_exercises
        self.dims, self.max_epochs, self.patience = dims, max_epochs, patience
        self.batch_size, self.augment, self.verbose = batch_size, augment, verbose

    def configs(self, small: bool = False) -> list[dict]:
        if small:
            return [dict(filters=64, kernel_size=7, dropout=0.2, lr=3e-3)]
        if self.grid_name == "v2":
            # Smaller, more regularised nets: the 102-180 reps per exercise overfit the v1 grid.
            return grid(filters=(24, 48), kernel_size=(7,), dropout=(0.3, 0.5), lr=(1e-3,))
        if self.grid_name == "v3":  # v2 with the kernel size tuned too (proposal V-D model selection)
            return grid(filters=(24, 48), kernel_size=(5, 7, 9), dropout=(0.3, 0.5), lr=(1e-3,))
        # 8 configs: kernel fixed at 7 (receptive field 97 covers the whole repetition).
        return grid(filters=(32, 64), kernel_size=(7,), dropout=(0.1, 0.3), lr=(1e-3, 3e-3))

    def fit(self, x, y, cfg, seed, x_val=None, y_val=None, epochs=None, target=None) -> FitResult:
        """``target``: optional soft training targets (distillation); class weights and
        early stopping still use the hard labels ``y`` / ``y_val``."""
        import keras  # noqa: PLC0415

        from rehab.config import set_seed  # noqa: PLC0415

        set_seed(seed)
        keras.utils.set_random_seed(seed)
        rng = np.random.default_rng(seed)
        x, ex = split_exercise(x, self.n_exercises)
        if x_val is not None:
            x_val, ex_val = split_exercise(x_val, self.n_exercises)
        y = np.asarray(y, np.float32)
        t = y if target is None else np.asarray(target, np.float32)
        mean, std = zscore_fit(add_delta(x) if self.delta else x)
        n_epochs = epochs or self.max_epochs
        steps = int(np.ceil(len(x) / self.batch_size)) * n_epochs

        model = build_tcn(TCNConfig(n_channels=mean.shape[-1], filters=cfg["filters"], kernel_size=cfg["kernel_size"],
                                    dropout=cfg["dropout"], n_exercises=self.n_exercises))
        sched = keras.optimizers.schedules.CosineDecay(cfg["lr"], decay_steps=max(steps, 1))
        model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=1e-4), loss="binary_crossentropy")

        pos = y.mean()
        cw = {0: 0.5 / max(1 - pos, 1e-6), 1: 0.5 / max(pos, 1e-6)}
        prep = add_delta if self.delta else (lambda a: np.asarray(a, np.float32))
        xv = None if x_val is None else (prep(x_val) - mean) / std
        if xv is not None and ex is not None:
            xv = [xv, ex_val]
        best, best_epoch, best_w, wait = np.inf, n_epochs, None, 0
        for ep in range(1, n_epochs + 1):
            order = rng.permutation(len(x))
            for i in range(0, len(x), self.batch_size):
                b = order[i:i + self.batch_size]
                xb = augment_batch(x[b], rng, dims=self.dims) if self.augment else x[b]
                xb = (prep(xb) - mean) / std
                sw = np.where(y[b] == 1, cw[1], cw[0]).astype(np.float32)
                model.train_on_batch(xb if ex is None else [xb, ex[b]], t[b], sample_weight=sw)
            if xv is not None:
                loss = _bce(np.asarray(y_val), np.asarray(model(xv, training=False)).reshape(-1))
                if loss < best - 1e-4:
                    best, best_epoch, best_w, wait = loss, ep, model.get_weights(), 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if best_w is not None:
            model.set_weights(best_w)
        return FitResult(TCNModel(model, mean, std, self.delta, self.n_exercises),
                         best_epoch=best_epoch if xv is not None else n_epochs)

    def predict(self, fit: FitResult, x) -> np.ndarray:
        return fit.model.predict(x)

    def finetune(self, base: FitResult, x, y, seed, epochs: int = 30, lr: float = 3e-4) -> FitResult:
        """Continue training a fitted TCN on new data (E2b fine-tuning). Keeps the base
        model's z-score, so the input scaling matches what it was trained on."""
        import keras  # noqa: PLC0415

        keras.utils.set_random_seed(seed)
        rng = np.random.default_rng(seed)
        bm = base.model
        model = keras.models.clone_model(bm.model)
        model.set_weights(bm.model.get_weights())
        steps = int(np.ceil(len(x) / self.batch_size)) * epochs
        sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=max(steps, 1))
        model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=1e-4), loss="binary_crossentropy")
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        pos = y.mean()
        cw = {0: 0.5 / max(1 - pos, 1e-6), 1: 0.5 / max(pos, 1e-6)}
        prep = add_delta if bm.delta else (lambda a: np.asarray(a, np.float32))
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for i in range(0, len(x), self.batch_size):
                b = order[i:i + self.batch_size]
                xb = augment_batch(x[b], rng, dims=self.dims) if self.augment else x[b]
                sw = np.where(y[b] == 1, cw[1], cw[0]).astype(np.float32)
                model.train_on_batch((prep(xb) - bm.mean) / bm.std, y[b], sample_weight=sw)
        return FitResult(TCNModel(model, bm.mean, bm.std, bm.delta), best_epoch=epochs)
