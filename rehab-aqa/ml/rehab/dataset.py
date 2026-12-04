"""Preprocessed feature arrays per exercise, cached on disk.

Raw (not z-scored) features are cached; z-scoring uses statistics from each
fold's *training* people only, so it happens inside the CV loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rehab.config import DATA_DIR
from rehab.io_uiprmd import Fold, load_uiprmd
from rehab.joint_maps import UIPRMD_KINECT_22, select
from rehab.preprocess import preprocess_rep, to_canonical
from rehab.spec import build_spec

CACHE_DIR = DATA_DIR / "cache"


@dataclass
class FeatureSet:
    exercise: str
    x: np.ndarray          # [N, 100, C] raw features
    y: np.ndarray          # [N] 1 = incorrect
    subjects: np.ndarray   # [N] str
    rep_ids: np.ndarray    # [N] str
    folds: list[Fold]
    dims: int

    @property
    def n_pos(self) -> int:
        return 12 * self.dims


def uiprmd_features(exercise: str, dims: int = 3, refresh: bool = False) -> FeatureSet:
    spec = build_spec(dims=dims)
    ds = load_uiprmd(exercise, verify=False)
    path = CACHE_DIR / f"uiprmd_{exercise}_d{dims}_v{spec['version']}.npz"
    if path.exists() and not refresh:
        z = np.load(path, allow_pickle=False)
        x = z["x"]
    else:
        feats = []
        for r in ds.reps:
            j = to_canonical(select(r.joints, UIPRMD_KINECT_22), "uiprmd_kinect")
            res = preprocess_rep(j, spec, zscore=False)
            if res.reject_reason:
                raise RuntimeError(f"{r.rep_id} rejected: {res.reject_reason}")
            feats.append(res.raw_features)
        x = np.stack(feats).astype(np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x=x)
    return FeatureSet(
        exercise=exercise,
        x=x,
        y=ds.labels,
        subjects=ds.subjects,
        rep_ids=np.array([r.rep_id for r in ds.reps]),
        folds=ds.folds,
        dims=dims,
    )


def select_channels(x: np.ndarray, dims: int, feature_set: str) -> np.ndarray:
    """Ablation views: 'both' (default), 'positions', 'angles'."""
    n_pos = 12 * dims
    if feature_set == "both":
        return x
    if feature_set == "positions":
        return x[..., :n_pos]
    if feature_set == "angles":
        return x[..., n_pos:]
    raise ValueError(feature_set)


def zscore_fit(x_train: np.ndarray, min_std: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    flat = x_train.reshape(-1, x_train.shape[-1])
    return flat.mean(0).astype(np.float32), np.maximum(flat.std(0), min_std).astype(np.float32)


# ----------------------------------------------------------------------------- REHAB24-6


@dataclass
class Rehab24Set:
    exercise: str
    source: str             # "mocap" | "blazepose"
    x: np.ndarray           # [N, 100, 45] raw features (accepted reps only)
    extra: np.ndarray       # [N, 100, 9] head + toes (rehab.extra_joints)
    y: np.ndarray           # [N] 1 = incorrect
    subjects: np.ndarray    # [N]
    rep_ids: np.ndarray     # [N]
    folds: list[Fold]       # leave-one-subject-out
    rejected: dict[str, str]  # rep_id -> reject reason (reps left out)
    dims: int = 3


def loso_folds(subjects: np.ndarray) -> list[Fold]:
    idx = np.arange(len(subjects))
    return [Fold(k, idx[subjects != s], idx[subjects == s], (str(s),))
            for k, s in enumerate(sorted(set(subjects.tolist())))]


def rehab24_mocap_features(exercise: str, refresh: bool = False) -> Rehab24Set:
    """REHAB24-6 mocap skeletons through the same pipeline as UI-PRMD (E2a ceiling)."""
    from rehab.extra_joints import extra_features  # noqa: PLC0415
    from rehab.io_rehab24 import load_segmentation, mocap_window  # noqa: PLC0415

    spec = build_spec(dims=3)
    path = CACHE_DIR / f"rehab24_{exercise}_mocap_v{spec['version']}.npz"
    rows = [r for r in load_segmentation() if r.exercise == exercise]
    if path.exists() and not refresh:
        z = np.load(path, allow_pickle=False)
        keep = set(z["rep_ids"].tolist())
        rej = dict(zip(z["rej_ids"].tolist(), z["rej_reasons"].tolist()))
        rows = [r for r in rows if r.rep_id in keep]
        x, extra = z["x"], z["extra"]
    else:
        feats, extras, kept, rej = [], [], [], {}
        hz = spec["target_hz"]
        for r in rows:
            j, n_pad, e = mocap_window(r, spec["pre_pad_frames"], with_extra=True)
            res = preprocess_rep(j, spec, start_ms=n_pad * 1000.0 / hz, zscore=False)
            if res.reject_reason:
                rej[r.rep_id] = res.reject_reason
                continue
            feats.append(res.raw_features)
            extras.append(extra_features(j, e, spec, n_pad=n_pad))
            kept.append(r)
        rows = kept
        x, extra = np.stack(feats).astype(np.float32), np.stack(extras).astype(np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x=x, extra=extra, rep_ids=np.array([r.rep_id for r in rows]),
                            rej_ids=np.array(list(rej), dtype=str), rej_reasons=np.array(list(rej.values()), dtype=str))
    subjects = np.array([r.subject for r in rows])
    return Rehab24Set(exercise, "mocap", x, extra, np.array([r.label for r in rows]), subjects,
                      np.array([r.rep_id for r in rows]), loso_folds(subjects), rej)


def rehab24_blazepose_features(exercise: str, camera: str = "app", refresh: bool = False,
                               dims: int = 3) -> Rehab24Set:
    """REHAB24-6 BlazePose landmarks (scripts/20_extract_blazepose.py) through the same pipeline.

    ``camera``: "app" = the camera matching the app's placement advice
    (rehab.io_rehab24.camera_for), or "17" / "18". Confidence = BlazePose visibility;
    frames without a detected pose count as missing, so the app's gap and reject
    rules apply unchanged, with the per-exercise quality groups. Extra landmarks: nose
    (head), left/right foot index (toes).
    """
    from rehab.extra_joints import BLAZEPOSE_EXTRA, EXTRA, extra_features  # noqa: PLC0415
    from rehab.io_rehab24 import REHAB24_DIR, camera_for, load_segmentation, video_path  # noqa: PLC0415
    from rehab.joint_maps import BLAZEPOSE_33  # noqa: PLC0415
    from rehab.preprocess import fill_gaps, missing_mask  # noqa: PLC0415

    spec = build_spec(dims=dims)
    quality = spec["exercises"][exercise]["quality"]
    d = "" if dims == 3 else f"_d{dims}"
    path = CACHE_DIR / f"rehab24_{exercise}_blazepose_cam{camera}_v{spec['version']}_q_z{spec['z_scale']}{d}.npz"
    rows = [r for r in load_segmentation() if r.exercise == exercise]
    if path.exists() and not refresh:
        z = np.load(path, allow_pickle=False)
        keep = set(z["rep_ids"].tolist())
        rej = dict(zip(z["rej_ids"].tolist(), z["rej_reasons"].tolist()))
        rows = [r for r in rows if r.rep_id in keep]
        x, extra = z["x"], z["extra"]
    else:
        shared_idx = list(BLAZEPOSE_33["shared"])
        extra_idx = [BLAZEPOSE_EXTRA[e] for e in EXTRA]
        pad = spec["pre_pad_frames"]
        feats, extras, kept, rej = [], [], [], {}
        for r in rows:
            cam = camera_for(r) if camera == "app" else int(camera)
            v = video_path(r, cam)
            npz = REHAB24_DIR / "blazepose" / v.parent.name / (
                v.name.replace("-30fps", "").replace("-transposed", "").replace(".mp4", ".npz"))
            z = np.load(npz)
            lm, t_ms, wh = z["lm"], z["t_ms"], tuple(z["wh"].tolist())
            a = max(0, r.first_frame - pad)
            b = min(len(lm), r.last_frame + 1)
            w = lm[a:b]
            conf = np.nan_to_num(w[:, shared_idx, 3], nan=0.0)
            xyz = to_canonical(np.nan_to_num(w[:, shared_idx + extra_idx, :3], nan=0.0), "mediapipe", image_wh=wh,
                               z_scale=spec["z_scale"])
            tt = t_ms[a:b]
            start_ms = float(t_ms[r.first_frame]) if r.first_frame < len(t_ms) else None
            res = preprocess_rep(xyz[:, :12], spec, conf=conf, t_ms=tt, start_ms=start_ms, zscore=False,
                                 quality=quality)
            if res.reject_reason:
                rej[r.rep_id] = res.reject_reason
                continue
            # Extra landmarks: same gap filling (driven by the 12 shared joints), then same frame.
            miss = missing_mask(conf, len(w), spec["conf_threshold"], quality)
            filled, _, _ = fill_gaps(xyz.reshape(len(w), -1), miss, spec["max_gap_frames"], spec["max_missing_frac"])
            filled = filled.reshape(len(w), -1, 3)
            if dims == 3:
                extras.append(extra_features(filled[:, :12], filled[:, 12:], spec, n_pad=r.first_frame - a))
            else:  # head / toes are only used in 3D
                extras.append(np.zeros((spec["out_frames"], 9), np.float32))
            feats.append(res.raw_features)
            kept.append(r)
        rows = kept
        x = np.stack(feats).astype(np.float32)
        extra = np.stack(extras).astype(np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x=x, extra=extra, rep_ids=np.array([r.rep_id for r in rows]),
                            rej_ids=np.array(list(rej), dtype=str), rej_reasons=np.array(list(rej.values()), dtype=str))
    subjects = np.array([r.subject for r in rows])
    return Rehab24Set(exercise, "blazepose", x, extra, np.array([r.label for r in rows]), subjects,
                      np.array([r.rep_id for r in rows]), loso_folds(subjects), rej, dims)
