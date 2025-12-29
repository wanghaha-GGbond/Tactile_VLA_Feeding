"""Force/torque feature engineering for slip prediction.

This module turns per-step signals into windowed feature vectors suitable for
classical ML or as additional inputs alongside a Transformer.

Inputs expected (per episode):
- tactile_force: (T, 6) = [Lx, Ly, Lz, Rx, Ry, Rz]
- joint_torque: (T, 7)
- label: (T,) 0/1 slip label per step

Outputs:
- X: (N, D) feature matrix for N windows
- y: (N,) 0/1 labels (optionally shifted into the future)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowFeatureConfig:
    window: int = 64
    stride: int = 16
    contact_force_thresh: float = 0.01
    label_mode: str = "last"  # last|majority|future_any
    predict_horizon: int = 0  # lookahead steps for future_any, or shift for last


def _validate_episode_arrays(tactile_force: np.ndarray, joint_torque: np.ndarray, label: np.ndarray) -> int:
    tactile_force = np.asarray(tactile_force)
    joint_torque = np.asarray(joint_torque)
    label = np.asarray(label)

    if tactile_force.ndim != 2 or tactile_force.shape[1] != 6:
        raise ValueError(f"tactile_force must be (T,6), got {tactile_force.shape}")
    if joint_torque.ndim != 2 or joint_torque.shape[1] != 7:
        raise ValueError(f"joint_torque must be (T,7), got {joint_torque.shape}")
    if label.ndim != 1:
        raise ValueError(f"label must be (T,), got {label.shape}")

    T = tactile_force.shape[0]
    if joint_torque.shape[0] != T or label.shape[0] != T:
        raise ValueError("All episode arrays must have same length T")
    return int(T)


def _stats_1d(x: np.ndarray) -> np.ndarray:
    # Basic robust set; keep it small + stable.
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros(8, dtype=np.float64)
    mean = x.mean()
    std = x.std()
    mn = x.min()
    mx = x.max()
    abs_mean = np.abs(x).mean()
    rms = np.sqrt((x * x).mean())
    p10 = np.percentile(x, 10)
    p90 = np.percentile(x, 90)
    return np.array([mean, std, mn, mx, abs_mean, rms, p10, p90], dtype=np.float64)


def _diff_stats_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return np.zeros(4, dtype=np.float64)
    dx = np.diff(x)
    return np.array([
        dx.mean(),
        dx.std(),
        np.abs(dx).mean(),
        np.sqrt((dx * dx).mean()),
    ], dtype=np.float64)


def _run_length_stats(mask: np.ndarray) -> np.ndarray:
    """Return run-length stats for a boolean 1D mask.

    Features: [num_runs, longest_run, mean_run, frac_true]
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return np.zeros(4, dtype=np.float64)

    frac = float(mask.mean())
    # Find runs of True.
    padded = np.pad(mask.astype(np.int8), (1, 1), mode="constant")
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    lengths = ends - starts
    if lengths.size == 0:
        return np.array([0.0, 0.0, 0.0, frac], dtype=np.float64)
    return np.array([
        float(lengths.size),
        float(lengths.max()),
        float(lengths.mean()),
        frac,
    ], dtype=np.float64)


def windowed_slip_features(
    tactile_force: np.ndarray,
    joint_torque: np.ndarray,
    label: np.ndarray,
    cfg: WindowFeatureConfig = WindowFeatureConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute windowed features + labels for one episode."""

    T = _validate_episode_arrays(tactile_force, joint_torque, label)
    tactile_force = np.asarray(tactile_force, dtype=np.float64)
    joint_torque = np.asarray(joint_torque, dtype=np.float64)
    label = np.asarray(label, dtype=np.int64)

    if cfg.window <= 0 or cfg.stride <= 0:
        raise ValueError("window and stride must be positive")
    if cfg.predict_horizon < 0:
        raise ValueError("predict_horizon must be >= 0")

    # Contact proxies.
    left = tactile_force[:, 0:3]
    right = tactile_force[:, 3:6]
    left_mag = np.linalg.norm(left, axis=1)
    right_mag = np.linalg.norm(right, axis=1)
    contact_force = left_mag + right_mag
    in_contact = contact_force > float(cfg.contact_force_thresh)

    # Precompute aggregate signals.
    force_mag6 = np.linalg.norm(tactile_force, axis=1)
    torque_mag7 = np.linalg.norm(joint_torque, axis=1)

    # Window iteration
    # For future_any, we need cfg.predict_horizon steps after the window.
    # For last, we need the single step at (end-1+predict_horizon).
    max_start = T - cfg.window - cfg.predict_horizon
    if max_start < 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    feats = []
    ys = []

    for start in range(0, max_start + 1, cfg.stride):
        end = start + cfg.window
        w_force = tactile_force[start:end]
        w_torque = joint_torque[start:end]
        w_label = label[start:end]
        w_contact = in_contact[start:end]
        w_contact_force = contact_force[start:end]

        # Labeling
        # - last:        y = slip at (end-1 + predict_horizon)
        # - majority:    y = majority slip within the window
        # - future_any:  y = any slip within the next K steps after window end, K=predict_horizon
        if cfg.label_mode == "last":
            tgt_idx = end - 1 + cfg.predict_horizon
            if tgt_idx >= T:
                break
            y = int(label[tgt_idx])
        elif cfg.label_mode == "majority":
            y = int((w_label.mean() >= 0.5))
        elif cfg.label_mode == "future_any":
            K = int(cfg.predict_horizon)
            if K <= 0:
                raise ValueError("future_any requires predict_horizon (lookahead K) > 0")
            future_end = min(T, end + K)
            y = int(np.any(label[end:future_end] == 1))
        else:
            raise ValueError("label_mode must be one of: last|majority|future_any")

        f = []

        # Contact stats
        f.append(_run_length_stats(w_contact))
        f.append(_stats_1d(w_contact_force))
        f.append(_diff_stats_1d(w_contact_force))

        # Force channel stats (6) + derivatives
        for c in range(6):
            f.append(_stats_1d(w_force[:, c]))
            f.append(_diff_stats_1d(w_force[:, c]))

        # Force magnitudes
        f.append(_stats_1d(force_mag6[start:end]))
        f.append(_diff_stats_1d(force_mag6[start:end]))
        f.append(_stats_1d(left_mag[start:end]))
        f.append(_stats_1d(right_mag[start:end]))

        # Torque channel stats (7) + derivatives
        for j in range(7):
            f.append(_stats_1d(w_torque[:, j]))
            f.append(_diff_stats_1d(w_torque[:, j]))

        # Torque magnitude
        f.append(_stats_1d(torque_mag7[start:end]))
        f.append(_diff_stats_1d(torque_mag7[start:end]))

        feat_vec = np.concatenate(f, axis=0).astype(np.float32)
        feats.append(feat_vec)
        ys.append(y)

    X = np.stack(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    return X, y


def feature_dim(cfg: WindowFeatureConfig = WindowFeatureConfig()) -> int:
    """Return dimensionality of feature vector for a window."""
    # Must match windowed_slip_features ordering.
    dim = 0
    dim += 4  # run_length_stats
    dim += 8  # stats contact_force
    dim += 4  # diff stats contact_force
    dim += 6 * (8 + 4)  # force channels
    dim += (8 + 4)  # force_mag6
    dim += 8 + 8  # left_mag stats + right_mag stats
    dim += 7 * (8 + 4)  # torque channels
    dim += (8 + 4)  # torque_mag
    return int(dim)
