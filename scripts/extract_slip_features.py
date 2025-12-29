#!/usr/bin/env python
"""Extract force/torque slip features from an HDF5 dataset.

Outputs a single `.npz` containing:
- X: (N, D) float32 window features
- y: (N,) int64 labels (optionally shifted by horizon)
- episode_id: (N,) int64 mapping window -> episode index
- start_step: (N,) int64 mapping window -> start step within episode

Example:
  python scripts/extract_slip_features.py \
    --input /tmp/ik_multi_test.hdf5 \
    --output /tmp/ik_multi_features.npz \
    --window 64 --stride 16 \
    --contact-thresh 0.01 \
        --label-mode future_any \
        --lookahead 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.slip_features import WindowFeatureConfig, feature_dim, windowed_slip_features


def _iter_episodes(f: h5py.File):
    if "episodes" in f:
        grp = f["episodes"]
        for ep_name in sorted(grp.keys()):
            yield ep_name, grp[ep_name]
    else:
        for k in sorted([k for k in f.keys() if k.startswith("episode_")]):
            yield k, f[k]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Extract slip features from HDF5")
    p.add_argument("--input", "-i", required=True, help="Input HDF5 path")
    p.add_argument("--output", "-o", required=True, help="Output .npz path")

    p.add_argument("--window", type=int, default=64)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--contact-thresh", type=float, default=0.01)
    p.add_argument("--label-mode", choices=["last", "majority", "future_any"], default="future_any")
    p.add_argument("--lookahead", type=int, default=30, help="For future_any: predict slip within next K steps")
    p.add_argument(
        "--predict-horizon",
        type=int,
        default=None,
        help="Alias of --lookahead (kept for compatibility)",
    )

    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--print-stats", action="store_true", help="Print dataset/window stats")

    args = p.parse_args(argv)

    lookahead = int(args.lookahead)
    if args.predict_horizon is not None:
        lookahead = int(args.predict_horizon)

    cfg = WindowFeatureConfig(
        window=int(args.window),
        stride=int(args.stride),
        contact_force_thresh=float(args.contact_thresh),
        label_mode=str(args.label_mode),
        predict_horizon=lookahead,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    Xs = []
    ys = []
    ep_ids = []
    starts = []

    with h5py.File(args.input, "r") as f:
        episodes = list(_iter_episodes(f))
        if args.max_episodes is not None:
            episodes = episodes[: int(args.max_episodes)]

        for ep_idx, (ep_name, g) in enumerate(episodes):
            tactile = g["tactile_force"][:]
            torque = g["joint_torque"][:]
            label = g["label"][:]

            X, y = windowed_slip_features(tactile, torque, label, cfg)
            if X.size == 0:
                continue

            n = X.shape[0]
            Xs.append(X)
            ys.append(y)
            ep_ids.append(np.full((n,), ep_idx, dtype=np.int64))
            starts.append(np.arange(0, n * cfg.stride, cfg.stride, dtype=np.int64))

    if not Xs:
        raise SystemExit("No windows extracted (check window/stride/horizon vs episode lengths)")

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    ep_all = np.concatenate(ep_ids, axis=0)
    st_all = np.concatenate(starts, axis=0)

    np.savez_compressed(
        out_path,
        X=X_all.astype(np.float32),
        y=y_all.astype(np.int64),
        episode_id=ep_all,
        start_step=st_all,
        window=np.int64(cfg.window),
        stride=np.int64(cfg.stride),
        contact_thresh=np.float32(cfg.contact_force_thresh),
        label_mode=np.array(cfg.label_mode),
        predict_horizon=np.int64(cfg.predict_horizon),
        feature_dim=np.int64(X_all.shape[1]),
    )

    if args.print_stats:
        pos = int((y_all == 1).sum())
        neg = int((y_all == 0).sum())
        print(f"Saved: {out_path}")
        print(f"X: {X_all.shape}  y: {y_all.shape}  D={X_all.shape[1]} (expected {feature_dim(cfg)})")
        print(f"label=1: {pos} ({pos/len(y_all)*100:.1f}%)  label=0: {neg} ({neg/len(y_all)*100:.1f}%)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
