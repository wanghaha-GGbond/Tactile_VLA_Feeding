from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetConfig:
    window_size: int = 32
    stride: int = 4
    label_mode: str = "future_any"  # last|future_any
    lookahead: int = 30
    image_mode: str = "last"  # last


class Hdf5SlipWindowDataset(Dataset):
    """Sliding-window dataset over an episode-based HDF5.

    Expected HDF5 layout:
      /episodes/<episode_id>/{timestamp,image,tactile_force,joint_torque,label}
    """

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        split_ratio: float = 0.8,
        cfg: Optional[DatasetConfig] = None,
        image_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        seed: int = 0,
    ):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if cfg is None:
            cfg = DatasetConfig()
        if cfg.window_size <= 1:
            raise ValueError("window_size must be > 1")
        if cfg.stride <= 0:
            raise ValueError("stride must be > 0")
        if cfg.label_mode not in {"last", "future_any"}:
            raise ValueError("label_mode must be 'last' or 'future_any'")
        if cfg.label_mode == "future_any" and cfg.lookahead <= 0:
            raise ValueError("lookahead must be > 0 for future_any")

        self.hdf5_path = str(hdf5_path)
        self.split = split
        self.cfg = cfg
        self.image_transform = image_transform
        self.seed = int(seed)

        self.episodes: list[str] = []

        self.indices: list[tuple[str, int]] = []  # (episode_key, end_idx_exclusive)

        # Per-worker handle (do NOT open in __init__ for DataLoader multiprocess)
        self._h5 = None

        # Build index mapping (lightweight: just shapes)
        import h5py

        with h5py.File(self.hdf5_path, "r") as f:
            if "episodes" not in f:
                raise KeyError("HDF5 missing top-level group: 'episodes'")
            episodes = sorted(list(f["episodes"].keys()))
            if not episodes:
                raise ValueError("No episodes found in HDF5")

            # deterministic split
            rng = np.random.RandomState(self.seed)
            rng.shuffle(episodes)
            split_idx = int(len(episodes) * float(split_ratio))
            ep_list = episodes[:split_idx] if split == "train" else episodes[split_idx:]
            self.episodes = list(ep_list)

            for ep in ep_list:
                g = f["episodes"][ep]
                if "label" not in g:
                    continue
                ep_len = int(g["label"].shape[0])

                # end_idx_exclusive is aligned with python slicing.
                # window covers [end-window : end)
                min_end = self.cfg.window_size
                if self.cfg.label_mode == "future_any":
                    # need label availability for [end-1 : end-1+lookahead)
                    # end can go up to ep_len - lookahead
                    max_end = ep_len - self.cfg.lookahead
                else:
                    max_end = ep_len

                if max_end <= min_end:
                    continue

                for end in range(min_end, max_end + 1, self.cfg.stride):
                    self.indices.append((ep, end))

        if not self.indices:
            raise ValueError("No valid windows found (check window/stride/lookahead)")

    def __len__(self) -> int:
        return len(self.indices)

    def _open_h5(self):
        if self._h5 is not None:
            return
        import h5py

        # Try SWMR for safer concurrent reads; fall back if unsupported.
        try:
            self._h5 = h5py.File(self.hdf5_path, "r", libver="latest", swmr=True)
        except Exception:
            self._h5 = h5py.File(self.hdf5_path, "r")

    def __getstate__(self):
        # Prevent pickling open h5 handle
        state = dict(self.__dict__)
        state["_h5"] = None
        return state

    def __getitem__(self, idx: int):
        self._open_h5()
        ep, end = self.indices[idx]
        start = end - self.cfg.window_size

        g = self._h5["episodes"][ep]

        force = g["tactile_force"][start:end]  # (W,6)
        torque = g["joint_torque"][start:end]  # (W,7)
        tactile_seq = np.concatenate([force, torque], axis=-1).astype(np.float32)  # (W,13)
        tactile = torch.from_numpy(tactile_seq)

        # Image: last frame at t=end-1
        img = g["image"][end - 1]  # (224,224,3) uint8
        img_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        if self.image_transform is not None:
            img_t = self.image_transform(img_t)

        # Label
        labels = g["label"]
        if self.cfg.label_mode == "last":
            y = labels[end - 1]
        else:
            # any slip in [t, t+lookahead)
            t = end - 1
            y = np.any(labels[t : t + self.cfg.lookahead] > 0)
        y_t = torch.tensor(float(y), dtype=torch.float32)

        return tactile, img_t, y_t


def estimate_pos_fraction(dataset: Dataset, max_samples: int = 20000) -> float:
    n = min(len(dataset), int(max_samples))
    if n <= 0:
        return 0.5
    positives = 0
    for i in range(n):
        *_, y = dataset[i]
        positives += int(y.item() > 0.5)
    return positives / n
