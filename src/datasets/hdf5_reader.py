"""HDF5 episode reader for loading collected datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import h5py
import numpy as np


@dataclass
class Episode:
    """A single episode loaded from HDF5.

    Attributes:
        episode_id: Unique identifier for this episode.
        timestamp: (T,) float64 - seconds since episode start.
        image: (T, 224, 224, 3) uint8 - RGB images.
        tactile_force: (T, 6) float32 - fingertip forces.
        joint_torque: (T, 7) float32 - joint torques.
        label: (T,) int8 - slip labels (0=stable, 1=slip).
        meta: Optional metadata dict.
    """

    episode_id: int
    timestamp: np.ndarray
    image: np.ndarray
    tactile_force: np.ndarray
    joint_torque: np.ndarray
    label: np.ndarray
    meta: Optional[Dict[str, Any]] = None

    def __len__(self) -> int:
        return len(self.timestamp)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single timestep."""
        return {
            "timestamp": self.timestamp[idx],
            "image": self.image[idx],
            "tactile_force": self.tactile_force[idx],
            "joint_torque": self.joint_torque[idx],
            "label": self.label[idx],
        }

    def get_window(
        self, start: int, end: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get a time window of data.

        Returns:
            timestamp, image, tactile_force, joint_torque, label for [start:end].
        """
        return (
            self.timestamp[start:end],
            self.image[start:end],
            self.tactile_force[start:end],
            self.joint_torque[start:end],
            self.label[start:end],
        )


class Hdf5Reader:
    """Reader for HDF5 dataset files.

    Usage:
        reader = Hdf5Reader("data/sim_tactile_data/franka_feeding.hdf5")

        # Get list of episode IDs
        print(reader.episode_ids)

        # Load a specific episode
        ep = reader.load_episode(0)
        print(ep.image.shape)  # (T, 224, 224, 3)

        # Iterate over all episodes
        for ep in reader:
            print(f"Episode {ep.episode_id}: {len(ep)} steps")

        # Get dataset statistics
        stats = reader.get_stats()
    """

    def __init__(self, path: str | Path):
        """Initialize reader.

        Args:
            path: Path to HDF5 file.
        """
        self._path = Path(path)
        if not self._path.exists():
            raise FileNotFoundError(f"Dataset not found: {self._path}")

        self._episode_ids: Optional[List[int]] = None
        self._meta: Optional[Dict[str, Any]] = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def episode_ids(self) -> List[int]:
        """List of episode IDs in the dataset."""
        if self._episode_ids is None:
            with h5py.File(self._path, "r") as f:
                if "episodes" not in f:
                    self._episode_ids = []
                else:
                    self._episode_ids = sorted(
                        [int(k) for k in f["episodes"].keys()]
                    )
        return self._episode_ids

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ids)

    def get_meta(self) -> Optional[Dict[str, Any]]:
        """Get dataset metadata (from first episode)."""
        if self._meta is not None:
            return self._meta

        if not self.episode_ids:
            return None

        with h5py.File(self._path, "r") as f:
            ep_key = f"{self.episode_ids[0]:06d}"
            ep_group = f[f"episodes/{ep_key}"]
            if "meta_json" in ep_group.attrs:
                self._meta = json.loads(ep_group.attrs["meta_json"])

        return self._meta

    def load_episode(self, episode_id: int, lazy: bool = False) -> Episode:
        """Load a single episode.

        Args:
            episode_id: ID of the episode to load.
            lazy: If True, returns memory-mapped arrays (not implemented yet).

        Returns:
            Episode object with all data.
        """
        ep_key = f"{episode_id:06d}"

        with h5py.File(self._path, "r") as f:
            if f"episodes/{ep_key}" not in f:
                raise KeyError(f"Episode {episode_id} not found")

            ep = f[f"episodes/{ep_key}"]

            timestamp = ep["timestamp"][:]
            image = ep["image"][:]
            tactile_force = ep["tactile_force"][:]
            joint_torque = ep["joint_torque"][:]
            label = ep["label"][:]

            meta = None
            if "meta_json" in ep.attrs:
                meta = json.loads(ep.attrs["meta_json"])

        return Episode(
            episode_id=episode_id,
            timestamp=timestamp,
            image=image,
            tactile_force=tactile_force,
            joint_torque=joint_torque,
            label=label,
            meta=meta,
        )

    def __iter__(self) -> Iterator[Episode]:
        """Iterate over all episodes."""
        for ep_id in self.episode_ids:
            yield self.load_episode(ep_id)

    def __len__(self) -> int:
        return self.num_episodes

    def __getitem__(self, idx: int) -> Episode:
        """Get episode by index (not ID)."""
        return self.load_episode(self.episode_ids[idx])

    def get_stats(self) -> Dict[str, Any]:
        """Compute dataset statistics.

        Returns:
            Dict with total episodes, steps, slip ratio, etc.
        """
        total_steps = 0
        total_slip = 0
        episode_lengths = []

        for ep in self:
            T = len(ep)
            total_steps += T
            total_slip += int(ep.label.sum())
            episode_lengths.append(T)

        return {
            "num_episodes": self.num_episodes,
            "total_steps": total_steps,
            "mean_episode_length": np.mean(episode_lengths) if episode_lengths else 0,
            "min_episode_length": np.min(episode_lengths) if episode_lengths else 0,
            "max_episode_length": np.max(episode_lengths) if episode_lengths else 0,
            "slip_ratio": total_slip / total_steps if total_steps > 0 else 0,
            "total_slip_steps": total_slip,
        }


def load_dataset(path: str | Path) -> Hdf5Reader:
    """Convenience function to load a dataset.

    Args:
        path: Path to HDF5 file.

    Returns:
        Hdf5Reader instance.
    """
    return Hdf5Reader(path)
