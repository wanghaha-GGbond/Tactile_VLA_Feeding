"""Abstract base class for Isaac Lab environment adapters.

An adapter wraps an Isaac Lab simulation environment to provide a unified API
for collecting feeding-task datasets (image, tactile, torque, velocities).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class StepData:
    """Data returned at every simulation step.

    All arrays are for the *current* timestep (not batched over T).
    """

    timestamp: float  # seconds since episode start
    image: np.ndarray  # (H, W, 3) uint8 RGB
    tactile_force: np.ndarray  # (6,) float32: [Fx_left, Fy_left, Fz_left, Fx_right, Fy_right, Fz_right]
    joint_torque: np.ndarray  # (7,) float32

    # For slip label computation:
    object_velocity: np.ndarray  # (3,) float64 linear velocity of grasped object
    palm_velocity: np.ndarray  # (3,) float64 linear velocity of gripper palm link
    contact_normal: Optional[np.ndarray] = None  # (3,) optional
    normal_force: Optional[float] = None  # scalar, N

    done: bool = False  # episode terminal flag
    info: Dict[str, Any] = None  # arbitrary extra info

    def __post_init__(self):
        if self.info is None:
            self.info = {}


class IsaacLabAdapterBase(ABC):
    """Abstract base adapter.

    Subclass this to connect your Isaac Lab task environment.
    """

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> StepData:
        """Reset the environment and return initial observation."""
        ...

    @abstractmethod
    def step(self, action: np.ndarray) -> StepData:
        """Step the environment with an action and return new observation."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Clean up simulator resources."""
        ...

    @property
    @abstractmethod
    def dt(self) -> float:
        """Simulation timestep in seconds."""
        ...
