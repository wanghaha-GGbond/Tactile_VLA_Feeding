"""Mock adapter for local testing without Isaac Lab.

Generates random observations matching the schema so that the
collection pipeline can be validated end-to-end.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .isaaclab.adapter_base import IsaacLabAdapterBase, StepData


class MockAdapter(IsaacLabAdapterBase):
    """Generates synthetic data for testing the HDF5 writer."""

    def __init__(
        self,
        *,
        image_shape: tuple = (224, 224, 3),
        dt: float = 1.0 / 60.0,
        max_steps: int = 200,
        seed: Optional[int] = None,
    ) -> None:
        self._image_shape = image_shape
        self._dt = dt
        self._max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._start_time = 0.0

    @property
    def dt(self) -> float:
        return self._dt

    def reset(self, seed: Optional[int] = None) -> StepData:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._start_time = 0.0
        return self._make_step_data(done=False)

    def step(self, action: np.ndarray) -> StepData:
        self._t += 1
        done = self._t >= self._max_steps
        return self._make_step_data(done=done)

    def close(self) -> None:
        pass

    def _make_step_data(self, done: bool) -> StepData:
        timestamp = self._t * self._dt

        image = self._rng.integers(0, 256, size=self._image_shape, dtype=np.uint8)

        # Left finger + right finger forces (3+3)
        tactile_force = self._rng.uniform(-5.0, 5.0, size=(6,)).astype(np.float32)
        joint_torque = self._rng.uniform(-10.0, 10.0, size=(7,)).astype(np.float32)

        # Velocities for slip detection
        object_velocity = self._rng.uniform(-0.05, 0.05, size=(3,)).astype(np.float64)
        palm_velocity = self._rng.uniform(-0.02, 0.02, size=(3,)).astype(np.float64)

        # Random normal and force
        contact_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        normal_force = float(self._rng.uniform(0.0, 10.0))

        return StepData(
            timestamp=timestamp,
            image=image,
            tactile_force=tactile_force,
            joint_torque=joint_torque,
            object_velocity=object_velocity,
            palm_velocity=palm_velocity,
            contact_normal=contact_normal,
            normal_force=normal_force,
            done=done,
        )
