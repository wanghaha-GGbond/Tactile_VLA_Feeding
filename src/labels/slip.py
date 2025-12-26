"""Slip label computation.

Slip is detected when the tangential component of the relative velocity
between the grasped object and the gripper palm exceeds a threshold *while*
a contact is active (optional gating by normal force).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SlipLabelerConfig:
    """Parameters for slip detection.

    Attributes:
        v_tangent_thresh: Threshold (m/s) for tangential speed that constitutes slip.
        normal_force_thresh: Minimum normal force (N) to consider contact active.
                             If not available, set use_contact_gating=False.
        use_contact_gating: Whether to gate slip detection by contact/force.
    """

    v_tangent_thresh: float = 0.01  # 1 cm/s default
    normal_force_thresh: float = 0.5  # 0.5 N default
    use_contact_gating: bool = True


class SlipLabeler:
    """Compute slip labels from physics state.

    Usage:
        labeler = SlipLabeler()
        label = labeler.compute(
            object_velocity=np.array([vx, vy, vz]),
            palm_velocity=np.array([vx, vy, vz]),
            contact_normal=np.array([nx, ny, nz]),  # optional
            normal_force=5.0,  # optional
        )
    """

    def __init__(self, config: SlipLabelerConfig | None = None) -> None:
        self.cfg = config or SlipLabelerConfig()

    def compute(
        self,
        object_velocity: np.ndarray,
        palm_velocity: np.ndarray,
        contact_normal: Optional[np.ndarray] = None,
        normal_force: Optional[float] = None,
    ) -> int:
        """Return slip label: 1=slip, 0=stable."""

        object_velocity = np.asarray(object_velocity, dtype=np.float64).ravel()
        palm_velocity = np.asarray(palm_velocity, dtype=np.float64).ravel()

        if object_velocity.shape != (3,) or palm_velocity.shape != (3,):
            raise ValueError("Velocities must be 3D vectors")

        v_rel = object_velocity - palm_velocity

        # Decompose into tangential component
        if contact_normal is not None:
            contact_normal = np.asarray(contact_normal, dtype=np.float64).ravel()
            norm = np.linalg.norm(contact_normal)
            if norm < 1e-8:
                # Degenerate normal → treat entire v_rel as tangential
                v_tangent = v_rel
            else:
                n_hat = contact_normal / norm
                v_normal_component = np.dot(v_rel, n_hat) * n_hat
                v_tangent = v_rel - v_normal_component
        else:
            # No normal provided: use full relative velocity (conservative)
            v_tangent = v_rel

        v_t_mag = float(np.linalg.norm(v_tangent))

        # Contact gating
        if self.cfg.use_contact_gating:
            if normal_force is None:
                # fallback: assume contact active (conservative)
                in_contact = True
            else:
                in_contact = normal_force >= self.cfg.normal_force_thresh
        else:
            in_contact = True

        slip = int(in_contact and v_t_mag > self.cfg.v_tangent_thresh)
        return slip

    def compute_batch(
        self,
        object_velocities: np.ndarray,
        palm_velocities: np.ndarray,
        contact_normals: Optional[np.ndarray] = None,
        normal_forces: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Vectorised version for a sequence of timesteps.

        Args:
            object_velocities: (T, 3)
            palm_velocities: (T, 3)
            contact_normals: (T, 3) or None
            normal_forces: (T,) or None

        Returns:
            labels: (T,) int8
        """

        T = object_velocities.shape[0]
        labels = np.zeros(T, dtype=np.int8)

        for t in range(T):
            cn = contact_normals[t] if contact_normals is not None else None
            nf = float(normal_forces[t]) if normal_forces is not None else None
            labels[t] = self.compute(
                object_velocity=object_velocities[t],
                palm_velocity=palm_velocities[t],
                contact_normal=cn,
                normal_force=nf,
            )

        return labels
