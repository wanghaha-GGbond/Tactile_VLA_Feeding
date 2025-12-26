from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Tuple

import numpy as np


@dataclass(frozen=True)
class EpisodeSchema:
    image_shape: Tuple[int, int, int] = (224, 224, 3)
    tactile_shape: Tuple[int, ...] = (6,)
    torque_shape: Tuple[int, ...] = (7,)

    timestamp_dtype: np.dtype = np.dtype(np.float64)
    image_dtype: np.dtype = np.dtype(np.uint8)
    tactile_dtype: np.dtype = np.dtype(np.float32)
    torque_dtype: np.dtype = np.dtype(np.float32)
    label_dtype: np.dtype = np.dtype(np.int8)


DEFAULT_SCHEMA: Final[EpisodeSchema] = EpisodeSchema()


def _require_shape(name: str, arr: np.ndarray, shape: Tuple[int, ...]) -> None:
    if arr.shape != shape:
        raise ValueError(f"{name} shape must be {shape}, got {arr.shape}")


def validate_step(
    *,
    schema: EpisodeSchema,
    timestamp: float,
    image: np.ndarray,
    tactile_force: np.ndarray,
    joint_torque: np.ndarray,
    label: int,
) -> None:
    if not np.isfinite(timestamp):
        raise ValueError(f"timestamp must be finite, got {timestamp}")

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array")
    if image.dtype != schema.image_dtype:
        raise TypeError(f"image dtype must be {schema.image_dtype}, got {image.dtype}")
    _require_shape("image", image, schema.image_shape)

    tactile_force = np.asarray(tactile_force)
    if tactile_force.dtype != schema.tactile_dtype:
        raise TypeError(
            f"tactile_force dtype must be {schema.tactile_dtype}, got {tactile_force.dtype}"
        )
    _require_shape("tactile_force", tactile_force, schema.tactile_shape)

    joint_torque = np.asarray(joint_torque)
    if joint_torque.dtype != schema.torque_dtype:
        raise TypeError(
            f"joint_torque dtype must be {schema.torque_dtype}, got {joint_torque.dtype}"
        )
    _require_shape("joint_torque", joint_torque, schema.torque_shape)

    if not isinstance(label, (int, np.integer)):
        raise TypeError(f"label must be int, got {type(label)}")
