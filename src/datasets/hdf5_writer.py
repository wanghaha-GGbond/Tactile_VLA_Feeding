from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import h5py
import numpy as np

from .schema import DEFAULT_SCHEMA, EpisodeSchema, validate_step


@dataclass
class Hdf5WriterConfig:
    compression: Optional[str] = "gzip"
    compression_level: int = 4
    chunk_len: int = 128


class EpisodeHdf5Writer:
    def __init__(
        self,
        *,
        path: str,
        episode_id: int,
        schema: EpisodeSchema = DEFAULT_SCHEMA,
        config: Hdf5WriterConfig = Hdf5WriterConfig(),
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._schema = schema
        self._config = config
        self._path = path
        self._episode_id = episode_id
        self._t = 0

        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._f = h5py.File(path, "a")
        self._root = self._f.require_group("episodes")
        self._ep = self._root.require_group(f"{episode_id:06d}")

        self._ep.attrs["schema_version"] = "v1"
        self._ep.attrs["episode_id"] = int(episode_id)
        self._ep.attrs["image_h"] = int(schema.image_shape[0])
        self._ep.attrs["image_w"] = int(schema.image_shape[1])
        self._ep.attrs["image_c"] = int(schema.image_shape[2])

        if meta is not None:
            self._ep.attrs["meta_json"] = json.dumps(meta, ensure_ascii=False)

        self._d_timestamp = self._create_resizeable(
            "timestamp",
            shape=(0,),
            maxshape=(None,),
            dtype=schema.timestamp_dtype,
        )
        self._d_image = self._create_resizeable(
            "image",
            shape=(0, *schema.image_shape),
            maxshape=(None, *schema.image_shape),
            dtype=schema.image_dtype,
        )
        self._d_tactile = self._create_resizeable(
            "tactile_force",
            shape=(0, *schema.tactile_shape),
            maxshape=(None, *schema.tactile_shape),
            dtype=schema.tactile_dtype,
        )
        self._d_torque = self._create_resizeable(
            "joint_torque",
            shape=(0, *schema.torque_shape),
            maxshape=(None, *schema.torque_shape),
            dtype=schema.torque_dtype,
        )
        self._d_label = self._create_resizeable(
            "label",
            shape=(0,),
            maxshape=(None,),
            dtype=schema.label_dtype,
        )

    def _create_resizeable(self, name: str, *, shape: tuple, maxshape: tuple, dtype: np.dtype):
        kwargs: Dict[str, Any] = {}
        if self._config.compression is not None:
            kwargs["compression"] = self._config.compression
            kwargs["compression_opts"] = int(self._config.compression_level)

        # Chunking: keep time dimension chunked.
        if len(shape) == 1:
            chunks = (self._config.chunk_len,)
        else:
            chunks = (self._config.chunk_len, *shape[1:])

        return self._ep.require_dataset(
            name,
            shape=shape,
            maxshape=maxshape,
            dtype=dtype,
            chunks=chunks,
            **kwargs,
        )

    @property
    def t(self) -> int:
        return self._t

    def append_step(
        self,
        *,
        timestamp: float,
        image: np.ndarray,
        tactile_force: np.ndarray,
        joint_torque: np.ndarray,
        label: int,
    ) -> None:
        validate_step(
            schema=self._schema,
            timestamp=timestamp,
            image=image,
            tactile_force=tactile_force,
            joint_torque=joint_torque,
            label=label,
        )

        i = self._t
        self._resize(i + 1)

        self._d_timestamp[i] = np.asarray(timestamp, dtype=self._schema.timestamp_dtype)
        self._d_image[i] = image
        self._d_tactile[i] = tactile_force
        self._d_torque[i] = joint_torque
        self._d_label[i] = np.asarray(label, dtype=self._schema.label_dtype)

        self._t += 1

    def _resize(self, new_len: int) -> None:
        self._d_timestamp.resize((new_len,))
        self._d_image.resize((new_len, *self._schema.image_shape))
        self._d_tactile.resize((new_len, *self._schema.tactile_shape))
        self._d_torque.resize((new_len, *self._schema.torque_shape))
        self._d_label.resize((new_len,))

    def set_episode_attr(self, key: str, value: Any) -> None:
        """Set an attribute on the current episode group.
        
        Args:
            key: Attribute name
            value: Attribute value (must be HDF5-compatible)
        """
        self._ep.attrs[key] = value

    def close(self) -> None:
        if hasattr(self, "_f") and self._f is not None:
            self._f.flush()
            self._f.close()
            self._f = None

    def __enter__(self) -> "EpisodeHdf5Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
