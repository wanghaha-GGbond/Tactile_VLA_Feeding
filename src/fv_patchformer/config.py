from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch


@dataclass(frozen=True)
class Config:
    # --- Paths ---
    data_path: str = (
        "/home/fliex/Tactile_VLA_Feeding/data/sim_tactile_data/"
        "feeding_ik_100k_12foods_336ep_300steps.hdf5"
    )
    checkpoint_dir: str = "/home/fliex/Tactile_VLA_Feeding/checkpoints/fv_patchformer"

    # --- Device / workers ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4

    # --- Dataset / alignment ---
    # NOTE: Your current simulator dataset is synchronous per-step (image + force per step).
    window_size: int = 32
    stride: int = 4

    # Episode-level split (same HDF5 file; episodes are shuffled then split)
    split_ratio: float = 0.8
    split_seed: int = 0

    # Labeling
    # - last: y = label[t]
    # - future_any: y = any(label[t : t+lookahead])
    label_mode: str = "future_any"  # last|future_any
    lookahead: int = 30

    # --- Modalities ---
    img_size: int = 224
    force_dim: int = 13  # 6 tactile_force + 7 joint_torque

    # --- PatchTST-like tactile encoder ---
    patch_len: int = 8
    patch_stride: int = 4
    d_model: int = 128
    tactile_heads: int = 4
    tactile_layers: int = 3

    # --- Visual encoder ---
    visual_backbone: str = "swin_t"  # swin_t|tiny_cnn
    visual_pretrained: bool = False  # avoid downloads by default

    # --- Fusion / head ---
    dropout: float = 0.2

    # --- Training ---
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    # Number of training epochs. Can be overridden at runtime with env var.
    # e.g. `FV_PATCHFORMER_EPOCHS=100 /home/fliex/apps/IsaacLab/isaaclab.sh -p -m src.fv_patchformer.train`
    epochs: int = int(os.getenv("FV_PATCHFORMER_EPOCHS", "20"))

    use_focal_loss: bool = False
    focal_gamma: float = 2.0

    # MC-dropout
    mc_samples: int = 10

    def ensure_dirs(self) -> None:
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
