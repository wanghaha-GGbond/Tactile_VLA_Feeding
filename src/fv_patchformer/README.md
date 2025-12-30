# FV-PatchFormer (training)

This folder contains a minimal, runnable training stack for slip prediction using your episode-based HDF5 dataset.

## Dataset assumptions

The dataset is a single `.hdf5` file with per-episode groups under `/episodes/<id>/` containing:

- `image`: `(T, 224, 224, 3)` `uint8`
- `tactile_force`: `(T, 6)` `float32`
- `joint_torque`: `(T, 7)` `float32`
- `label`: `(T,)` 0/1

## Run training (recommended)

Use Isaac Lab's python to ensure `torch` / `torchvision` / `h5py` are available:

```bash
/home/fliex/apps/IsaacLab/isaaclab.sh -p -m src.fv_patchformer.train
```

Checkpoints are written to:

- `/home/fliex/Tactile_VLA_Feeding/checkpoints/fv_patchformer/`

## Common knobs

Edit `src/fv_patchformer/config.py`:

- `data_path`: path to your HDF5
- `window_size`, `stride`: sliding window over time steps
- `label_mode=future_any`, `lookahead=K`: early-warning label