# Tactile VLA Feeding — Dataset Collection

This repository provides a complete pipeline to collect **feeding-task datasets** using **Isaac Lab** with Franka Panda robot.  Each trajectory is saved in HDF5 with the following schema:

| Field           | Shape            | Dtype    | Description                                          |
|-----------------|------------------|----------|------------------------------------------------------|
| `timestamp`     | `(T,)`           | float64  | Seconds since episode start                          |
| `image`         | `(T,224,224,3)`  | uint8    | Wrist camera RGB                                     |
| `tactile_force` | `(T,6)`          | float32  | Left + right fingertip forces (Fx,Fy,Fz × 2)         |
| `joint_torque`  | `(T,7)`          | float32  | Franka 7-joint torque feedback                       |
| `label`         | `(T,)`           | int8     | Slip label: 0 = stable, 1 = slip                     |

---

## Quick Start (Mock Mode - No Isaac Lab Required)

```bash
# 1. Create and activate a Python environment
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
python -m pytest tests/ -v
# or
python -m unittest discover -s tests -v

# 4. Collect a dataset using the mock adapter (no Isaac Lab required)
python -m src.collect.collect_dataset \
    --mock \
    --episodes 5 \
    --max-steps 100 \
    --output data/sim_tactile_data/mock_run.hdf5
```

---

## Isaac Lab Data Collection (Full Pipeline)

### Prerequisites

1. **Isaac Sim 2023.1.1+** installed via Omniverse Launcher
2. **Isaac Lab** installed following [official instructions](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation.html)

### Run Data Collection

Use Isaac Lab's Python launcher to run the collection script:

```bash
# Navigate to your Isaac Lab installation
cd /path/to/IsaacLab

# Run with GUI (for visualization)
./isaaclab.sh -p /path/to/Tactile_VLA_Feeding/scripts/collect_feeding_data.py \
    --num-episodes 100 \
    --max-steps 500 \
    --output /path/to/Tactile_VLA_Feeding/data/sim_tactile_data/franka_feeding.hdf5

# Run headless (faster, for batch collection)
./isaaclab.sh -p /path/to/Tactile_VLA_Feeding/scripts/collect_feeding_data.py \
    --num-episodes 1000 \
    --max-steps 500 \
    --output /path/to/Tactile_VLA_Feeding/data/sim_tactile_data/franka_feeding.hdf5 \
    --headless

# With teleoperation (keyboard control)
./isaaclab.sh -p /path/to/Tactile_VLA_Feeding/scripts/collect_feeding_data.py \
    --num-episodes 50 \
    --max-steps 500 \
    --output /path/to/Tactile_VLA_Feeding/data/sim_tactile_data/teleop_data.hdf5 \
    --teleop
```

### Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--num-episodes` | 10 | Number of episodes to collect |
| `--max-steps` | 500 | Maximum steps per episode |
| `--output`, `-o` | `data/sim_tactile_data/franka_feeding.hdf5` | Output HDF5 file |
| `--teleop` | False | Enable keyboard teleoperation |
| `--headless` | False | Run without GUI |
| `--seed` | 42 | Random seed |
| `--slip-v-thresh` | 0.01 | Slip velocity threshold (m/s) |
| `--slip-f-thresh` | 0.5 | Slip force threshold (N) |

### Teleoperation Controls

When `--teleop` is enabled:
- **Q/A**: Joint 0 +/-
- **W/S**: Joint 1 +/-
- **E/D**: Joint 2 +/-
- **R/F**: Joint 3 +/-
- **T/G**: Joint 4 +/-
- **Y/H**: Joint 5 +/-
- **U/J**: Joint 6 +/-
- **Space**: Toggle gripper
- **Enter**: End current episode
- **Escape**: Quit collection

---

## Loading Collected Data

```python
from src.datasets.hdf5_reader import Hdf5Reader

# Load dataset
reader = Hdf5Reader("data/sim_tactile_data/franka_feeding.hdf5")

# Get stats
print(f"Episodes: {reader.num_episodes}")
stats = reader.get_stats()
print(f"Total steps: {stats['total_steps']}")
print(f"Slip ratio: {stats['slip_ratio']:.2%}")

# Load single episode
ep = reader.load_episode(0)
print(f"Episode 0: {len(ep)} steps")
print(f"  Image shape: {ep.image.shape}")
print(f"  Tactile shape: {ep.tactile_force.shape}")

# Iterate over all episodes
for ep in reader:
    print(f"Episode {ep.episode_id}: {len(ep)} steps, slip_steps={ep.label.sum()}")

# Get a specific timestep
step_data = ep[10]
print(step_data["timestamp"], step_data["label"])

# Get a time window for training
ts, img, tactile, torque, label = ep.get_window(0, 50)
```

---

## Slip Label Computation

Slip is defined as:

$$
v_t = v_{\text{rel}} - (v_{\text{rel}} \cdot \hat{n})\hat{n}
$$

where $v_{\text{rel}} = v_{\text{object}} - v_{\text{palm}}$.  
A slip event is flagged when $\|v_t\| > \tau_v$ **and** $F_n > \tau_F$ (contact gating).

Configure thresholds via CLI:

```bash
--slip-v-thresh 0.01   # m/s
--slip-f-thresh 0.5    # N
```

---

## File Structure

```
src/
  collect/
    collect_dataset.py         # CLI entry point (mock mode)
    mock_adapter.py            # Mock adapter for testing
    isaaclab/
      __init__.py
      adapter_base.py          # Abstract adapter interface
      env_cfg.py               # Isaac Lab environment config
      franka_feeding_adapter.py # Full Isaac Lab adapter
  datasets/
    schema.py                  # Episode field definitions
    hdf5_writer.py             # HDF5 writer with compression
    hdf5_reader.py             # HDF5 reader for loading data
  labels/
    slip.py                    # Slip label computation
scripts/
  collect_feeding_data.py      # Standalone Isaac Lab collection script
tests/
  test_dataset.py              # Unit tests
requirements.txt
README.md
```

---

## Environment Details

The Isaac Lab environment includes:

- **Franka Panda** robot with 7-DOF arm + parallel-jaw gripper
- **Wrist camera** (224×224 RGB) mounted on `panda_hand` link
- **Contact sensors** on left/right fingertips for tactile force
- **Food object** (small sphere) randomly placed on table
- **Scripted grasp policy** for automatic data collection

### Sensor Configuration

| Sensor | Link | Data |
|--------|------|------|
| Wrist Camera | `panda_hand` | 224×224 RGB, 60 Hz |
| Left Finger Contact | `panda_leftfinger` | 3D contact force |
| Right Finger Contact | `panda_rightfinger` | 3D contact force |

---

## Customization

### Using Different Food Objects

Edit `src/collect/isaaclab/env_cfg.py`:

```python
# Replace sphere with custom USD mesh
food = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Food",
    spawn=sim_utils.UsdFileCfg(
        usd_path="path/to/your/food.usd",
        # ...
    ),
)
```

### Adding More Sensors

You can add force/torque sensors, DIGIT tactile sensors, etc. in `FrankaFeedingSceneCfg`.

---

## License

MIT
