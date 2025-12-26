#!/usr/bin/env python
"""Franka Feeding Dataset Collection with DIGIT Tactile Sensors.

Usage:
    cd /home/fliex/apps/IsaacLab
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/scripts/collect_feeding_data.py \
        --num-episodes 10 --max-steps 200 --headless --enable_cameras \
        --output /home/fliex/Tactile_VLA_Feeding/data/sim_tactile_data/test.hdf5
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

def log(msg: str, level: str = "INFO"):
    """Print timestamped log message."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][{level}] {msg}", flush=True)

log("Script started, importing Isaac Lab...")

# Import AppLauncher
try:
    from isaaclab.app import AppLauncher
    ISAACLAB_V1 = True
    log("Using isaaclab (v1.0+)")
except ImportError:
    try:
        from omni.isaac.lab.app import AppLauncher
        ISAACLAB_V1 = False
        log("Using omni.isaac.lab (legacy)")
    except ImportError:
        log("Isaac Lab not found! Run with: ./isaaclab.sh -p <script>", "ERROR")
        sys.exit(1)

# Parse args
parser = argparse.ArgumentParser(description="Collect feeding dataset")
parser.add_argument("--num-episodes", type=int, default=5)
parser.add_argument("--max-steps", type=int, default=200)
parser.add_argument("--output", "-o", type=str, default="data/franka_feeding.hdf5")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

log("Launching Isaac Sim (this may take 1-3 minutes on first run)...")
t0 = time.time()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
log(f"Isaac Sim launched in {time.time()-t0:.1f}s")

# ============================================================================
# Post-launch imports
# ============================================================================
log("Importing simulation modules...")

import numpy as np
import torch

if ISAACLAB_V1:
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationContext, SimulationCfg
    from isaaclab.utils import configclass
else:
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
    from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
    from omni.isaac.lab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    from omni.isaac.lab.sim import SimulationContext, SimulationCfg
    from omni.isaac.lab.utils import configclass

# Project imports
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

# Import nucleus directory for official assets
if ISAACLAB_V1:
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
else:
    from omni.isaac.lab.utils.assets import ISAACLAB_NUCLEUS_DIR

log("All modules imported")

# ============================================================================
# Scene Configuration
# ============================================================================

# Use official Isaac Lab Franka USD (contact sensors work with this)
FRANKA_USD = f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd"

@configclass
class FeedingSceneCfg(InteractiveSceneCfg):
    """Scene: Franka + table + food + cameras + contact sensors."""
    
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    
    dome_light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(1.0, 1.0, 1.0)),
    )
    
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 1.2, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.4)),
    )
    
    # Use official Isaac Lab Franka configuration with contact sensors enabled
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=FRANKA_USD,
            activate_contact_sensors=True,  # CRITICAL: Enable contact sensors
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,  # Match official config
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.569,
                "panda_joint3": 0.0,
                "panda_joint4": -2.810,
                "panda_joint5": 0.0,
                "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint.*": 0.04,  # Use regex for fingers (official style)
            },
        ),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0,  # Use effort_limit_sim (official API)
                stiffness=80.0,
                damping=4.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=12.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "panda_hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"],
                effort_limit_sim=200.0,
                stiffness=2e3,  # High stiffness for precise position control
                damping=1e2,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )
    
    food = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Food",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.46)),
    )
    
    # Wrist camera (224x224 RGB)
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
        update_period=0.0,
        height=224, width=224,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.05), rot=(0.7071, 0.0, 0.7071, 0.0), convention="ros"),
    )
    
    # Contact sensors on fingers - filter to detect food contact
    contact_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0, 
        history_length=1, 
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )
    contact_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0, 
        history_length=1, 
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )


# ============================================================================
# Scripted Grasp Policy
# ============================================================================

class GraspPolicy:
    """Simple scripted policy: reach -> grasp -> lift -> feed -> release."""
    
    def __init__(self):
        self.home = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741])
        self.above = np.array([0.0, 0.2, 0.0, -2.0, 0.0, 2.2, 0.785])
        self.grasp = np.array([0.0, 0.5, 0.0, -1.8, 0.0, 2.3, 0.785])
        self.lift = np.array([0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.785])
        self.feed = np.array([0.3, -0.3, 0.3, -1.5, 0.5, 1.8, 0.785])
        
        # Faster phases: reach quickly, spend more time grasping
        self.phases = [
            ("above", self.above, 20, 0.04),    # 20 steps to reach above
            ("lower", self.grasp, 15, 0.04),    # 15 steps to lower
            ("grasp", self.grasp, 30, 0.0),     # 30 steps grasping (closed gripper)
            ("lift", self.lift, 20, 0.0),       # 20 steps lift
            ("feed", self.feed, 30, 0.0),       # 30 steps feed
            ("release", self.feed, 15, 0.04),   # 15 steps release
            ("return", self.home, 20, 0.04),    # 20 steps return
        ]
        self.reset()
    
    def reset(self):
        self.phase_idx = 0
        self.step_in_phase = 0
    
    def get_action(self) -> tuple[np.ndarray, float]:
        if self.phase_idx >= len(self.phases):
            return self.home, 0.04
        
        name, target, duration, grip = self.phases[self.phase_idx]
        prev = self.home if self.phase_idx == 0 else self.phases[self.phase_idx - 1][1]
        
        t = min(1.0, self.step_in_phase / duration)
        joints = prev + t * (target - prev)
        
        self.step_in_phase += 1
        if self.step_in_phase >= duration:
            self.phase_idx += 1
            self.step_in_phase = 0
        
        return joints.astype(np.float32), grip
    
    def is_done(self) -> bool:
        return self.phase_idx >= len(self.phases)


# ============================================================================
# Progress Bar
# ============================================================================

def progress_bar(current: int, total: int, width: int = 40, prefix: str = "") -> str:
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({pct*100:.1f}%)"


# ============================================================================
# Main Collection Loop
# ============================================================================

def main():
    log("=" * 60)
    log("Franka Feeding Dataset Collection")
    log("=" * 60)
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create simulation
    log("Creating simulation context...")
    sim_cfg = SimulationCfg(dt=1/60, render_interval=1)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(2.0, 2.0, 2.0), target=(0.5, 0.0, 0.5))
    log("Simulation context created")
    
    # Create scene
    log("Building scene (loading Franka USD, may take time on first run)...")
    t0 = time.time()
    scene_cfg = FeedingSceneCfg(num_envs=1, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    log(f"Scene built in {time.time()-t0:.1f}s")
    
    # Reset simulation
    log("Resetting simulation...")
    sim.reset()
    scene.reset()
    log("Simulation ready")
    
    # Get handles
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    wrist_cam: Camera = scene["wrist_cam"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    # Find palm body index
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    
    # Setup slip labeler
    slip_labeler = SlipLabeler(SlipLabelerConfig(
        v_tangent_thresh=0.01,
        normal_force_thresh=0.5,
    ))
    
    # Prepare output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    policy = GraspPolicy()
    total_steps = 0
    
    log(f"Collecting {args.num_episodes} episodes, {args.max_steps} max steps each")
    log(f"Output: {output_path}")
    log("-" * 60)
    
    for ep_id in range(args.num_episodes):
        # Reset for new episode
        scene.reset()
        policy.reset()
        
        # Randomize food position
        x = np.random.uniform(0.4, 0.6)
        y = np.random.uniform(-0.15, 0.15)
        food_pos = torch.tensor([[x, y, 0.46]], device=sim.device)
        food_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
        food.write_root_pose_to_sim(torch.cat([food_pos, food_rot], dim=-1))
        
        # Step once to update
        sim.step()
        scene.update(sim.cfg.dt)
        
        ep_start_time = sim.current_time
        
        with EpisodeHdf5Writer(
            path=str(output_path),
            episode_id=ep_id,
            schema=DEFAULT_SCHEMA,
            config=Hdf5WriterConfig(),
            meta={"seed": args.seed, "dt": sim.cfg.dt} if ep_id == 0 else None,
        ) as writer:
            
            for step in range(args.max_steps):
                # Progress bar
                print(progress_bar(step + 1, args.max_steps, prefix=f"Ep {ep_id+1}/{args.num_episodes} "), end="")
                
                # Debug output on first step of first episode
                if ep_id == 0 and step == 0:
                    log("\n[DEBUG] Sensor data shapes:")
                    log(f"  contact_left.data.net_forces_w: {contact_left.data.net_forces_w.shape}")
                    log(f"  contact_right.data.net_forces_w: {contact_right.data.net_forces_w.shape}")
                    log(f"  robot.data available: {[k for k in dir(robot.data) if not k.startswith('_')]}")
                
                # Get observations
                timestamp = float(sim.current_time - ep_start_time)
                
                # Image
                rgb = wrist_cam.data.output.get("rgb", None)
                if rgb is not None:
                    img = rgb[0, :, :, :3]
                    if img.dtype == torch.float32:
                        img = (img * 255).clamp(0, 255).to(torch.uint8)
                    image = img.cpu().numpy().astype(np.uint8)
                else:
                    image = np.zeros((224, 224, 3), dtype=np.uint8)
                
                # Tactile forces (6,)
                left_f = contact_left.data.net_forces_w[0]
                right_f = contact_right.data.net_forces_w[0]
                if left_f.dim() > 1:
                    left_f = left_f.sum(dim=0)
                if right_f.dim() > 1:
                    right_f = right_f.sum(dim=0)
                tactile = torch.cat([left_f[:3], right_f[:3]]).cpu().numpy().astype(np.float32)
                
                # Joint torques (7,) - use computed_torque for implicit actuators
                # Try different torque sources in order of preference
                try:
                    torque = robot.data.computed_torque[0, :7].cpu().numpy().astype(np.float32)
                except (AttributeError, KeyError):
                    try:
                        torque = robot.data.joint_effort[0, :7].cpu().numpy().astype(np.float32)
                    except (AttributeError, KeyError):
                        torque = robot.data.applied_torque[0, :7].cpu().numpy().astype(np.float32)
                
                # Velocities for slip
                obj_vel = food.data.root_lin_vel_w[0].cpu().numpy().astype(np.float64)
                palm_vel = robot.data.body_lin_vel_w[0, palm_idx].cpu().numpy().astype(np.float64)
                
                # Slip label
                total_f = left_f + right_f
                f_mag = float(torch.norm(total_f).item())
                contact_n = (-total_f / f_mag).cpu().numpy() if f_mag > 0.01 else None
                label = slip_labeler.compute(obj_vel, palm_vel, contact_n, f_mag)
                
                # Debug every 20 steps
                if ep_id == 0 and step % 20 == 0:
                    ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
                    food_pos = food.data.root_pos_w[0].cpu().numpy()
                    grip_width = robot.data.joint_pos[0, 7:9].cpu().numpy()
                    log(f"\n  Step {step}: phase={policy.phases[min(policy.phase_idx, len(policy.phases)-1)][0]}")
                    log(f"    EE pos: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]")
                    log(f"    Food pos: [{food_pos[0]:.3f}, {food_pos[1]:.3f}, {food_pos[2]:.3f}]")
                    log(f"    Grip width: {grip_width.sum():.4f}")
                    log(f"    Contact force: {f_mag:.4f}")
                    log(f"    Torque sum: {np.abs(torque).sum():.4f}")
                
                # Write step
                writer.append_step(
                    timestamp=timestamp,
                    image=image,
                    tactile_force=tactile,
                    joint_torque=torque,
                    label=label,
                )
                
                # Check done
                if policy.is_done():
                    break
                
                # Get action
                joint_target, grip = policy.get_action()
                action = np.zeros(9, dtype=np.float32)
                action[:7] = joint_target
                action[7:9] = grip
                
                # Apply action
                robot.set_joint_position_target(torch.from_numpy(action).unsqueeze(0).to(sim.device))
                
                # Step simulation
                sim.step()
                scene.update(sim.cfg.dt)
            
            ep_steps = writer.t
            total_steps += ep_steps
        
        print(f" ✓ {ep_steps} steps")
    
    log("-" * 60)
    log(f"DONE: {args.num_episodes} episodes, {total_steps} total steps")
    log(f"Saved to: {output_path}")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
