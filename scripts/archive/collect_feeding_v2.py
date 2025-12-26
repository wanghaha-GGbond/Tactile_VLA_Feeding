#!/usr/bin/env python
"""Simplified Franka Feeding Dataset Collection.

This version focuses on reliable contact sensing.
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

def log(msg: str, level: str = "INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][{level}] {msg}", flush=True)

log("Script started...")

try:
    from isaaclab.app import AppLauncher
except ImportError:
    from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-episodes", type=int, default=5)
parser.add_argument("--max-steps", type=int, default=200)
parser.add_argument("--output", "-o", type=str, default="data/feeding.hdf5")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

log("Launching Isaac Sim...")
t0 = time.time()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
log(f"Isaac Sim launched in {time.time()-t0:.1f}s")

# Post-launch imports
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

log("All modules imported")

# Franka USD
FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class FeedingSceneCfg(InteractiveSceneCfg):
    """Scene with Franka, food, camera, contact sensors."""
    
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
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
    
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=FRANKA_USD,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={
                "panda_joint1": 0.0, "panda_joint2": -0.569, "panda_joint3": 0.0,
                "panda_joint4": -2.810, "panda_joint5": 0.0, "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0, velocity_limit_sim=2.175,
                stiffness=80.0, damping=4.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=12.0, velocity_limit_sim=2.61,
                stiffness=80.0, damping=4.0,
            ),
            "panda_hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"],
                effort_limit_sim=200.0, velocity_limit_sim=0.2,
                stiffness=2e3, damping=1e2,
            ),
        },
    )
    
    # Food sphere - slightly larger for easier grasping
    food = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Food",
        spawn=sim_utils.SphereCfg(
            radius=0.025,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.46)),
    )
    
    # Wrist camera
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
        update_period=0.0, height=224, width=224, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.05), rot=(0.7071, 0.0, 0.7071, 0.0), convention="ros"),
    )
    
    # Contact sensors - use broader path to capture all finger collisions
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_.*finger",
        update_period=0.0,
        history_length=1,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )


def progress_bar(cur: int, total: int, width: int = 40, prefix: str = "") -> str:
    pct = cur / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r{prefix}[{bar}] {cur}/{total} ({pct*100:.1f}%)"


def main():
    log("=" * 60)
    log("Franka Feeding Dataset Collection")
    log("=" * 60)
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Simulation
    log("Creating simulation...")
    sim = SimulationContext(SimulationCfg(dt=1/60, render_interval=1))
    sim.set_camera_view(eye=(2.0, 2.0, 2.0), target=(0.5, 0.0, 0.5))
    
    # Scene
    log("Building scene...")
    scene = InteractiveScene(FeedingSceneCfg(num_envs=1, env_spacing=2.5))
    
    log("Resetting simulation...")
    sim.reset()
    scene.reset()
    log("Ready!")
    
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    wrist_cam: Camera = scene["wrist_cam"]
    contact_sensor: ContactSensor = scene["contact_forces"]
    
    # Find body indices
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    left_finger_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_finger_idx = robot.find_bodies("panda_rightfinger")[0][0]
    
    log(f"Body indices: palm={palm_idx}, left_finger={left_finger_idx}, right_finger={right_finger_idx}")
    log(f"Contact sensor shape: {contact_sensor.data.net_forces_w.shape}")
    
    slip_labeler = SlipLabeler(SlipLabelerConfig(v_tangent_thresh=0.01, normal_force_thresh=0.5))
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Define IK-based grasp trajectory (end-effector positions)
    # We'll use joint position control instead
    
    log(f"Collecting {args.num_episodes} episodes")
    log("-" * 60)
    
    total_steps = 0
    total_contacts = 0
    
    for ep_id in range(args.num_episodes):
        scene.reset()
        
        # Randomize food position within reach
        fx = np.random.uniform(0.45, 0.55)
        fy = np.random.uniform(-0.1, 0.1)
        fz = 0.46
        food_pos = torch.tensor([[fx, fy, fz]], device=sim.device)
        food_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
        food.write_root_pose_to_sim(torch.cat([food_pos, food_rot], dim=-1))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        ep_start_time = sim.current_time
        ep_contacts = 0
        
        with EpisodeHdf5Writer(
            path=str(output_path), episode_id=ep_id, schema=DEFAULT_SCHEMA,
            config=Hdf5WriterConfig(),
            meta={"seed": args.seed, "dt": sim.cfg.dt, "food_pos": [fx, fy, fz]} if ep_id == 0 else None,
        ) as writer:
            
            for step in range(args.max_steps):
                print(progress_bar(step + 1, args.max_steps, prefix=f"Ep {ep_id+1}/{args.num_episodes} "), end="")
                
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
                
                # Tactile forces - sum all contact bodies
                net_forces = contact_sensor.data.net_forces_w[0]  # Shape: (num_bodies, 3)
                if net_forces.dim() == 1:
                    net_forces = net_forces.unsqueeze(0)
                
                # Sum forces for left/right fingers (assuming order matches prim_path regex)
                n_bodies = net_forces.shape[0]
                if n_bodies >= 2:
                    left_f = net_forces[0]
                    right_f = net_forces[1]
                else:
                    left_f = net_forces.sum(dim=0) / 2
                    right_f = net_forces.sum(dim=0) / 2
                
                tactile = torch.cat([left_f[:3], right_f[:3]]).cpu().numpy().astype(np.float32)
                
                # Joint torques - use computed_torque
                torque = robot.data.computed_torque[0, :7].cpu().numpy().astype(np.float32)
                
                # Check contact
                total_f = net_forces.sum(dim=0)
                f_mag = float(torch.norm(total_f).item())
                if f_mag > 0.1:
                    ep_contacts += 1
                
                # Slip label
                obj_vel = food.data.root_lin_vel_w[0].cpu().numpy().astype(np.float64)
                palm_vel = robot.data.body_lin_vel_w[0, palm_idx].cpu().numpy().astype(np.float64)
                contact_n = (-total_f / (f_mag + 1e-6)).cpu().numpy() if f_mag > 0.01 else None
                label = slip_labeler.compute(obj_vel, palm_vel, contact_n, f_mag)
                
                writer.append_step(
                    timestamp=timestamp,
                    image=image,
                    tactile_force=tactile,
                    joint_torque=torque,
                    label=label,
                )
                
                # Simple grasp policy based on step number
                phase = step // 30
                grip_target = 0.04 if phase < 2 else 0.0 if phase < 5 else 0.04
                
                # Target joint positions
                joint_targets = robot.data.default_joint_pos[0, :9].clone()
                
                # Move towards food based on phase
                if phase == 0:  # Approach
                    joint_targets[1] = 0.0  # Shoulder forward
                    joint_targets[3] = -2.0
                    joint_targets[5] = 2.5
                elif phase == 1:  # Lower
                    joint_targets[1] = 0.3
                    joint_targets[3] = -1.8
                    joint_targets[5] = 2.3
                elif phase >= 2 and phase < 5:  # Grasp and hold
                    joint_targets[1] = 0.3
                    joint_targets[3] = -1.8
                    joint_targets[5] = 2.3
                    grip_target = 0.0  # Close gripper
                elif phase >= 5:  # Lift
                    joint_targets[1] = 0.0
                    joint_targets[3] = -2.0
                    joint_targets[5] = 2.0
                
                # Gripper
                joint_targets[7] = grip_target
                joint_targets[8] = grip_target
                
                robot.set_joint_position_target(joint_targets.unsqueeze(0))
                
                sim.step()
                scene.update(sim.cfg.dt)
            
            total_steps += writer.t
            total_contacts += ep_contacts
        
        pct = ep_contacts / args.max_steps * 100
        print(f" ✓ {writer.t} steps, {ep_contacts} contacts ({pct:.1f}%)")
    
    log("-" * 60)
    log(f"DONE: {args.num_episodes} episodes, {total_steps} steps")
    log(f"Total contacts: {total_contacts} ({total_contacts/total_steps*100:.1f}%)")
    log(f"Saved to: {output_path}")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
