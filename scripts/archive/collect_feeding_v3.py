#!/usr/bin/env python
"""Franka Feeding Dataset Collection - Move food to gripper approach.

Instead of using IK to reach the food, we move the food to the gripper.
This guarantees contact detection works.

Usage:
    cd /home/fliex/apps/IsaacLab
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/scripts/collect_feeding_v3.py \
        --num-episodes 5 --max-steps 200 --headless --enable_cameras \
        --output /home/fliex/Tactile_VLA_Feeding/data/sim_tactile_data/feeding.hdf5
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

def log(msg: str, level: str = "INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][{level}] {msg}", flush=True)

log("Script started, importing Isaac Lab...")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect feeding dataset")
parser.add_argument("--num-episodes", type=int, default=5)
parser.add_argument("--max-steps", type=int, default=200)
parser.add_argument("--output", "-o", type=str, default="data/franka_feeding.hdf5")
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
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

# Project imports
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

log("All modules imported")


@configclass
class FeedingSceneCfg(InteractiveSceneCfg):
    """Scene: Franka + food + cameras + contact sensors."""
    
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    
    dome_light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(1.0, 1.0, 1.0)),
    )
    
    # Franka with official config
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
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
                "panda_finger_joint.*": 0.04,
            },
        ),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0,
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
                stiffness=2e3,
                damping=1e2,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )
    
    food = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Food",
        spawn=sim_utils.SphereCfg(
            radius=0.015,  # Smaller ball for better grasping
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_depenetration_velocity=1.0,
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5)),
    )
    
    # Wrist camera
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
    
    # Contact sensors
    contact_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0,
        history_length=1,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )
    contact_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0,
        history_length=1,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )


class GraspPolicy:
    """Policy that moves food to gripper, then grasps, lifts, feeds."""
    
    def __init__(self):
        self.phase = "init"
        self.step_count = 0
        self.gripper_target = 0.04
        
        # Phase timings
        self.phase_steps = {
            "init": 20,          # Wait for gripper to open
            "position_food": 10, # Place food in gripper
            "grasp": 60,         # Close gripper
            "lift": 40,          # Lift up
            "hold": 60,          # Hold
            "release": 30,       # Release
        }
        self.phases = list(self.phase_steps.keys())
        self.phase_idx = 0
        
    def reset(self):
        self.phase_idx = 0
        self.phase = self.phases[0]
        self.step_count = 0
        self.gripper_target = 0.04
        
    def get_phase(self):
        return self.phase
    
    def update(self) -> tuple[float, bool]:
        """Update policy state.
        
        Returns:
            gripper_target: Target gripper width
            done: Whether episode is complete
        """
        self.step_count += 1
        
        current_duration = self.phase_steps.get(self.phase, 30)
        
        if self.step_count >= current_duration:
            self.phase_idx += 1
            self.step_count = 0
            if self.phase_idx < len(self.phases):
                self.phase = self.phases[self.phase_idx]
            else:
                return 0.04, True
        
        # Set gripper target based on phase
        if self.phase in ["grasp", "lift", "hold"]:
            self.gripper_target = 0.0  # Closed
        else:
            self.gripper_target = 0.04  # Open
        
        return self.gripper_target, False


def progress_bar(current: int, total: int, prefix: str = "", width: int = 40) -> str:
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({pct*100:.1f}%)"


def main():
    log("=" * 60)
    log("Franka Feeding Dataset Collection (Food-to-Gripper)")
    log("=" * 60)
    
    np.random.seed(args.seed)
    
    # Create simulation
    sim_cfg = SimulationCfg(dt=1/60, device="cuda:0")
    sim = SimulationContext(sim_cfg)
    
    # Build scene
    log("Building scene...")
    t0 = time.time()
    scene_cfg = FeedingSceneCfg(num_envs=1, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    log(f"Scene built in {time.time()-t0:.1f}s")
    
    sim.reset()
    scene.reset()
    
    # Get handles
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    wrist_cam: Camera = scene["wrist_cam"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    # Find indices
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    finger_joint_ids = robot.find_joints(["panda_finger_joint.*"])[0]
    
    # Store home arm position to maintain during grasping
    home_arm_pos = robot.data.joint_pos[0, :7].clone()
    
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
    total_contact_steps = 0
    
    log(f"Collecting {args.num_episodes} episodes, {args.max_steps} max steps each")
    log(f"Output: {output_path}")
    log("-" * 60)
    
    for ep_id in range(args.num_episodes):
        # Reset scene
        scene.reset()
        policy.reset()
        
        # Update home position after reset
        home_arm_pos = robot.data.joint_pos[0, :7].clone()
        
        # Step to let gripper open while maintaining arm position
        for _ in range(30):
            target = robot.data.joint_pos.clone()
            target[0, :7] = home_arm_pos  # Hold arm position
            target[0, 7:9] = 0.04  # Open gripper
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step()
            scene.update(sim.cfg.dt)
        
        # Get EE position and place food there
        ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
        
        # Place food slightly below EE (between fingers)
        food_offset = np.array([0.0, 0.0, -0.04])  # Below hand
        food_pos = ee_pos + food_offset
        
        # Add some randomness
        food_pos[0] += np.random.uniform(-0.01, 0.01)
        food_pos[1] += np.random.uniform(-0.01, 0.01)
        
        food_pos_tensor = torch.tensor([food_pos], device=sim.device)
        food_rot_tensor = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
        food.write_root_pose_to_sim(torch.cat([food_pos_tensor, food_rot_tensor], dim=-1))
        
        # Step to update
        sim.step()
        scene.update(sim.cfg.dt)
        
        ep_start_time = sim.current_time
        ep_contact_steps = 0
        
        with EpisodeHdf5Writer(
            path=str(output_path),
            episode_id=ep_id,
            schema=DEFAULT_SCHEMA,
            config=Hdf5WriterConfig(),
            meta={"seed": args.seed, "dt": sim.cfg.dt} if ep_id == 0 else None,
        ) as writer:
            
            for step in range(args.max_steps):
                print(progress_bar(step + 1, args.max_steps, prefix=f"Ep {ep_id+1}/{args.num_episodes} "), end="")
                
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
                
                # Tactile forces
                left_f = contact_left.data.net_forces_w[0]
                right_f = contact_right.data.net_forces_w[0]
                if left_f.dim() > 1:
                    left_f = left_f.sum(dim=0)
                if right_f.dim() > 1:
                    right_f = right_f.sum(dim=0)
                tactile = torch.cat([left_f[:3], right_f[:3]]).cpu().numpy().astype(np.float32)
                
                # Joint torques
                torque = robot.data.applied_torque[0, :7].cpu().numpy().astype(np.float32)
                
                # Velocities for slip
                obj_vel = food.data.root_lin_vel_w[0].cpu().numpy().astype(np.float64)
                palm_vel = robot.data.body_lin_vel_w[0, palm_idx].cpu().numpy().astype(np.float64)
                
                # Slip label
                total_f = left_f + right_f
                f_mag = float(torch.norm(total_f).item())
                contact_n = (-total_f / f_mag).cpu().numpy() if f_mag > 0.01 else None
                label = slip_labeler.compute(obj_vel, palm_vel, contact_n, f_mag)
                
                if f_mag > 0.1:
                    ep_contact_steps += 1
                
                # Debug output
                if step % 40 == 0:
                    ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
                    food_p = food.data.root_pos_w[0].cpu().numpy()
                    grip = robot.data.joint_pos[0, 7:9].cpu().numpy()
                    log(f"\n  Step {step}: phase={policy.get_phase()}")
                    log(f"    EE: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]")
                    log(f"    Food: [{food_p[0]:.3f}, {food_p[1]:.3f}, {food_p[2]:.3f}]")
                    log(f"    Grip: {grip.sum():.4f}, Contact: {f_mag:.4f} N")
                
                # Write step
                writer.append_step(
                    timestamp=timestamp,
                    image=image,
                    tactile_force=tactile,
                    joint_torque=torque,
                    label=label,
                )
                
                # Update policy
                grip_target, done = policy.update()
                
                # Apply BOTH arm and gripper actions
                # Important: maintain arm position, only move gripper
                target = robot.data.joint_pos.clone()
                target[0, :7] = home_arm_pos  # Hold arm at home position
                target[0, 7:9] = grip_target  # Gripper control
                robot.set_joint_position_target(target)
                
                # Step simulation
                robot.write_data_to_sim()
                sim.step()
                scene.update(sim.cfg.dt)
                
                if done:
                    break
            
            total_steps += step + 1
            total_contact_steps += ep_contact_steps
        
        print(f" ✓ {step+1} steps, {ep_contact_steps} contact steps")
    
    log("-" * 60)
    log(f"DONE: {args.num_episodes} episodes, {total_steps} total steps")
    log(f"Total contact steps: {total_contact_steps} ({100*total_contact_steps/total_steps:.1f}%)")
    log(f"Saved to: {output_path}")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
