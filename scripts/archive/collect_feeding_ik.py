#!/usr/bin/env python
"""Franka Feeding Dataset Collection with IK Control.

Usage:
    cd /home/fliex/apps/IsaacLab
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/scripts/collect_feeding_ik.py \
        --num-episodes 5 --max-steps 200 --headless --enable_cameras \
        --output /home/fliex/Tactile_VLA_Feeding/data/sim_tactile_data/feeding_ik.hdf5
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

parser = argparse.ArgumentParser(description="Collect feeding dataset with IK")
parser.add_argument("--num-episodes", type=int, default=5)
parser.add_argument("--max-steps", type=int, default=200)
parser.add_argument("--output", "-o", type=str, default="data/franka_feeding_ik.hdf5")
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
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.math import subtract_frame_transforms, matrix_from_quat, quat_inv

# Project imports
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

log("All modules imported")


# ============================================================================
# Scene Configuration
# ============================================================================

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
    
    # Use official Isaac Lab Franka with HIGH_PD for IK control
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
            # Higher PD gains for IK control
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0,
                stiffness=400.0,
                damping=80.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=12.0,
                stiffness=400.0,
                damping=80.0,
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
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.46)),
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
    
    # Contact sensors on fingers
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


# ============================================================================
# IK-based Grasp Policy
# ============================================================================

class IKGraspPolicy:
    """IK-based policy for reaching and grasping food."""
    
    def __init__(self, robot: Articulation, device: str):
        self.robot = robot
        self.device = device
        
        # Find body/joint indices
        self.ee_frame_idx = robot.find_bodies("panda_hand")[0][0]
        self.ee_jacobi_idx = self.ee_frame_idx - 1
        self.arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
        self.gripper_joint_ids = robot.find_joints(["panda_finger_joint.*"])[0]
        
        # Create IK controller
        self.ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",  # damped least squares
        )
        self.ik_controller = DifferentialIKController(self.ik_cfg, num_envs=1, device=device)
        
        # State
        self.phase = "idle"
        self.target_pose = None
        self.gripper_target = 0.04  # open
        self.step_count = 0
        self.max_steps_per_phase = 60
        
    def reset(self, food_pos: torch.Tensor):
        """Reset policy with new food position."""
        self.food_pos = food_pos.clone()
        self.phase = "approach"
        self.step_count = 0
        self.ik_controller.reset()
        
        # Define waypoints relative to food position
        # Approach: above food
        self.waypoints = {
            "approach": torch.tensor([
                food_pos[0].item(), food_pos[1].item(), food_pos[2].item() + 0.12,  # pos
                0.0, 1.0, 0.0, 0.0  # quat (pointing down)
            ], device=self.device).unsqueeze(0),
            "grasp": torch.tensor([
                food_pos[0].item(), food_pos[1].item(), food_pos[2].item() + 0.06,  # lower
                0.0, 1.0, 0.0, 0.0
            ], device=self.device).unsqueeze(0),
            "lift": torch.tensor([
                food_pos[0].item(), food_pos[1].item(), food_pos[2].item() + 0.20,  # lift
                0.0, 1.0, 0.0, 0.0
            ], device=self.device).unsqueeze(0),
            "feed": torch.tensor([
                0.3, 0.0, 0.7,  # feed position
                0.707, 0.0, 0.707, 0.0  # tilted
            ], device=self.device).unsqueeze(0),
        }
        
        self._set_target("approach", grip_open=True)
    
    def _set_target(self, phase: str, grip_open: bool):
        """Set IK target for the given phase."""
        self.phase = phase
        self.target_pose = self.waypoints[phase]
        self.gripper_target = 0.04 if grip_open else 0.0
        self.step_count = 0
        self.ik_controller.set_command(self.target_pose)
    
    def compute_action(self) -> tuple[torch.Tensor, float, bool]:
        """Compute joint targets using IK.
        
        Returns:
            joint_pos_des: Desired joint positions for arm
            gripper_target: Target gripper width
            done: Whether episode is complete
        """
        self.step_count += 1
        
        # Get current state
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self.arm_joint_ids]
        ee_pose_w = self.robot.data.body_pose_w[:, self.ee_frame_idx]
        root_pose_w = self.robot.data.root_pose_w
        
        # Transform jacobian to base frame
        base_rot = root_pose_w[:, 3:7]
        base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
        
        # Get current EE pose in base frame
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        
        # Compute IK
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]
        joint_pos_des = self.ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        
        # Check if reached target (position error < threshold)
        pos_error = torch.norm(ee_pos_b - self.target_pose[:, :3]).item()
        
        # State machine for phase transitions
        done = False
        if self.step_count >= self.max_steps_per_phase or pos_error < 0.02:
            if self.phase == "approach":
                self._set_target("grasp", grip_open=True)
            elif self.phase == "grasp":
                # Start closing gripper, then lift
                if self.step_count < 30:
                    self.gripper_target = 0.0  # Close
                else:
                    self._set_target("lift", grip_open=False)
            elif self.phase == "lift":
                self._set_target("feed", grip_open=False)
            elif self.phase == "feed":
                if self.step_count >= self.max_steps_per_phase:
                    done = True
        
        return joint_pos_des, self.gripper_target, done
    
    def get_phase(self) -> str:
        return self.phase


# ============================================================================
# Progress Bar
# ============================================================================

def progress_bar(current: int, total: int, prefix: str = "", width: int = 40) -> str:
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({pct*100:.1f}%)"


# ============================================================================
# Main
# ============================================================================

def main():
    log("=" * 60)
    log("Franka Feeding Dataset Collection (IK Control)")
    log("=" * 60)
    
    # Create simulation
    log("Creating simulation context...")
    sim_cfg = SimulationCfg(dt=1/60, device="cuda:0")
    sim = SimulationContext(sim_cfg)
    
    # Build scene
    log("Building scene...")
    t0 = time.time()
    scene_cfg = FeedingSceneCfg(num_envs=1, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    log(f"Scene built in {time.time()-t0:.1f}s")
    
    # Reset simulation
    log("Resetting simulation...")
    sim.reset()
    scene.reset()
    
    # Get handles
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    wrist_cam: Camera = scene["wrist_cam"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    # Find palm body index
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    
    # Create IK policy
    policy = IKGraspPolicy(robot, sim.device)
    
    # Setup slip labeler
    slip_labeler = SlipLabeler(SlipLabelerConfig(
        v_tangent_thresh=0.01,
        normal_force_thresh=0.5,
    ))
    
    # Prepare output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_steps = 0
    total_contact_steps = 0
    
    log(f"Collecting {args.num_episodes} episodes, {args.max_steps} max steps each")
    log(f"Output: {output_path}")
    log("-" * 60)
    
    for ep_id in range(args.num_episodes):
        # Reset for new episode
        scene.reset()
        robot.update(sim.cfg.dt)
        
        # Randomize food position on table
        x = np.random.uniform(0.4, 0.55)  # Reachable range
        y = np.random.uniform(-0.1, 0.1)
        food_pos = torch.tensor([x, y, 0.46], device=sim.device)
        food_rot = torch.tensor([1.0, 0.0, 0.0, 0.0], device=sim.device)
        food.write_root_pose_to_sim(torch.cat([food_pos.unsqueeze(0), food_rot.unsqueeze(0)], dim=-1))
        
        # Reset policy with food position
        policy.reset(food_pos)
        
        # Step once to update
        sim.step()
        scene.update(sim.cfg.dt)
        robot.update(sim.cfg.dt)
        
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
                
                # Tactile forces (6,)
                left_f = contact_left.data.net_forces_w[0]
                right_f = contact_right.data.net_forces_w[0]
                if left_f.dim() > 1:
                    left_f = left_f.sum(dim=0)
                if right_f.dim() > 1:
                    right_f = right_f.sum(dim=0)
                tactile = torch.cat([left_f[:3], right_f[:3]]).cpu().numpy().astype(np.float32)
                
                # Joint torques (7,)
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
                    log(f"\n  Step {step}: phase={policy.get_phase()}")
                    log(f"    EE: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]")
                    log(f"    Food: [{food_p[0]:.3f}, {food_p[1]:.3f}, {food_p[2]:.3f}]")
                    log(f"    Contact force: {f_mag:.4f} N")
                
                # Write step
                writer.append_step(
                    timestamp=timestamp,
                    image=image,
                    tactile_force=tactile,
                    joint_torque=torque,
                    label=label,
                )
                
                # Compute action using IK
                joint_pos_des, grip_target, done = policy.compute_action()
                
                # Apply arm action
                robot.set_joint_position_target(joint_pos_des, policy.arm_joint_ids)
                
                # Apply gripper action
                grip_targets = torch.tensor([[grip_target, grip_target]], device=sim.device)
                robot.set_joint_position_target(grip_targets, policy.gripper_joint_ids)
                
                # Step simulation
                robot.write_data_to_sim()
                sim.step()
                scene.update(sim.cfg.dt)
                robot.update(sim.cfg.dt)
                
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
