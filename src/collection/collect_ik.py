#!/usr/bin/env python
"""Franka Panda Feeding Dataset Collection with IK Controller.

Uses Isaac Lab's DifferentialIKController for smooth, stable end-effector control.
This provides more realistic motion similar to real robot teleoperation.

Motion phases:
    1. approach   - Move EE above food, open gripper
    2. descend    - Lower EE to grasp position
    3. grasp      - Close gripper on food
    4. lift       - Lift food up
    5. transport  - Move towards mouth position
    6. feed       - Hold at mouth, open gripper
    7. retract    - Return to home position

Usage:
    cd /home/fliex/apps/IsaacLab
    
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/src/collection/collect_ik.py \
        --food-types grape apple --episodes-per-food 5 \
        --headless --enable_cameras \
        --output /tmp/ik_test.hdf5
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from enum import Enum, auto

def log(msg: str, level: str = "INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][{level}] {msg}", flush=True)

# Check if just listing foods (before heavy imports)
if "--list-foods" in sys.argv:
    print("\n" + "=" * 50)
    print("Available Food Types")
    print("=" * 50)
    foods = [
        "apple", "grape", "strawberry", "orange_slice", "blueberry",
        "carrot_cube", "broccoli", "meat_cube", "tofu", "cookie",
        "chocolate", "dumpling"
    ]
    for f in foods:
        print(f"  {f}")
    print("=" * 50)
    sys.exit(0)

log("Script started, importing Isaac Lab...")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect Franka feeding dataset with IK controller")
parser.add_argument("--food-types", nargs="+", default=["grape"])
parser.add_argument("--episodes-per-food", type=int, default=10)
parser.add_argument("--max-steps", type=int, default=400)
parser.add_argument("--output", "-o", type=str, default="/tmp/feeding_ik.hdf5")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--slip-v-thresh", type=float, default=0.01)
parser.add_argument("--slip-f-thresh", type=float, default=0.1)
parser.add_argument(
    "--slip-augment",
    action="store_true",
    help="Enable slip augmentation (looser grasp + wrist shaking)",
)
parser.add_argument(
    "--slip-augment-prob",
    type=float,
    default=0.3,
    help="Probability of enabling slip augmentation per-episode",
)
parser.add_argument(
    "--slip-shake-j7-amp",
    type=float,
    default=0.25,
    help="If slip-augment: joint7 shake amplitude (rad)",
)
parser.add_argument(
    "--gripper-stiffness",
    type=float,
    default=2e3,
    help="Override gripper actuator stiffness (position controller)",
)
parser.add_argument(
    "--gripper-damping",
    type=float,
    default=1e2,
    help="Override gripper actuator damping (position controller)",
)
parser.add_argument("--list-foods", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

log("Launching Isaac Sim...")
t0 = time.time()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
log(f"Isaac Sim launched in {time.time()-t0:.1f}s")

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, ContactSensor
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils.math import subtract_frame_transforms, matrix_from_quat, quat_inv

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.collection.foods import FOOD_CONFIGS, get_all_food_names
from src.collection.scene import FeedingSceneCfg
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

log("All modules imported")


class Phase(Enum):
    APPROACH = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSPORT = auto()
    FEED = auto()
    RETRACT = auto()
    DONE = auto()


def main():
    log("=" * 60)
    log("Franka Feeding Collection (IK Controller)")
    log("=" * 60)
    
    np.random.seed(args.seed)
    device = "cuda:0"
    
    # Validate food types
    food_types = args.food_types
    for ft in food_types:
        if ft not in FOOD_CONFIGS:
            log(f"Unknown food: {ft}. Available: {get_all_food_names()}", "ERROR")
            return
    
    total_episodes = len(food_types) * args.episodes_per_food
    log(f"Foods: {food_types}, Episodes/food: {args.episodes_per_food}, Total: {total_episodes}")
    
    # Simulation
    sim_cfg = SimulationCfg(dt=1/60, device=device)
    sim = SimulationContext(sim_cfg)
    
    # Scene
    log("Building scene...")
    scene_cfg = FeedingSceneCfg(num_envs=1, env_spacing=2.5)
    # Optionally override gripper actuator gains to reduce extreme forces.
    # (These map to the ImplicitActuatorCfg on panda_finger_joint.*)
    try:
        scene_cfg.robot.actuators["panda_hand"].stiffness = float(args.gripper_stiffness)
        scene_cfg.robot.actuators["panda_hand"].damping = float(args.gripper_damping)
    except Exception as e:
        log(f"Could not override gripper gains: {e}", "WARN")
    scene = InteractiveScene(scene_cfg)
    
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    wrist_cam: Camera = scene["wrist_cam"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    # Find body indices
    ee_frame_name = "panda_hand"
    ee_frame_idx = robot.find_bodies(ee_frame_name)[0][0]
    ee_jacobi_idx = ee_frame_idx - 1
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    
    # IK Controller
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"k_val": 1.0},
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=device)
    
    # Slip labeler
    slip_labeler = SlipLabeler(SlipLabelerConfig(
        v_tangent_thresh=args.slip_v_thresh,
        normal_force_thresh=args.slip_f_thresh,
    ))
    
    # Output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Define waypoints in robot base frame (absolute poses)
    # Format: (x, y, z, qw, qx, qy, qz)
    # Orientation: pointing down (gripper facing -Z)
    down_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)  # 180 deg about X
    
    def make_pose(pos, quat=down_quat):
        return torch.cat([torch.tensor(pos, device=device), quat]).unsqueeze(0)
    
    # Key positions
    home_pos = [0.4, 0.0, 0.5]
    food_above_pos = [0.5, 0.0, 0.48]
    food_grasp_pos = [0.5, 0.0, 0.43]  # Lower to grasp
    lift_pos = [0.5, 0.0, 0.55]
    mouth_pos = [0.35, 0.15, 0.60]
    
    global_episode_id = 0
    total_steps = 0
    total_contact = 0
    
    for food_type in food_types:
        food_cfg = FOOD_CONFIGS[food_type]
        log(f"\n▶ Collecting: {food_type}")
        
        for ep_idx in range(args.episodes_per_food):
            scene.reset()
            ik_controller.reset()
            robot.update(sim.cfg.dt)

            make_slip = bool(args.slip_augment) and (np.random.rand() < float(args.slip_augment_prob))
            
            # Place food on table
            food_spawn_pos = [0.5 + np.random.uniform(-0.02, 0.02),
                              np.random.uniform(-0.02, 0.02),
                              0.43]
            food.write_root_pose_to_sim(torch.tensor(
                [food_spawn_pos + [1, 0, 0, 0]], device=device
            ))
            
            # Open gripper and go to home
            for _ in range(30):
                target = robot.data.joint_pos.clone()
                target[0, 7:9] = 0.04
                robot.set_joint_position_target(target)
                robot.write_data_to_sim()
                sim.step()
                scene.update(sim.cfg.dt)
            
            robot.update(sim.cfg.dt)
            
            # Phase state machine
            phase = Phase.APPROACH
            phase_step = 0
            phase_durations = {
                Phase.APPROACH: 40,
                Phase.DESCEND: 30,
                Phase.GRASP: 50,
                Phase.LIFT: 40,
                Phase.TRANSPORT: 60,
                Phase.FEED: 40,
                Phase.RETRACT: 50,
            }
            
            gripper_target = 0.04  # Open
            ep_start = sim.current_time
            ep_contact = 0
            
            with EpisodeHdf5Writer(
                path=str(output_path),
                episode_id=global_episode_id,
                schema=DEFAULT_SCHEMA,
                config=Hdf5WriterConfig(),
                meta={"dt": sim.cfg.dt} if global_episode_id == 0 else None,
            ) as writer:
                
                for step in range(args.max_steps):
                    # Determine target pose based on phase
                    if phase == Phase.APPROACH:
                        target_pose = make_pose(food_above_pos)
                        gripper_target = 0.04
                    elif phase == Phase.DESCEND:
                        # Interpolate down
                        t = phase_step / max(1, phase_durations[phase])
                        pos = [
                            food_above_pos[0] * (1-t) + food_grasp_pos[0] * t,
                            food_above_pos[1] * (1-t) + food_grasp_pos[1] * t,
                            food_above_pos[2] * (1-t) + food_grasp_pos[2] * t,
                        ]
                        target_pose = make_pose(pos)
                        gripper_target = 0.04
                    elif phase == Phase.GRASP:
                        target_pose = make_pose(food_grasp_pos)
                        # Gradually close gripper
                        t = phase_step / max(1, phase_durations[phase])
                        gripper_target = 0.04 * (1 - t) + 0.0 * t
                    elif phase == Phase.LIFT:
                        t = phase_step / max(1, phase_durations[phase])
                        pos = [
                            food_grasp_pos[0] * (1-t) + lift_pos[0] * t,
                            food_grasp_pos[1] * (1-t) + lift_pos[1] * t,
                            food_grasp_pos[2] * (1-t) + lift_pos[2] * t,
                        ]
                        target_pose = make_pose(pos)
                        gripper_target = 0.0
                    elif phase == Phase.TRANSPORT:
                        t = phase_step / max(1, phase_durations[phase])
                        pos = [
                            lift_pos[0] * (1-t) + mouth_pos[0] * t,
                            lift_pos[1] * (1-t) + mouth_pos[1] * t,
                            lift_pos[2] * (1-t) + mouth_pos[2] * t,
                        ]
                        target_pose = make_pose(pos)
                        gripper_target = 0.0
                    elif phase == Phase.FEED:
                        target_pose = make_pose(mouth_pos)
                        # Release food
                        t = phase_step / max(1, phase_durations[phase])
                        gripper_target = 0.04 * t
                    elif phase == Phase.RETRACT:
                        t = phase_step / max(1, phase_durations[phase])
                        pos = [
                            mouth_pos[0] * (1-t) + home_pos[0] * t,
                            mouth_pos[1] * (1-t) + home_pos[1] * t,
                            mouth_pos[2] * (1-t) + home_pos[2] * t,
                        ]
                        target_pose = make_pose(pos)
                        gripper_target = 0.04
                    else:
                        break
                    
                    # IK compute
                    ee_pose_w = robot.data.body_pose_w[:, ee_frame_idx]
                    root_pose_w = robot.data.root_pose_w
                    ee_pos_b, ee_quat_b = subtract_frame_transforms(
                        root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                        ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
                    )
                    
                    jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
                    base_rot = root_pose_w[:, 3:7]
                    base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
                    jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
                    jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
                    
                    joint_pos = robot.data.joint_pos[:, arm_joint_ids]
                    
                    ik_controller.set_command(target_pose, ee_pos_b, ee_quat_b)
                    joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

                    # Optional slip augmentation: shake wrist (joint7) during lift/transport.
                    if make_slip and phase in (Phase.LIFT, Phase.TRANSPORT):
                        shake_hz = 2.0
                        joint_pos_des = joint_pos_des.clone()
                        joint_pos_des[0, 6] = joint_pos_des[0, 6] + float(args.slip_shake_j7_amp) * float(
                            np.sin(2.0 * np.pi * float(shake_hz) * float(sim.current_time - ep_start))
                        )
                    
                    # Apply arm + gripper targets
                    full_target = robot.data.joint_pos.clone()
                    full_target[0, arm_joint_ids] = joint_pos_des[0]
                    # Optional slip augmentation: keep a small gap during lift/transport.
                    if make_slip and phase in (Phase.LIFT, Phase.TRANSPORT):
                        gripper_target = max(float(gripper_target), 0.004)
                    full_target[0, 7:9] = float(gripper_target)
                    robot.set_joint_position_target(full_target)
                    robot.write_data_to_sim()
                    
                    sim.step()
                    scene.update(sim.cfg.dt)
                    robot.update(sim.cfg.dt)
                    
                    # Collect observations
                    timestamp = float(sim.current_time - ep_start)
                    
                    rgb = wrist_cam.data.output.get("rgb", None)
                    if rgb is not None:
                        img = rgb[0, :, :, :3]
                        if img.dtype == torch.float32:
                            img = (img * 255).clamp(0, 255).to(torch.uint8)
                        image = img.cpu().numpy()
                    else:
                        image = np.zeros((224, 224, 3), dtype=np.uint8)
                    
                    left_f = contact_left.data.net_forces_w[0]
                    right_f = contact_right.data.net_forces_w[0]
                    if left_f.dim() > 1:
                        left_f = left_f.sum(dim=0)
                    if right_f.dim() > 1:
                        right_f = right_f.sum(dim=0)
                    tactile = torch.cat([left_f[:3], right_f[:3]]).cpu().numpy().astype(np.float32)
                    
                    torque = robot.data.applied_torque[0, :7].cpu().numpy().astype(np.float32)
                    
                    obj_vel = food.data.root_lin_vel_w[0].cpu().numpy().astype(np.float64)
                    palm_vel = robot.data.body_lin_vel_w[0, ee_frame_idx].cpu().numpy().astype(np.float64)
                    
                    contact_force = float(torch.norm(left_f).item() + torch.norm(right_f).item())
                    label = slip_labeler.compute(obj_vel, palm_vel, None, contact_force)
                    
                    if contact_force > 0.01:
                        ep_contact += 1
                    
                    writer.append_step(
                        timestamp=timestamp,
                        image=image,
                        tactile_force=tactile,
                        joint_torque=torque,
                        label=label,
                    )
                    
                    # Advance phase
                    phase_step += 1
                    if phase_step >= phase_durations.get(phase, 999):
                        phase_step = 0
                        if phase == Phase.APPROACH:
                            phase = Phase.DESCEND
                        elif phase == Phase.DESCEND:
                            phase = Phase.GRASP
                        elif phase == Phase.GRASP:
                            phase = Phase.LIFT
                        elif phase == Phase.LIFT:
                            phase = Phase.TRANSPORT
                        elif phase == Phase.TRANSPORT:
                            phase = Phase.FEED
                        elif phase == Phase.FEED:
                            phase = Phase.RETRACT
                        elif phase == Phase.RETRACT:
                            phase = Phase.DONE
                
                writer.set_episode_attr("food_type", food_type)
                writer.set_episode_attr("contact_steps", ep_contact)
                writer.set_episode_attr("slip_v_thresh", float(args.slip_v_thresh))
                writer.set_episode_attr("slip_f_thresh", float(args.slip_f_thresh))
                writer.set_episode_attr("slip_augment", int(make_slip))
                writer.set_episode_attr("slip_augment_prob", float(args.slip_augment_prob))
                writer.set_episode_attr("slip_shake_j7_amp", float(args.slip_shake_j7_amp))
                writer.set_episode_attr("gripper_stiffness", float(args.gripper_stiffness))
                writer.set_episode_attr("gripper_damping", float(args.gripper_damping))
            
            total_steps += args.max_steps
            total_contact += ep_contact
            global_episode_id += 1
            log(f"  Ep {ep_idx+1}/{args.episodes_per_food}: contact={ep_contact}")
    
    log("\n" + "=" * 60)
    log("COLLECTION COMPLETE")
    log(f"Episodes: {global_episode_id}, Steps: {total_steps}")
    log(f"Contact steps: {total_contact} ({100*total_contact/max(1,total_steps):.1f}%)")
    log(f"Output: {output_path} ({output_path.stat().st_size/1024/1024:.1f} MB)")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
