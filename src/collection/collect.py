#!/usr/bin/env python
"""Franka Panda Feeding Dataset Collection Script.

Collects tactile feeding data with configurable food types and complete feeding motion.

Motion phases:
    1. approach   - Gripper opens, food placed in gripper
    2. grasp      - Close gripper on food
    3. lift       - Lift food up
    4. transport  - Move towards mouth position
    5. feed       - Hold at mouth, release food
    6. retract    - Return to home position

Usage:
    cd /home/fliex/apps/IsaacLab
    
    # Collect all 12 food types, 10 episodes each
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/src/collection/collect.py \
        --episodes-per-food 10 --headless --enable_cameras \
        --output data/feeding_dataset.hdf5
    
    # Collect specific foods
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/src/collection/collect.py \
        --food-types grape strawberry apple \
        --episodes-per-food 20 --headless --enable_cameras
    
    # List available foods
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/src/collection/collect.py --list-foods
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

def log(msg: str, level: str = "INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][{level}] {msg}", flush=True)

# Check if just listing foods (before heavy imports)
if "--list-foods" in sys.argv:
    # Simple food list without Isaac Lab imports
    print("\n" + "=" * 50)
    print("Available Food Types for Collection")
    print("=" * 50)
    foods = {
        "apple":        "sphere   | mass=0.180kg | Red apple",
        "grape":        "sphere   | mass=0.005kg | Purple grape",
        "strawberry":   "sphere   | mass=0.012kg | Red strawberry", 
        "orange_slice": "cylinder | mass=0.020kg | Orange slice",
        "blueberry":    "sphere   | mass=0.002kg | Blue blueberry",
        "carrot_cube":  "cube     | mass=0.008kg | Orange carrot cube",
        "broccoli":     "sphere   | mass=0.015kg | Green broccoli",
        "meat_cube":    "cube     | mass=0.025kg | Brown meat cube",
        "tofu":         "cube     | mass=0.020kg | White tofu",
        "cookie":       "cylinder | mass=0.015kg | Tan cookie",
        "chocolate":    "cube     | mass=0.010kg | Dark chocolate",
        "dumpling":     "sphere   | mass=0.025kg | Cream dumpling",
    }
    for name, desc in foods.items():
        print(f"  {name:15s} | {desc}")
    print("=" * 50)
    print(f"\nTotal: {len(foods)} food types")
    print("\nUsage: --food-types grape apple strawberry ...")
    sys.exit(0)

log("Script started, importing Isaac Lab...")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect Franka feeding dataset")
parser.add_argument("--food-types", nargs="+", default=None, 
                    help="Food types to collect (default: all)")
parser.add_argument("--episodes-per-food", type=int, default=10,
                    help="Episodes per food type")
parser.add_argument("--max-steps", type=int, default=270,
                    help="Max steps per episode (default covers full trajectory)")
parser.add_argument("--output", "-o", type=str, 
                    default="data/sim_tactile_data/feeding_dataset.hdf5")
parser.add_argument("--seed", type=int, default=42)

# Slip labeling / augmentation
parser.add_argument("--slip-v-thresh", type=float, default=0.01,
                    help="Slip tangential velocity threshold (m/s)")
parser.add_argument("--slip-f-thresh", type=float, default=0.3,
                    help="Contact gating normal-force threshold (N)")
parser.add_argument("--slip-augment", action="store_true",
                    help="Enable slip augmentation (looser grasp + shaking during motion)")
parser.add_argument("--slip-augment-prob", type=float, default=0.3,
                    help="Probability of enabling slip augmentation per-episode")
parser.add_argument("--slip-grip-gap", type=float, default=0.004,
                    help="If slip-augment: keep gripper at least this open (m) during motion")
parser.add_argument("--slip-shake-j7-amp", type=float, default=0.25,
                    help="If slip-augment: joint7 shake amplitude (rad)")
parser.add_argument("--slip-shake-hz", type=float, default=2.0,
                    help="If slip-augment: joint7 shake frequency (Hz)")

# Arm motion (joint-space trajectory)
parser.add_argument("--enable-arm-motion", action="store_true",
                    help="Move the arm through lift/transport/feed/retract phases (joint-space)")
parser.add_argument("--list-foods", action="store_true", help="List available foods and exit")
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
from isaaclab.assets import Articulation, RigidObject
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, ContactSensor
from isaaclab.sim import SimulationContext, SimulationCfg

# Project imports
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.collection.foods import FOOD_CONFIGS, get_all_food_names, get_food_spawn_cfg
from src.collection.policy import FeedingPolicy, FeedingPolicyConfig, FeedingPhase
from src.collection.scene import FeedingSceneCfg
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig

log("All modules imported")


def progress_bar(current: int, total: int, prefix: str = "", width: int = 40) -> str:
    """Create a text progress bar."""
    pct = current / max(1, total)
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r{prefix}[{bar}] {current}/{total} ({pct*100:.1f}%)"


def main():
    log("=" * 60)
    log("Franka Panda Feeding Dataset Collection")
    log("=" * 60)
    
    np.random.seed(args.seed)
    
    # Determine food types to collect
    if args.food_types:
        food_types = args.food_types
        # Validate
        for ft in food_types:
            if ft not in FOOD_CONFIGS:
                log(f"Unknown food type: {ft}", "ERROR")
                log(f"Available: {get_all_food_names()}")
                return
    else:
        food_types = get_all_food_names()
    
    total_episodes = len(food_types) * args.episodes_per_food
    log(f"Food types: {food_types}")
    log(f"Episodes per food: {args.episodes_per_food}")
    log(f"Total episodes: {total_episodes}")
    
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
    
    # Store home position
    home_arm_pos = robot.data.joint_pos[0, :7].clone()
    
    # Setup slip labeler
    slip_labeler = SlipLabeler(SlipLabelerConfig(
        v_tangent_thresh=float(args.slip_v_thresh),
        normal_force_thresh=float(args.slip_f_thresh),
    ))

    # Simple joint-space target poses for arm motion (heuristics; no IK)
    lift_arm_pos = home_arm_pos.clone()
    lift_arm_pos[1] = lift_arm_pos[1] + 0.25
    lift_arm_pos[3] = lift_arm_pos[3] + 0.20

    mouth_arm_pos = home_arm_pos.clone()
    mouth_arm_pos[0] = mouth_arm_pos[0] + 0.50
    mouth_arm_pos[1] = mouth_arm_pos[1] + 0.35
    mouth_arm_pos[3] = mouth_arm_pos[3] + 0.45
    mouth_arm_pos[5] = mouth_arm_pos[5] - 0.25

    def _lerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
        tt = float(np.clip(t, 0.0, 1.0))
        return a * (1.0 - tt) + b * tt

    def _arm_target_from_policy(policy: FeedingPolicy) -> torch.Tensor:
        if not args.enable_arm_motion:
            return home_arm_pos

        phase = policy.current_phase
        phase_len = max(1, policy.get_phase_duration(phase))
        prog = float(policy.step_in_phase) / float(phase_len)

        if phase in [FeedingPhase.APPROACH, FeedingPhase.GRASP]:
            return home_arm_pos
        if phase == FeedingPhase.LIFT:
            return _lerp(home_arm_pos, lift_arm_pos, prog)
        if phase == FeedingPhase.TRANSPORT:
            return _lerp(lift_arm_pos, mouth_arm_pos, prog)
        if phase == FeedingPhase.FEED:
            return mouth_arm_pos
        if phase == FeedingPhase.RETRACT:
            return _lerp(mouth_arm_pos, home_arm_pos, prog)

        return home_arm_pos
    
    # Prepare output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Collection stats
    total_steps_collected = 0
    total_contact_steps = 0
    global_episode_id = 0
    
    log("-" * 60)
    
    for food_type in food_types:
        food_cfg = FOOD_CONFIGS[food_type]
        log(f"\n▶ Collecting: {food_type} ({args.episodes_per_food} episodes)")
        log(f"  Shape: {food_cfg.shape}, Mass: {food_cfg.mass:.3f}kg")
        
        for ep_in_food in range(args.episodes_per_food):
            # Reset scene
            scene.reset()
            
            # Update home position after reset
            home_arm_pos = robot.data.joint_pos[0, :7].clone()
            
            # Create policy with some randomization
            policy_cfg = FeedingPolicyConfig(
                grasp_steps=60 + np.random.randint(-10, 10),
                lift_height=0.25 + np.random.uniform(-0.05, 0.1),
                mouth_pos=(
                    0.35 + np.random.uniform(-0.05, 0.05),
                    0.25 + np.random.uniform(-0.1, 0.1),
                    0.45 + np.random.uniform(-0.05, 0.05),
                ),
            )
            policy = FeedingPolicy(policy_cfg)

            make_slip = bool(args.slip_augment and (np.random.rand() < float(args.slip_augment_prob)))
            
            # Open gripper and stabilize
            for _ in range(30):
                target = robot.data.joint_pos.clone()
                target[0, :7] = home_arm_pos
                target[0, 7:9] = 0.04
                robot.set_joint_position_target(target)
                robot.write_data_to_sim()
                sim.step()
                scene.update(sim.cfg.dt)
            
            # Get EE position and place food between fingers
            ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
            food_offset = np.array([0.0, 0.0, -0.04])
            food_offset += np.random.uniform(-0.005, 0.005, size=3)  # Small randomness
            food_pos = ee_pos + food_offset
            
            food_pos_tensor = torch.tensor([food_pos], device=sim.device)
            food_rot_tensor = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
            food.write_root_pose_to_sim(torch.cat([food_pos_tensor, food_rot_tensor], dim=-1))
            
            sim.step()
            scene.update(sim.cfg.dt)
            
            ep_start_time = sim.current_time
            ep_contact_steps = 0
            ep_steps = 0
            
            with EpisodeHdf5Writer(
                path=str(output_path),
                episode_id=global_episode_id,
                schema=DEFAULT_SCHEMA,
                config=Hdf5WriterConfig(),
                meta={"seed": args.seed, "dt": sim.cfg.dt, "food_types": food_types} if global_episode_id == 0 else None,
            ) as writer:
                
                for step in range(args.max_steps):
                    ep_steps = step + 1
                    print(progress_bar(
                        ep_in_food * args.max_steps + step + 1,
                        args.episodes_per_food * args.max_steps,
                        prefix=f"{food_type} Ep{ep_in_food+1}/{args.episodes_per_food} "
                    ), end="")
                    
                    # Observations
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
                    
                    # Velocities for slip detection
                    obj_vel = food.data.root_lin_vel_w[0].cpu().numpy().astype(np.float64)
                    palm_vel = robot.data.body_lin_vel_w[0, palm_idx].cpu().numpy().astype(np.float64)
                    
                    # Slip label
                    # IMPORTANT: do NOT use (left+right) net force magnitude for contact gating.
                    # In a symmetric two-finger grasp, forces can cancel out.
                    left_mag = float(torch.norm(left_f).item())
                    right_mag = float(torch.norm(right_f).item())
                    contact_force = left_mag + right_mag

                    # For two-finger grasp we don't have a reliable single contact normal.
                    # Pass None and gate using total contact force.
                    label = slip_labeler.compute(obj_vel, palm_vel, None, contact_force)

                    if contact_force > 0.01:
                        ep_contact_steps += 1
                    
                    # Write step
                    writer.append_step(
                        timestamp=timestamp,
                        image=image,
                        tactile_force=tactile,
                        joint_torque=torque,
                        label=label,
                    )
                    
                    # Update policy
                    grip_target, done = policy.step()

                    # Arm target (optionally moving to mouth)
                    arm_target = _arm_target_from_policy(policy)

                    # Optional slip augmentation: loosen grasp and shake wrist during motion
                    if make_slip and policy.current_phase in [FeedingPhase.LIFT, FeedingPhase.TRANSPORT]:
                        grip_target = max(float(grip_target), float(args.slip_grip_gap))
                    if make_slip and policy.current_phase == FeedingPhase.TRANSPORT:
                        arm_target = arm_target.clone()
                        arm_target[6] = arm_target[6] + float(args.slip_shake_j7_amp) * float(
                            np.sin(2.0 * np.pi * float(args.slip_shake_hz) * float(timestamp))
                        )
                    
                    # Apply joint targets
                    target = robot.data.joint_pos.clone()
                    target[0, :7] = arm_target
                    target[0, 7:9] = grip_target
                    robot.set_joint_position_target(target)
                    
                    robot.write_data_to_sim()
                    sim.step()
                    scene.update(sim.cfg.dt)
                    
                    if done:
                        break
                
                # Add episode metadata
                writer.set_episode_attr("food_type", food_type)
                writer.set_episode_attr("food_mass", food_cfg.mass)
                writer.set_episode_attr("food_shape", food_cfg.shape)
                writer.set_episode_attr("contact_steps", ep_contact_steps)
                writer.set_episode_attr("slip_v_thresh", float(args.slip_v_thresh))
                writer.set_episode_attr("slip_f_thresh", float(args.slip_f_thresh))
                writer.set_episode_attr("slip_augment", int(make_slip))
                writer.set_episode_attr("arm_motion", int(bool(args.enable_arm_motion)))
                
            total_steps_collected += ep_steps
            total_contact_steps += ep_contact_steps
            global_episode_id += 1
        
        print(f"\n  ✓ {food_type}: {args.episodes_per_food} episodes collected")
    
    log("\n" + "=" * 60)
    log("COLLECTION COMPLETE")
    log("=" * 60)
    log(f"Total episodes: {global_episode_id}")
    log(f"Total steps: {total_steps_collected}")
    log(f"Contact steps: {total_contact_steps} ({100*total_contact_steps/max(1,total_steps_collected):.1f}%)")
    log(f"Output: {output_path}")
    log(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
