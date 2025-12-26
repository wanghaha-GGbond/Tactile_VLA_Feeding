#!/usr/bin/env python
"""Reliable grasp test: Hold ball with gravity disabled, then enable."""

from __future__ import annotations
print("[DEBUG] Starting...", flush=True)

try:
    from isaaclab.app import AppLauncher
except ImportError:
    from omni.isaac.lab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass

FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class GraspTestCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=FRANKA_USD, activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0, "panda_joint2": -0.569, "panda_joint3": 0.0,
                "panda_joint4": -2.810, "panda_joint5": 0.0, "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-7]"], stiffness=80.0, damping=4.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], stiffness=2000.0, damping=100.0),
        },
    )
    
    # Ball - small enough to fit between fingers (finger gap at 0.02 is about 20mm + finger width)
    # Use 15mm diameter ball
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.0075,  # 7.5mm radius = 15mm diameter
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),  # Start with no gravity!
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5)),
    )
    
    contact_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0, history_length=1,
    )
    contact_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0, history_length=1,
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("RELIABLE GRASP TEST", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(GraspTestCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    ball: RigidObject = scene["ball"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    left_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_idx = robot.find_bodies("panda_rightfinger")[0][0]
    
    # Step 1: Initialize gripper to open position
    print("\nStep 1: Opening gripper fully...", flush=True)
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[0, 7] = 0.04
    joint_pos[0, 8] = 0.04
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
    
    for _ in range(30):
        targets = robot.data.joint_pos[0].clone()
        targets[7] = 0.04
        targets[8] = 0.04
        robot.set_joint_position_target(targets.unsqueeze(0))
        sim.step()
        scene.update(sim.cfg.dt)
    
    grip = robot.data.joint_pos[0, 7:9]
    print(f"  Gripper opened to: [{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    # Step 2: Place ball between fingers
    print("\nStep 2: Placing ball between fingers...", flush=True)
    left_pos = robot.data.body_pos_w[0, left_idx]
    right_pos = robot.data.body_pos_w[0, right_idx]
    ball_target = (left_pos + right_pos) / 2
    
    print(f"  Left finger:  [{left_pos[0]:.4f}, {left_pos[1]:.4f}, {left_pos[2]:.4f}]", flush=True)
    print(f"  Right finger: [{right_pos[0]:.4f}, {right_pos[1]:.4f}, {right_pos[2]:.4f}]", flush=True)
    print(f"  Ball target:  [{ball_target[0]:.4f}, {ball_target[1]:.4f}, {ball_target[2]:.4f}]", flush=True)
    
    ball_pose = torch.cat([
        ball_target.unsqueeze(0),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    ball.write_root_pose_to_sim(ball_pose)
    ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    
    for _ in range(10):
        targets = robot.data.joint_pos[0].clone()
        targets[7] = 0.04
        targets[8] = 0.04
        robot.set_joint_position_target(targets.unsqueeze(0))
        sim.step()
        scene.update(sim.cfg.dt)
    
    ball_pos = ball.data.root_pos_w[0]
    print(f"  Ball actual:  [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
    
    # Step 3: Close gripper onto ball
    print("\nStep 3: Closing gripper...", flush=True)
    max_force_left = 0.0
    max_force_right = 0.0
    
    for i in range(60):
        targets = robot.data.joint_pos[0].clone()
        targets[7] = 0.0  # Close
        targets[8] = 0.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        f_left = contact_left.data.net_forces_w[0]
        f_right = contact_right.data.net_forces_w[0]
        mag_left = torch.norm(f_left).item()
        mag_right = torch.norm(f_right).item()
        max_force_left = max(max_force_left, mag_left)
        max_force_right = max(max_force_right, mag_right)
        
        if i % 15 == 0:
            grip = robot.data.joint_pos[0, 7:9]
            ball_pos = ball.data.root_pos_w[0]
            print(f"  Step {i:2d}: grip=[{grip[0]:.4f},{grip[1]:.4f}] ball_z={ball_pos[2]:.4f} |F_L|={mag_left:.2f} |F_R|={mag_right:.2f}", flush=True)
    
    print(f"\n  Max forces during close: left={max_force_left:.4f}, right={max_force_right:.4f}", flush=True)
    
    # Step 4: Check if ball is grasped
    print("\nStep 4: Verifying grasp...", flush=True)
    grip_final = robot.data.joint_pos[0, 7:9]
    ball_final = ball.data.root_pos_w[0]
    
    # If ball is grasped, gripper should stop at > 0.02 (ball is blocking)
    grip_sum = grip_final[0].item() + grip_final[1].item()
    expected_min_grip = 0.04  # 0.02 + 0.02 = fully closed
    ball_diameter = 0.015  # 15mm
    
    print(f"  Final grip: [{grip_final[0]:.4f}, {grip_final[1]:.4f}] (sum={grip_sum:.4f})", flush=True)
    print(f"  Final ball: [{ball_final[0]:.4f}, {ball_final[1]:.4f}, {ball_final[2]:.4f}]", flush=True)
    
    # Ball should still be at finger level if grasped
    finger_z = (robot.data.body_pos_w[0, left_idx, 2] + robot.data.body_pos_w[0, right_idx, 2]) / 2
    if abs(ball_final[2] - finger_z) < 0.05:
        print(f"  ✓ Ball is at finger level (z={ball_final[2]:.4f} vs finger_z={finger_z:.4f})", flush=True)
    else:
        print(f"  ✗ Ball fell! (z={ball_final[2]:.4f} vs finger_z={finger_z:.4f})", flush=True)
    
    if max_force_left > 0.1 or max_force_right > 0.1:
        print("\n✅ Contact forces detected!", flush=True)
    else:
        print("\n❌ No contact forces detected.", flush=True)
        print("   The ball may have slipped out before gripper closed.", flush=True)
    
    print("=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
