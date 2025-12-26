#!/usr/bin/env python
"""Test contact sensor with Franka specifically."""

from __future__ import annotations
import sys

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

print("[DEBUG] Imports done", flush=True)

FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class FrankaContactTestCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
    # Franka robot - start with gripper pointing down, fingers open
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=FRANKA_USD,
            activate_contact_sensors=True,  # Enable contact on robot
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": 0.5,  # Forward
                "panda_joint3": 0.0,
                "panda_joint4": -1.5,  # Down
                "panda_joint5": 0.0,
                "panda_joint6": 2.0,
                "panda_joint7": 0.785,
                "panda_finger_joint1": 0.04,  # Open
                "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-7]"], stiffness=80.0, damping=4.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], stiffness=2e3, damping=1e2),
        },
    )
    
    # Small sphere that will be grasped
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.015,  # 15mm radius = 30mm diameter, fits in gripper
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            activate_contact_sensors=True,  # Enable contact on ball too
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, 0.5)),  # Will be repositioned
    )
    
    # Contact sensor on left finger
    contact_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0,
        history_length=1,
    )
    
    # Contact sensor on right finger  
    contact_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0,
        history_length=1,
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("FRANKA CONTACT TEST", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(FrankaContactTestCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    ball: RigidObject = scene["ball"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    print(f"Contact left bodies: {contact_left.body_names}", flush=True)
    print(f"Contact right bodies: {contact_right.body_names}", flush=True)
    
    left_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_idx = robot.find_bodies("panda_rightfinger")[0][0]
    
    # Settle
    for _ in range(30):
        sim.step()
        scene.update(sim.cfg.dt)
    
    # Get finger positions
    left_pos = robot.data.body_pos_w[0, left_idx]
    right_pos = robot.data.body_pos_w[0, right_idx]
    finger_mid = (left_pos + right_pos) / 2
    
    print(f"\nFinger positions:", flush=True)
    print(f"  Left:  [{left_pos[0]:.4f}, {left_pos[1]:.4f}, {left_pos[2]:.4f}]", flush=True)
    print(f"  Right: [{right_pos[0]:.4f}, {right_pos[1]:.4f}, {right_pos[2]:.4f}]", flush=True)
    print(f"  Mid:   [{finger_mid[0]:.4f}, {finger_mid[1]:.4f}, {finger_mid[2]:.4f}]", flush=True)
    
    # Place ball between fingers
    print("\nPlacing ball between fingers...", flush=True)
    ball_pose = torch.cat([
        finger_mid.unsqueeze(0),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    ball.write_root_pose_to_sim(ball_pose)
    ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    
    # Step to apply
    sim.step()
    scene.update(sim.cfg.dt)
    
    ball_pos = ball.data.root_pos_w[0]
    print(f"  Ball at: [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
    
    # Close gripper
    print("\nClosing gripper...", flush=True)
    max_force_left = 0.0
    max_force_right = 0.0
    
    for i in range(100):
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
        
        if i % 20 == 0:
            grip = robot.data.joint_pos[0, 7:9]
            ball_pos = ball.data.root_pos_w[0]
            print(f"  Step {i:3d}: grip=[{grip[0]:.4f},{grip[1]:.4f}] ball_z={ball_pos[2]:.4f} |F_L|={mag_left:.4f} |F_R|={mag_right:.4f}", flush=True)
    
    print(f"\nMax forces: left={max_force_left:.4f}, right={max_force_right:.4f}", flush=True)
    
    if max_force_left > 0.1 or max_force_right > 0.1:
        print("✅ Contact detected on Franka fingers!", flush=True)
    else:
        print("❌ No contact detected on Franka fingers", flush=True)
        
        # Debug: check if ball is still there
        ball_pos = ball.data.root_pos_w[0]
        print(f"   Ball final position: [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
        
        left_pos = robot.data.body_pos_w[0, left_idx]
        right_pos = robot.data.body_pos_w[0, right_idx]
        print(f"   Left finger: [{left_pos[0]:.4f}, {left_pos[1]:.4f}, {left_pos[2]:.4f}]", flush=True)
        print(f"   Right finger: [{right_pos[0]:.4f}, {right_pos[1]:.4f}, {right_pos[2]:.4f}]", flush=True)
    
    print("=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
