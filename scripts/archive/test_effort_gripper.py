#!/usr/bin/env python
"""Test gripper with effort control instead of position control."""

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

# Try a different Franka USD - the standard one
FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class SceneCfg(InteractiveSceneCfg):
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
            # Use effort control for gripper (stiffness=0)
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"], 
                stiffness=0.0,  # No position control
                damping=10.0,
                effort_limit=100.0,  # Allow high effort
            ),
        },
    )
    
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.015,  # 15mm radius = 30mm diameter
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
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
    print("EFFORT CONTROL GRIPPER TEST", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    ball: RigidObject = scene["ball"]
    contact_left: ContactSensor = scene["contact_left"]
    contact_right: ContactSensor = scene["contact_right"]
    
    left_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_idx = robot.find_bodies("panda_rightfinger")[0][0]
    
    print(f"\nActuator info:", flush=True)
    for name, act in robot.actuators.items():
        print(f"  {name}: stiffness={act.stiffness}, damping={act.damping}", flush=True)
    
    # Initial gripper state
    grip = robot.data.joint_pos[0, 7:9]
    print(f"\nInitial gripper: [{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    # Test 1: Apply positive effort to OPEN gripper
    print("\n--- Test 1: Apply OPENING effort (+10) ---", flush=True)
    for i in range(60):
        effort = torch.zeros(1, 9, device=sim.device)
        effort[0, 7] = 10.0  # Positive = open
        effort[0, 8] = 10.0
        robot.set_joint_effort_target(effort)
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        if i % 15 == 0:
            grip = robot.data.joint_pos[0, 7:9]
            print(f"  Step {i:2d}: gripper=[{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    grip = robot.data.joint_pos[0, 7:9]
    print(f"  Final: gripper=[{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    # Test 2: Apply negative effort to CLOSE gripper
    print("\n--- Test 2: Apply CLOSING effort (-10) ---", flush=True)
    for i in range(60):
        effort = torch.zeros(1, 9, device=sim.device)
        effort[0, 7] = -10.0  # Negative = close
        effort[0, 8] = -10.0
        robot.set_joint_effort_target(effort)
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        if i % 15 == 0:
            grip = robot.data.joint_pos[0, 7:9]
            print(f"  Step {i:2d}: gripper=[{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    grip = robot.data.joint_pos[0, 7:9]
    print(f"  Final: gripper=[{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    # Test 3: Open gripper, place ball, close with effort
    print("\n--- Test 3: Grasp ball with effort control ---", flush=True)
    
    # Open
    for i in range(60):
        effort = torch.zeros(1, 9, device=sim.device)
        effort[0, 7] = 20.0
        effort[0, 8] = 20.0
        robot.set_joint_effort_target(effort)
        sim.step()
        scene.update(sim.cfg.dt)
    
    grip = robot.data.joint_pos[0, 7:9]
    print(f"  Opened to: [{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
    
    # Place ball
    left_pos = robot.data.body_pos_w[0, left_idx]
    right_pos = robot.data.body_pos_w[0, right_idx]
    ball_target = (left_pos + right_pos) / 2
    ball_pose = torch.cat([ball_target.unsqueeze(0), torch.tensor([[1,0,0,0]], device=sim.device)], dim=-1)
    ball.write_root_pose_to_sim(ball_pose)
    ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    
    # Settle
    for _ in range(30):
        effort = torch.zeros(1, 9, device=sim.device)
        effort[0, 7] = 5.0  # Small opening force
        effort[0, 8] = 5.0
        robot.set_joint_effort_target(effort)
        sim.step()
        scene.update(sim.cfg.dt)
    
    ball_pos = ball.data.root_pos_w[0]
    print(f"  Ball placed at: [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
    
    # Close gripper with effort
    max_force_left = 0.0
    max_force_right = 0.0
    
    for i in range(90):
        effort = torch.zeros(1, 9, device=sim.device)
        effort[0, 7] = -20.0  # Closing force
        effort[0, 8] = -20.0
        robot.set_joint_effort_target(effort)
        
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
            print(f"  Step {i:2d}: grip=[{grip[0]:.4f},{grip[1]:.4f}] ball_z={ball_pos[2]:.4f} |F_L|={mag_left:.2f} |F_R|={mag_right:.2f}", flush=True)
    
    print(f"\n  Max forces: left={max_force_left:.4f}, right={max_force_right:.4f}", flush=True)
    
    if max_force_left > 0.1 or max_force_right > 0.1:
        print("\n✅ Contact forces detected with effort control!", flush=True)
    else:
        print("\n❌ Still no contact forces.", flush=True)
        grip = robot.data.joint_pos[0, 7:9]
        ball_pos = ball.data.root_pos_w[0]
        print(f"   Final grip: [{grip[0]:.4f}, {grip[1]:.4f}]", flush=True)
        print(f"   Final ball: [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
    
    print("=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
