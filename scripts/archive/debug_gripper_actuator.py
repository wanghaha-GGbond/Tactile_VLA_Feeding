#!/usr/bin/env python
"""Debug: Why gripper doesn't respond to position targets."""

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
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass

FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=FRANKA_USD),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0, "panda_joint2": -0.569, "panda_joint3": 0.0,
                "panda_joint4": -2.810, "panda_joint5": 0.0, "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04,  # Fully open
                "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-7]"], 
                stiffness=80.0, 
                damping=4.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"], 
                stiffness=2000.0, 
                damping=100.0,
            ),
        },
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("GRIPPER ACTUATOR DEBUG", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    
    print(f"\nActuators:", flush=True)
    for name, actuator in robot.actuators.items():
        print(f"  {name}:", flush=True)
        print(f"    joint_names: {actuator.joint_names}", flush=True)
        print(f"    joint_indices: {actuator.joint_indices}", flush=True)
        print(f"    stiffness: {actuator.stiffness}", flush=True)
        print(f"    damping: {actuator.damping}", flush=True)
    
    # Initial state
    print(f"\nInitial joint positions:", flush=True)
    for i, name in enumerate(robot.joint_names):
        pos = robot.data.joint_pos[0, i].item()
        print(f"  {name}: {pos:.4f}", flush=True)
    
    print(f"\nDefault joint positions (from config):", flush=True)
    for i, name in enumerate(robot.joint_names):
        default = robot.data.default_joint_pos[0, i].item()
        print(f"  {name}: {default:.4f}", flush=True)
    
    # Test 1: Set position target directly
    print("\n--- Test 1: Using set_joint_position_target ---", flush=True)
    
    for i in range(60):
        # Target: close gripper
        targets = robot.data.default_joint_pos[0].clone()
        targets[7] = 0.0  # Close
        targets[8] = 0.0
        
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        if i % 15 == 0:
            actual = robot.data.joint_pos[0, 7:9]
            target_sent = robot.data.joint_pos_target[0, 7:9]
            print(f"  Step {i:2d}: actual=[{actual[0]:.4f},{actual[1]:.4f}] target_in_data=[{target_sent[0]:.4f},{target_sent[1]:.4f}]", flush=True)
    
    # Test 2: Reset and try write_joint_state_to_sim
    print("\n--- Test 2: Using write_joint_state_to_sim ---", flush=True)
    scene.reset()
    
    # Write initial state with open gripper
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[0, 7] = 0.04
    joint_pos[0, 8] = 0.04
    joint_vel = torch.zeros_like(joint_pos)
    
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    
    sim.step()
    scene.update(sim.cfg.dt)
    
    print(f"  After write_joint_state_to_sim:", flush=True)
    actual = robot.data.joint_pos[0, 7:9]
    print(f"    Finger pos: [{actual[0]:.4f}, {actual[1]:.4f}]", flush=True)
    
    # Now close
    for i in range(60):
        targets = robot.data.joint_pos[0].clone()
        targets[7] = 0.0
        targets[8] = 0.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        if i % 15 == 0:
            actual = robot.data.joint_pos[0, 7:9]
            print(f"  Step {i:2d}: fingers=[{actual[0]:.4f},{actual[1]:.4f}]", flush=True)
    
    # Test 3: Check if actuator mode is correct
    print("\n--- Test 3: Check actuator computed effort ---", flush=True)
    
    targets = robot.data.joint_pos[0].clone()
    targets[7] = 0.04  # Open
    targets[8] = 0.04
    robot.set_joint_position_target(targets.unsqueeze(0))
    
    for i in range(30):
        sim.step()
        scene.update(sim.cfg.dt)
    
    print(f"  With target=0.04:", flush=True)
    actual = robot.data.joint_pos[0, 7:9]
    effort = robot.data.applied_torque[0, 7:9]
    computed = robot.data.computed_torque[0, 7:9]
    print(f"    pos: [{actual[0]:.4f},{actual[1]:.4f}]", flush=True)
    print(f"    applied_torque: [{effort[0]:.4f},{effort[1]:.4f}]", flush=True)
    print(f"    computed_torque: [{computed[0]:.4f},{computed[1]:.4f}]", flush=True)
    
    targets[7] = 0.0  # Close
    targets[8] = 0.0
    robot.set_joint_position_target(targets.unsqueeze(0))
    
    for i in range(30):
        sim.step()
        scene.update(sim.cfg.dt)
    
    print(f"  With target=0.0:", flush=True)
    actual = robot.data.joint_pos[0, 7:9]
    effort = robot.data.applied_torque[0, 7:9]
    computed = robot.data.computed_torque[0, 7:9]
    print(f"    pos: [{actual[0]:.4f},{actual[1]:.4f}]", flush=True)
    print(f"    applied_torque: [{effort[0]:.4f},{effort[1]:.4f}]", flush=True)
    print(f"    computed_torque: [{computed[0]:.4f},{computed[1]:.4f}]", flush=True)
    
    print("\n" + "=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
