#!/usr/bin/env python
"""Debug Franka joint control."""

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
                "panda_joint1": 0.0,
                "panda_joint2": -0.569,
                "panda_joint3": 0.0,
                "panda_joint4": -2.810,
                "panda_joint5": 0.0,
                "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04,
                "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-7]"], stiffness=80.0, damping=4.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], stiffness=2000.0, damping=100.0),
        },
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("FRANKA JOINT DEBUG", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    
    print(f"\nJoint names: {robot.joint_names}", flush=True)
    print(f"Num joints: {robot.num_joints}", flush=True)
    
    # Joint limits
    print(f"\nJoint limits:", flush=True)
    limits = robot.data.joint_limits[0]  # (num_joints, 2)
    for i, name in enumerate(robot.joint_names):
        print(f"  {name}: [{limits[i, 0]:.4f}, {limits[i, 1]:.4f}]", flush=True)
    
    # Find finger joint indices
    finger1_idx = robot.find_joints("panda_finger_joint1")[0]
    finger2_idx = robot.find_joints("panda_finger_joint2")[0]
    print(f"\nFinger joint indices: finger1={finger1_idx}, finger2={finger2_idx}", flush=True)
    
    # Initial positions
    print(f"\nInitial joint positions:", flush=True)
    print(f"  All: {robot.data.joint_pos[0].cpu().numpy()}", flush=True)
    print(f"  Finger1 (idx {finger1_idx}): {robot.data.joint_pos[0, finger1_idx].item():.4f}", flush=True)
    print(f"  Finger2 (idx {finger2_idx}): {robot.data.joint_pos[0, finger2_idx].item():.4f}", flush=True)
    
    # Try to close gripper
    print("\nClosing gripper...", flush=True)
    
    for i in range(60):
        # Create target - close fingers
        targets = robot.data.joint_pos[0].clone()
        targets[finger1_idx] = 0.0
        targets[finger2_idx] = 0.0
        
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        if i % 15 == 0:
            f1 = robot.data.joint_pos[0, finger1_idx].item()
            f2 = robot.data.joint_pos[0, finger2_idx].item()
            print(f"  Step {i:3d}: finger1={f1:.4f}, finger2={f2:.4f}", flush=True)
    
    # Final
    f1 = robot.data.joint_pos[0, finger1_idx].item()
    f2 = robot.data.joint_pos[0, finger2_idx].item()
    print(f"\nFinal: finger1={f1:.4f}, finger2={f2:.4f}", flush=True)
    
    if f1 < 0.01 and f2 < 0.01:
        print("✅ Gripper closed successfully!", flush=True)
    else:
        print("❌ Gripper did not close properly", flush=True)
        
        # Check actuator info
        print("\nActuator debug:", flush=True)
        print(f"  Actuator groups: {list(robot.actuators.keys())}", flush=True)
        for name, actuator in robot.actuators.items():
            print(f"  {name}: {actuator.joint_names}", flush=True)
    
    print("=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
