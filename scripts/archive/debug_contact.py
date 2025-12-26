#!/usr/bin/env python
"""Debug script to investigate contact sensor issues."""

from __future__ import annotations
import sys
import time

print("[DEBUG] Starting...", flush=True)

try:
    from isaaclab.app import AppLauncher
except ImportError:
    from omni.isaac.lab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

print("[DEBUG] Launching Isaac Sim...", flush=True)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
print("[DEBUG] Isaac Sim launched", flush=True)

import torch
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass

print("[DEBUG] All imports done", flush=True)

FRANKA_USD = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.0/Isaac/Robots/Franka/franka_instanceable.usd"

@configclass
class DebugSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=FRANKA_USD, 
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0, "panda_joint2": 0.3, "panda_joint3": 0.0,
                "panda_joint4": -1.8, "panda_joint5": 0.0, "panda_joint6": 2.3,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-7]"],
                stiffness=80.0, damping=4.0,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"],
                stiffness=2e3, damping=1e2,
            ),
        },
    )
    
    # Food sphere - MUST have activate_contact_sensors=True for contact detection!
    food = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Food",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            activate_contact_sensors=True,  # KEY: Enable contact sensors on food too!
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5)),
    )
    
    # Contact sensor on fingers - NO filter to catch all contacts
    contact_all = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_.*finger",
        update_period=0.0, 
        history_length=1,
        debug_vis=True,
    )
    
    # Contact sensor with filter for food only
    contact_food = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_.*finger",
        update_period=0.0,
        history_length=1,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
    )


def main():
    print("\n" + "=" * 60)
    print("CONTACT SENSOR DEBUG")
    print("=" * 60)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(DebugSceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    robot: Articulation = scene["robot"]
    food: RigidObject = scene["food"]
    contact_all: ContactSensor = scene["contact_all"]
    contact_food: ContactSensor = scene["contact_food"]
    
    print(f"\n📦 Robot bodies: {robot.body_names}")
    print(f"📦 Contact sensor (all) bodies: {contact_all.body_names}")
    print(f"📦 Contact sensor (food) bodies: {contact_food.body_names}")
    
    left_idx = robot.find_bodies("panda_leftfinger")[0][0]
    right_idx = robot.find_bodies("panda_rightfinger")[0][0]
    print(f"\n🖐️ Finger body indices: left={left_idx}, right={right_idx}")
    
    # Step a few times to settle
    for _ in range(10):
        sim.step()
        scene.update(sim.cfg.dt)
    
    left_pos = robot.data.body_pos_w[0, left_idx]
    right_pos = robot.data.body_pos_w[0, right_idx]
    food_pos = food.data.root_pos_w[0]
    
    print(f"\n📍 Initial positions:")
    print(f"   Left finger:  [{left_pos[0]:.4f}, {left_pos[1]:.4f}, {left_pos[2]:.4f}]")
    print(f"   Right finger: [{right_pos[0]:.4f}, {right_pos[1]:.4f}, {right_pos[2]:.4f}]")
    print(f"   Food:         [{food_pos[0]:.4f}, {food_pos[1]:.4f}, {food_pos[2]:.4f}]")
    
    # Test 1: Move food directly into left finger and check contact
    print("\n🧪 TEST 1: Move food INTO left finger...")
    food_pose = torch.cat([
        left_pos.unsqueeze(0),  # Exactly at left finger position
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    food.write_root_pose_to_sim(food_pose)
    food.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))  # Zero velocity
    
    for i in range(20):
        sim.step()
        scene.update(sim.cfg.dt)
        
        f_all = contact_all.data.net_forces_w[0]
        f_food = contact_food.data.net_forces_w[0]
        f_mag = torch.norm(f_all).item()
        
        if i % 5 == 0:
            food_pos = food.data.root_pos_w[0]
            print(f"   Step {i}: food=[{food_pos[0]:.3f},{food_pos[1]:.3f},{food_pos[2]:.3f}] |F|={f_mag:.4f}")
    
    print(f"\n   Final contact_all force: {contact_all.data.net_forces_w[0].cpu().numpy()}")
    
    # Test 2: Drop food from above onto open gripper
    print("\n🧪 TEST 2: Drop food onto open gripper from above...")
    
    # Reset scene
    scene.reset()
    for _ in range(10):
        sim.step()
        scene.update(sim.cfg.dt)
    
    # Position food above the gripper
    left_pos = robot.data.body_pos_w[0, left_idx]
    right_pos = robot.data.body_pos_w[0, right_idx]
    finger_mid = (left_pos + right_pos) / 2
    drop_pos = finger_mid.clone()
    drop_pos[2] += 0.1  # 10cm above
    
    print(f"   Dropping from: [{drop_pos[0]:.4f}, {drop_pos[1]:.4f}, {drop_pos[2]:.4f}]")
    
    food_pose = torch.cat([
        drop_pos.unsqueeze(0),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    food.write_root_pose_to_sim(food_pose)
    food.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    
    # Let it fall
    max_force_seen = 0.0
    for i in range(100):
        sim.step()
        scene.update(sim.cfg.dt)
        
        f_all = contact_all.data.net_forces_w[0]
        f_mag = torch.norm(f_all).item()
        max_force_seen = max(max_force_seen, f_mag)
        
        food_pos = food.data.root_pos_w[0]
        if i % 20 == 0:
            print(f"   Step {i}: food_z={food_pos[2]:.4f} |F|={f_mag:.4f}")
    
    print(f"\n   Max force seen during fall: {max_force_seen:.4f}")
    
    # Test 3: Close gripper while food is on ground
    print("\n🧪 TEST 3: Place food on ground, push robot hand onto it...")
    
    scene.reset()
    for _ in range(10):
        sim.step()
        scene.update(sim.cfg.dt)
    
    # Put food on ground at known position
    food_ground_pos = torch.tensor([[0.4, 0.0, 0.03]], device=sim.device)  # Just above ground
    food_pose = torch.cat([
        food_ground_pos,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    food.write_root_pose_to_sim(food_pose)
    
    # Move robot to push down on food (set joint targets)
    print("   Moving robot down towards food...")
    for i in range(100):
        targets = robot.data.joint_pos[0].clone()
        # Move joint 2 and 4 to lower the end effector
        targets[1] = 0.8  # More forward/down
        targets[3] = -1.5  # Less bend
        targets[5] = 2.0
        targets[7] = 0.0  # Close gripper
        targets[8] = 0.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        f_all = contact_all.data.net_forces_w[0]
        f_mag = torch.norm(f_all).item()
        
        if f_mag > 0.01 or i % 25 == 0:
            left_pos = robot.data.body_pos_w[0, left_idx]
            food_pos = food.data.root_pos_w[0]
            print(f"   Step {i}: finger_z={left_pos[2]:.4f} food_z={food_pos[2]:.4f} |F|={f_mag:.4f}")
    
    print("\n" + "=" * 60)
    print("DEBUG COMPLETE")
    print("=" * 60)
    
    simulation_app.close()


if __name__ == "__main__":
    main()
