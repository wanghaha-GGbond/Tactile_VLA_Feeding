#!/usr/bin/env python3
"""Calibrate IK solver by comparing with Isaac Sim FK."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
args = parser.parse_args()

from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

import sys
sys.path.insert(0, "/home/fliex/Tactile_VLA_Feeding")
from src.ik.franka_ik import FrankaPandaIK


FRANKA_CFG = ArticulationCfg(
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


@configclass
class TestSceneCfg(InteractiveSceneCfg):
    num_envs: int = 1
    env_spacing: float = 2.5
    
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    
    robot: ArticulationCfg = FRANKA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    
    food: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Food",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.46)),
    )
    
    contact_left: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
        history_length=1,
    )
    
    contact_right: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Food"],
        history_length=1,
    )


def main():
    """Test FK comparison and grasp."""
    
    sim_cfg = sim_utils.SimulationCfg(dt=1/60, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)
    
    scene_cfg = TestSceneCfg(num_envs=1)
    scene = InteractiveScene(scene_cfg)
    
    sim.reset()
    
    robot = scene["robot"]
    food = scene["food"]
    contact_left = scene["contact_left"]
    contact_right = scene["contact_right"]
    
    # Find body indices
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    gripper_joint_ids = robot.find_joints(["panda_finger_joint.*"])[0]
    
    print("\n=== FK Comparison: Our IK vs Isaac Sim ===")
    
    ik_solver = FrankaPandaIK()
    
    # Test several joint configurations
    test_configs = [
        np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741]),  # Home
        np.array([0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785]),       # Stretched
        np.array([0.5, -0.5, 0.3, -2.0, 0.2, 2.5, 0.5]),          # Random
    ]
    
    for i, joints in enumerate(test_configs):
        # Set joint positions in sim
        scene.reset()
        robot.update(sim.cfg.dt)
        
        target = robot.data.joint_pos.clone()
        target[0, :7] = torch.tensor(joints, device=sim.device)
        robot.set_joint_position_target(target)
        
        # Step to reach target
        for _ in range(60):
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim.cfg.dt)
        
        # Get actual positions from Isaac Sim
        sim_joints = robot.data.joint_pos[0, :7].cpu().numpy()
        sim_ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
        
        # Compute with our FK
        our_pos, our_rot = ik_solver.forward_kinematics(sim_joints)
        
        print(f"\nConfig {i+1}:")
        print(f"  Target joints: {np.rad2deg(joints)}")
        print(f"  Actual joints: {np.rad2deg(sim_joints)}")
        print(f"  Isaac Sim EE:  {sim_ee_pos}")
        print(f"  Our FK EE:     {our_pos}")
        print(f"  Position diff: {np.linalg.norm(sim_ee_pos - our_pos):.4f}")
    
    # Now let's try a simple approach: use Isaac Sim's FK directly
    print("\n\n=== Direct Position Control Test ===")
    print("Instead of using IK, let's directly control joints to reach food")
    
    scene.reset()
    robot.update(sim.cfg.dt)
    
    # Get food position
    food_pos = food.data.root_pos_w[0].cpu().numpy()
    print(f"Food position: {food_pos}")
    
    # Get current EE position
    ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
    print(f"Initial EE position: {ee_pos}")
    
    # Try joint positions that should reach the food area
    # Based on test_official_franka.py, we know what works
    # Let's systematically search for a good configuration
    
    print("\n=== Searching for joints that reach the food ===")
    
    best_joints = None
    best_dist = float('inf')
    
    # Grid search over key joints
    for j2 in np.linspace(0.2, 1.0, 5):  # joint 2 (shoulder pitch)
        for j4 in np.linspace(-2.5, -1.0, 5):  # joint 4 (elbow)
            for j6 in np.linspace(1.5, 2.8, 5):  # joint 6 (wrist)
                joints = np.array([0.0, j2, 0.0, j4, 0.0, j6, 0.785])
                
                # Set and step
                target = robot.data.joint_pos.clone()
                target[0, :7] = torch.tensor(joints, device=sim.device)
                target[0, 7:9] = 0.04
                robot.set_joint_position_target(target)
                
                for _ in range(30):
                    robot.write_data_to_sim()
                    sim.step()
                    robot.update(sim.cfg.dt)
                
                ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
                
                # Check distance to food (x,y only for reaching, z for height)
                target_pos = np.array([food_pos[0], food_pos[1], food_pos[2] + 0.06])
                dist = np.linalg.norm(ee_pos - target_pos)
                
                if dist < best_dist:
                    best_dist = dist
                    best_joints = joints.copy()
                    print(f"  Better: j2={j2:.2f}, j4={j4:.2f}, j6={j6:.2f} -> dist={dist:.4f}")
    
    print(f"\nBest configuration found:")
    print(f"  Joints (rad): {best_joints}")
    print(f"  Distance to target: {best_dist:.4f}")
    
    # Now test grasping with the best configuration
    print("\n=== Grasp Test with Best Configuration ===")
    
    scene.reset()
    robot.update(sim.cfg.dt)
    
    # Phase 1: Move to grasp position
    print("\nPhase 1: Move to grasp position")
    target = robot.data.joint_pos.clone()
    target[0, :7] = torch.tensor(best_joints, device=sim.device)
    target[0, 7:9] = 0.04
    robot.set_joint_position_target(target)
    
    for step in range(100):
        robot.write_data_to_sim()
        sim.step()
        scene.update(sim.cfg.dt)
        robot.update(sim.cfg.dt)
        
        if step % 25 == 0:
            ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
            food_p = food.data.root_pos_w[0].cpu().numpy()
            print(f"  Step {step}: EE={ee_pos}, Food={food_p}")
    
    # Phase 2: Close gripper
    print("\nPhase 2: Close gripper")
    target = robot.data.joint_pos.clone()
    target[0, 7:9] = 0.0
    robot.set_joint_position_target(target)
    
    max_force = 0.0
    for step in range(80):
        robot.write_data_to_sim()
        sim.step()
        scene.update(sim.cfg.dt)
        robot.update(sim.cfg.dt)
        
        force_left = torch.norm(contact_left.data.net_forces_w_history[0, 0]).item()
        force_right = torch.norm(contact_right.data.net_forces_w_history[0, 0]).item()
        total_force = force_left + force_right
        max_force = max(max_force, total_force)
        
        if step % 20 == 0:
            grip = robot.data.joint_pos[0, 7:9].cpu().numpy()
            print(f"  Step {step}: grip={grip.sum():.4f}, force={total_force:.4f}")
    
    print(f"\n=== Results ===")
    print(f"Max contact force: {max_force:.4f} N")
    if max_force > 0.01:
        print("✅ Contact detected!")
    else:
        print("❌ No contact - need to adjust reach")
        
        # Try moving closer to food
        print("\n=== Adjusting: Move food to EE position ===")
        ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
        new_food_pos = torch.tensor([[ee_pos[0], ee_pos[1], ee_pos[2] - 0.05]], device=sim.device)
        new_food_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
        food.write_root_pose_to_sim(torch.cat([new_food_pos, new_food_rot], dim=1))
        
        # Open gripper
        target = robot.data.joint_pos.clone()
        target[0, 7:9] = 0.04
        robot.set_joint_position_target(target)
        
        for _ in range(30):
            robot.write_data_to_sim()
            sim.step()
            scene.update(sim.cfg.dt)
            robot.update(sim.cfg.dt)
        
        # Close gripper
        target[0, 7:9] = 0.0
        robot.set_joint_position_target(target)
        
        max_force = 0.0
        for step in range(80):
            robot.write_data_to_sim()
            sim.step()
            scene.update(sim.cfg.dt)
            robot.update(sim.cfg.dt)
            
            force_left = torch.norm(contact_left.data.net_forces_w_history[0, 0]).item()
            force_right = torch.norm(contact_right.data.net_forces_w_history[0, 0]).item()
            total_force = force_left + force_right
            max_force = max(max_force, total_force)
        
        print(f"Max contact force with adjusted food: {max_force:.4f} N")
        if max_force > 0.01:
            print("✅ Contact detected with adjusted position!")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
