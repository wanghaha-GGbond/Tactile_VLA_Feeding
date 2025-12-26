#!/usr/bin/env python3
"""Find joint positions that reach the food on the table."""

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

# Franka config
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
            stiffness=80.0,
            damping=4.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit_sim=12.0,
            stiffness=80.0,
            damping=4.0,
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
    
    # Table
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 1.2, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.4)),
    )
    
    robot: ArticulationCfg = FRANKA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    
    # Food on table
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
    
    # Contact sensors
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
    """Test different joint configurations to find ones that reach the food."""
    
    sim_cfg = sim_utils.SimulationCfg(dt=1/60, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)
    
    scene_cfg = TestSceneCfg(num_envs=1)
    scene = InteractiveScene(scene_cfg)
    
    sim.reset()
    
    robot = scene["robot"]
    food = scene["food"]
    contact_left = scene["contact_left"]
    contact_right = scene["contact_right"]
    
    # Find palm body index
    palm_idx = robot.find_bodies("panda_hand")[0][0]
    
    # Try various joint configurations to find ones that reach the table
    # Food is at (0.5, 0.0, 0.46) - table top is at z=0.425 (0.4 + 0.05/2)
    
    # These joint positions are designed to reach forward and down
    test_configs = {
        "home": np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741]),
        "reach_forward": np.array([0.0, 0.5, 0.0, -1.5, 0.0, 2.0, 0.785]),
        "reach_down": np.array([0.0, 0.8, 0.0, -1.2, 0.0, 2.0, 0.785]),
        "above_table": np.array([0.0, 0.2, 0.0, -2.0, 0.0, 2.5, 0.785]),
        "grasp_table": np.array([0.0, 0.6, 0.0, -1.6, 0.0, 2.2, 0.785]),
        "deep_reach": np.array([0.0, 0.9, 0.0, -1.0, 0.0, 1.9, 0.785]),
        "extended": np.array([0.0, 0.4, 0.0, -1.8, 0.0, 2.4, 0.785]),
    }
    
    print("\n=== Testing Joint Configurations ===")
    print(f"Target: Food at (0.5, 0.0, 0.46)")
    print(f"Table surface at z=0.425")
    print()
    
    for name, joints in test_configs.items():
        # Reset and set target
        scene.reset()
        
        target = robot.data.joint_pos.clone()
        target[0, :7] = torch.tensor(joints, device=sim.device)
        target[0, 7:9] = 0.04  # Open gripper
        
        robot.set_joint_position_target(target)
        
        # Step simulation to reach target
        for _ in range(100):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
        
        # Get end effector position
        ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
        food_pos = food.data.root_pos_w[0].cpu().numpy()
        
        dist = np.linalg.norm(ee_pos - food_pos)
        
        print(f"{name:15s}: EE=[{ee_pos[0]:+.3f}, {ee_pos[1]:+.3f}, {ee_pos[2]:+.3f}] "
              f"Food=[{food_pos[0]:+.3f}, {food_pos[1]:+.3f}, {food_pos[2]:+.3f}] "
              f"Dist={dist:.3f}")
    
    # Now try to actually grasp
    print("\n=== Attempting Grasp Sequence ===")
    
    # Reset
    scene.reset()
    
    # Configuration for reaching the food
    # Target: reach position ~(0.5, 0, 0.5) then lower to 0.46
    
    # Phase 1: Move to above food
    print("\nPhase 1: Move above food")
    above_food_joints = np.array([0.0, 0.55, 0.0, -1.7, 0.0, 2.25, 0.785])
    target = robot.data.joint_pos.clone()
    target[0, :7] = torch.tensor(above_food_joints, device=sim.device)
    target[0, 7:9] = 0.04
    robot.set_joint_position_target(target)
    
    for step in range(80):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        if step % 20 == 0:
            ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
            print(f"  Step {step}: EE=[{ee_pos[0]:+.3f}, {ee_pos[1]:+.3f}, {ee_pos[2]:+.3f}]")
    
    # Phase 2: Lower to food level
    print("\nPhase 2: Lower to food")
    grasp_joints = np.array([0.0, 0.72, 0.0, -1.4, 0.0, 2.1, 0.785])
    target = robot.data.joint_pos.clone()
    target[0, :7] = torch.tensor(grasp_joints, device=sim.device)
    target[0, 7:9] = 0.04
    robot.set_joint_position_target(target)
    
    for step in range(80):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        if step % 20 == 0:
            ee_pos = robot.data.body_pos_w[0, palm_idx].cpu().numpy()
            food_pos = food.data.root_pos_w[0].cpu().numpy()
            print(f"  Step {step}: EE=[{ee_pos[0]:+.3f}, {ee_pos[1]:+.3f}, {ee_pos[2]:+.3f}] "
                  f"Food=[{food_pos[0]:+.3f}, {food_pos[1]:+.3f}, {food_pos[2]:+.3f}]")
    
    # Phase 3: Close gripper
    print("\nPhase 3: Close gripper")
    target = robot.data.joint_pos.clone()
    target[0, 7:9] = 0.0
    robot.set_joint_position_target(target)
    
    max_force = 0.0
    for step in range(80):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        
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
        print("❌ No contact")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
