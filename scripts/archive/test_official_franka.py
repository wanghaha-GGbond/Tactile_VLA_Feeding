#!/usr/bin/env python3
"""Test using official Isaac Lab Franka configuration with contact sensors enabled."""

import argparse
from dataclasses import MISSING

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
args = parser.parse_args()

# Import Isaac Lab first
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

# Use the official Franka configuration but enable contact sensors
FRANKA_PANDA_CONTACT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd",
        activate_contact_sensors=True,  # ENABLE contact sensors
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
            "panda_finger_joint.*": 0.04,  # Fully open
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
    """Scene configuration with Franka robot, object, and contact sensors."""
    
    num_envs: int = 1
    env_spacing: float = 2.5
    
    # Ground plane
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    
    # Robot - use prim_path without pattern since we have single env
    robot: ArticulationCfg = FRANKA_PANDA_CONTACT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    
    # Object to grasp - a small sphere placed between the fingers
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.15),  # In front of robot, at gripper height
        ),
    )
    
    # Contact sensors on the finger links
    contact_left: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        history_length=1,
        track_air_time=False,
    )
    
    contact_right: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        history_length=1,
        track_air_time=False,
    )


def main():
    """Test official Franka configuration with contact sensors."""
    
    # Create simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=1/60, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[1.5, 1.5, 1.0], target=[0.5, 0.0, 0.1])
    
    # Create scene
    scene_cfg = TestSceneCfg(num_envs=args.num_envs)
    scene = InteractiveScene(scene_cfg)
    
    # Reset and play
    sim.reset()
    
    # Get references
    robot = scene["robot"]
    obj = scene["object"]
    contact_left = scene["contact_left"]
    contact_right = scene["contact_right"]
    
    # Get joint indices
    joint_names = robot.joint_names
    print(f"\n=== Robot Joint Names ===")
    for i, name in enumerate(joint_names):
        print(f"  {i}: {name}")
    
    # Get finger joint indices
    finger_indices = []
    for i, name in enumerate(joint_names):
        if "finger" in name:
            finger_indices.append(i)
    print(f"\nFinger joint indices: {finger_indices}")
    
    # Check initial state
    print(f"\n=== Initial State ===")
    joint_pos = robot.data.joint_pos[0]
    for i, name in enumerate(joint_names):
        print(f"  {name}: {joint_pos[i]:.4f}")
    
    obj_pos = obj.data.root_pos_w[0]
    print(f"\nObject position: {obj_pos.cpu().numpy()}")
    
    # Phase 1: Move gripper to object position
    print(f"\n=== Phase 1: Move arm to object ===")
    
    # Target position - gripper above object, open
    target_pos = robot.data.joint_pos.clone()
    # Keep arm joints, but set fingers open
    for idx in finger_indices:
        target_pos[0, idx] = 0.04  # Open
    
    robot.set_joint_position_target(target_pos)
    
    for step in range(60):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    
    joint_pos = robot.data.joint_pos[0]
    print(f"Finger positions after opening: {[joint_pos[i].item() for i in finger_indices]}")
    
    # Phase 2: Move object between fingers
    print(f"\n=== Phase 2: Position object between fingers ===")
    
    # Get end effector position
    ee_link_idx = robot.find_bodies("panda_hand")[0][0]
    ee_pos = robot.data.body_pos_w[0, ee_link_idx]
    print(f"End effector position: {ee_pos.cpu().numpy()}")
    
    # Place object at end effector position + offset
    new_obj_pos = ee_pos.clone()
    new_obj_pos[2] -= 0.05  # Slightly below hand
    obj.write_root_pose_to_sim(torch.cat([new_obj_pos.unsqueeze(0), obj.data.root_quat_w], dim=1))
    print(f"New object position: {new_obj_pos.cpu().numpy()}")
    
    # Step simulation to update
    for step in range(10):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    
    # Phase 3: Close gripper
    print(f"\n=== Phase 3: Close gripper ===")
    
    target_pos = robot.data.joint_pos.clone()
    for idx in finger_indices:
        target_pos[0, idx] = 0.0  # Close
    
    robot.set_joint_position_target(target_pos)
    
    max_force_left = 0.0
    max_force_right = 0.0
    
    for step in range(120):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        
        # Read contact forces
        force_left = contact_left.data.net_forces_w_history[0, 0]
        force_right = contact_right.data.net_forces_w_history[0, 0]
        
        force_mag_left = torch.norm(force_left).item()
        force_mag_right = torch.norm(force_right).item()
        
        if force_mag_left > max_force_left:
            max_force_left = force_mag_left
        if force_mag_right > max_force_right:
            max_force_right = force_mag_right
        
        if step % 20 == 0:
            joint_pos = robot.data.joint_pos[0]
            finger_pos = [joint_pos[i].item() for i in finger_indices]
            obj_pos = obj.data.root_pos_w[0]
            print(f"  Step {step}: fingers={finger_pos}, force_L={force_mag_left:.4f}, force_R={force_mag_right:.4f}")
    
    print(f"\n=== Results ===")
    print(f"Max contact force (left):  {max_force_left:.4f} N")
    print(f"Max contact force (right): {max_force_right:.4f} N")
    
    if max_force_left > 0.01 or max_force_right > 0.01:
        print("✅ Contact forces detected!")
    else:
        print("❌ No contact forces detected")
        
        # Debug: check object position relative to fingers
        print("\n=== Debug Info ===")
        obj_pos = obj.data.root_pos_w[0]
        print(f"Final object position: {obj_pos.cpu().numpy()}")
        
        # Check if fingers actually closed
        joint_pos = robot.data.joint_pos[0]
        print(f"Final finger positions: {[joint_pos[i].item() for i in finger_indices]}")
        
        # Check actuator info
        print(f"Joint velocities: {robot.data.joint_vel[0, finger_indices].cpu().numpy()}")
    
    # Cleanup
    simulation_app.close()


if __name__ == "__main__":
    main()
