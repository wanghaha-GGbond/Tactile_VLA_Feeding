#!/usr/bin/env python3
"""Test IK controller to reach a target position."""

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
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.math import subtract_frame_transforms, matrix_from_quat, quat_inv


# High PD Franka for IK
FRANKA_HIGH_PD_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,  # Disable gravity for IK testing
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
    
    robot: ArticulationCfg = FRANKA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def main():
    """Test IK controller."""
    
    sim_cfg = sim_utils.SimulationCfg(dt=1/60, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)
    
    scene_cfg = TestSceneCfg(num_envs=1)
    scene = InteractiveScene(scene_cfg)
    
    sim.reset()
    
    robot = scene["robot"]
    
    # Find indices
    ee_frame_idx = robot.find_bodies("panda_hand")[0][0]
    ee_jacobi_idx = ee_frame_idx - 1
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    
    print(f"\n=== IK Test Setup ===")
    print(f"EE frame index: {ee_frame_idx}")
    print(f"EE jacobi index: {ee_jacobi_idx}")
    print(f"Arm joint IDs: {arm_joint_ids}")
    
    # Create IK controller
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)
    
    # Update robot buffers
    robot.update(sim.cfg.dt)
    
    # Get initial EE pose
    ee_pose_w = robot.data.body_pose_w[:, ee_frame_idx]
    root_pose_w = robot.data.root_pose_w
    ee_pos_b, ee_quat_b = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7],
        ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
    )
    print(f"\nInitial EE pos (base frame): {ee_pos_b[0].cpu().numpy()}")
    print(f"Initial EE quat (base frame): {ee_quat_b[0].cpu().numpy()}")
    
    # Define target poses to test
    # Target: reach forward to (0.5, 0, 0.5), pointing down
    targets = [
        torch.tensor([[0.5, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0]], device=sim.device),  # Forward, pointing down
        torch.tensor([[0.4, 0.1, 0.4, 0.0, 1.0, 0.0, 0.0]], device=sim.device),  # Slightly left
        torch.tensor([[0.3, 0.0, 0.6, 0.707, 0.0, 0.707, 0.0]], device=sim.device),  # Higher, tilted
    ]
    
    for target_idx, ee_pose_des in enumerate(targets):
        print(f"\n=== Target {target_idx + 1}: pos={ee_pose_des[0, :3].cpu().numpy()} ===")
        
        # Reset robot to default
        scene.reset()
        robot.update(sim.cfg.dt)
        
        # Set IK target
        ik_controller.reset()
        ik_controller.set_command(ee_pose_des)
        
        # Run IK for some steps
        for step in range(200):
            # Get jacobian
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
            
            # Get current EE pose in base frame
            ee_pose_w = robot.data.body_pose_w[:, ee_frame_idx]
            root_pose_w = robot.data.root_pose_w
            
            # Transform jacobian to base frame
            base_rot = root_pose_w[:, 3:7]
            base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
            jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
            jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
            
            # Get EE pose in base frame
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            
            # Compute IK
            joint_pos = robot.data.joint_pos[:, arm_joint_ids]
            joint_pos_des = ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
            
            # Apply joint targets
            robot.set_joint_position_target(joint_pos_des, arm_joint_ids)
            robot.write_data_to_sim()
            
            # Step simulation
            sim.step()
            robot.update(sim.cfg.dt)
            
            # Print progress
            if step % 50 == 0:
                pos_error = torch.norm(ee_pos_b - ee_pose_des[:, :3]).item()
                print(f"  Step {step}: EE pos={ee_pos_b[0].cpu().numpy()}, error={pos_error:.4f}")
        
        # Final position
        ee_pose_w = robot.data.body_pose_w[:, ee_frame_idx]
        root_pose_w = robot.data.root_pose_w
        ee_pos_b, _ = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        final_error = torch.norm(ee_pos_b - ee_pose_des[:, :3]).item()
        
        print(f"\n  Final EE pos: {ee_pos_b[0].cpu().numpy()}")
        print(f"  Target pos:   {ee_pose_des[0, :3].cpu().numpy()}")
        print(f"  Final error:  {final_error:.4f}")
        
        if final_error < 0.05:
            print("  ✅ IK converged!")
        else:
            print("  ❌ IK did NOT converge")
    
    simulation_app.close()


if __name__ == "__main__":
    main()
