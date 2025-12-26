#!/usr/bin/env python
"""Test contact sensor with proper ball grasping."""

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
                "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04,  # Fully open
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-7]"], stiffness=80.0, damping=4.0),
            "hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], stiffness=2000.0, damping=100.0),
        },
    )
    
    # Ball that fits between fingers (diameter < gripper opening)
    # Gripper opens to 0.04 + 0.04 = 0.08m = 80mm between finger joints
    # But actual opening is less due to finger geometry. Use 25mm diameter ball
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.0125,  # 12.5mm radius = 25mm diameter
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5)),
    )
    
    # Contact sensors on fingers
    contact_left = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
        update_period=0.0, history_length=1,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball"],  # Only detect ball contact
    )
    contact_right = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
        update_period=0.0, history_length=1,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball"],
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("GRASP CONTACT TEST", flush=True)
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
    
    print(f"Finger body indices: left={left_idx}, right={right_idx}", flush=True)
    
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
    print(f"  Gap (y-axis): {abs(left_pos[1] - right_pos[1]).item():.4f}m", flush=True)
    
    # Place ball exactly between fingers
    print("\nPlacing ball between fingers...", flush=True)
    ball_pos = finger_mid.clone()
    # The fingers are offset in Y, so place ball at midpoint
    print(f"  Target: [{ball_pos[0]:.4f}, {ball_pos[1]:.4f}, {ball_pos[2]:.4f}]", flush=True)
    
    ball_pose = torch.cat([
        ball_pos.unsqueeze(0),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=sim.device)
    ], dim=-1)
    ball.write_root_pose_to_sim(ball_pose)
    ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=sim.device))
    
    # Step to apply
    for _ in range(5):
        sim.step()
        scene.update(sim.cfg.dt)
    
    ball_actual = ball.data.root_pos_w[0]
    print(f"  Actual: [{ball_actual[0]:.4f}, {ball_actual[1]:.4f}, {ball_actual[2]:.4f}]", flush=True)
    
    # Check distance to fingers
    dist_left = torch.norm(ball_actual - left_pos).item()
    dist_right = torch.norm(ball_actual - right_pos).item()
    print(f"  Distance to left: {dist_left:.4f}m, right: {dist_right:.4f}m", flush=True)
    
    # Close gripper slowly
    print("\nClosing gripper...", flush=True)
    max_force_left = 0.0
    max_force_right = 0.0
    contact_detected = False
    
    for i in range(120):
        # Close gripper gradually
        t = min(1.0, i / 60.0)
        target_grip = 0.04 * (1 - t)  # From 0.04 to 0
        
        targets = robot.data.joint_pos[0].clone()
        targets[7] = target_grip
        targets[8] = target_grip
        robot.set_joint_position_target(targets.unsqueeze(0))
        
        sim.step()
        scene.update(sim.cfg.dt)
        
        f_left = contact_left.data.net_forces_w[0]
        f_right = contact_right.data.net_forces_w[0]
        mag_left = torch.norm(f_left).item()
        mag_right = torch.norm(f_right).item()
        max_force_left = max(max_force_left, mag_left)
        max_force_right = max(max_force_right, mag_right)
        
        if (mag_left > 0.1 or mag_right > 0.1) and not contact_detected:
            contact_detected = True
            print(f"  ✓ Contact detected at step {i}!", flush=True)
        
        if i % 30 == 0:
            grip = robot.data.joint_pos[0, 7:9]
            ball_z = ball.data.root_pos_w[0, 2].item()
            print(f"  Step {i:3d}: grip=[{grip[0]:.4f},{grip[1]:.4f}] target={target_grip:.4f} ball_z={ball_z:.4f} |F_L|={mag_left:.2f} |F_R|={mag_right:.2f}", flush=True)
    
    print(f"\nMax forces: left={max_force_left:.4f}, right={max_force_right:.4f}", flush=True)
    
    # Final check
    ball_final = ball.data.root_pos_w[0]
    grip_final = robot.data.joint_pos[0, 7:9]
    print(f"Final grip: [{grip_final[0]:.4f}, {grip_final[1]:.4f}]", flush=True)
    print(f"Final ball: [{ball_final[0]:.4f}, {ball_final[1]:.4f}, {ball_final[2]:.4f}]", flush=True)
    
    if max_force_left > 0.1 or max_force_right > 0.1:
        print("\n✅ Contact sensor working! Forces detected during grasp.", flush=True)
    else:
        print("\n❌ No contact forces detected.", flush=True)
        # Additional debug
        print("\nDebug info:", flush=True)
        print(f"  Ball fell to ground? ball_z={ball_final[2]:.4f} (ground=0)", flush=True)
        print(f"  Gripper closed fully? grip={grip_final[0]:.4f} (min=0.02 when closed)", flush=True)
    
    print("=" * 60, flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
