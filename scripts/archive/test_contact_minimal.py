#!/usr/bin/env python
"""Minimal contact sensor test."""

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

print("[DEBUG] Launching Isaac Sim...", flush=True)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationContext, SimulationCfg
from isaaclab.utils import configclass

print("[DEBUG] Imports done", flush=True)

@configclass
class MinimalSceneCfg(InteractiveSceneCfg):
    """Minimal scene: two cubes that will collide."""
    
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    
    # Static cube (like a table)
    cube_static = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeStatic",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05)),
    )
    
    # Dynamic cube that will fall
    cube_dynamic = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CubeDynamic",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),  # Above static cube
    )
    
    # Contact sensor on static cube
    contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/CubeStatic",
        update_period=0.0,
        history_length=1,
    )


def main():
    print("\n" + "=" * 60, flush=True)
    print("MINIMAL CONTACT TEST", flush=True)
    print("=" * 60, flush=True)
    
    sim = SimulationContext(SimulationCfg(dt=1/60))
    scene = InteractiveScene(MinimalSceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    scene.reset()
    
    cube_static: RigidObject = scene["cube_static"]
    cube_dynamic: RigidObject = scene["cube_dynamic"]
    contact: ContactSensor = scene["contact"]
    
    print(f"Contact sensor bodies: {contact.body_names}", flush=True)
    print(f"Contact data shape: {contact.data.net_forces_w.shape}", flush=True)
    
    print("\nDropping dynamic cube onto static cube...", flush=True)
    
    max_force = 0.0
    for i in range(120):  # 2 seconds
        sim.step()
        scene.update(sim.cfg.dt)
        
        forces = contact.data.net_forces_w[0]
        force_mag = torch.norm(forces).item()
        max_force = max(max_force, force_mag)
        
        dyn_pos = cube_dynamic.data.root_pos_w[0]
        
        if i % 20 == 0 or force_mag > 0.1:
            print(f"  Step {i:3d}: dyn_z={dyn_pos[2]:.4f} |F|={force_mag:.4f}", flush=True)
    
    print(f"\nMax force observed: {max_force:.4f}", flush=True)
    
    if max_force > 0.1:
        print("✅ Contact sensor is WORKING!", flush=True)
    else:
        print("❌ Contact sensor NOT working - no force detected", flush=True)
    
    print("=" * 60, flush=True)
    
    simulation_app.close()


if __name__ == "__main__":
    main()
