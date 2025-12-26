"""Food configuration definitions.

Defines 10+ food types with realistic physical properties:
- Shape: sphere, cube, cylinder
- Size: radius/dimensions
- Mass: realistic weight
- Color: visual appearance
- Friction: surface properties
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

import isaaclab.sim as sim_utils


@dataclass
class FoodConfig:
    """Configuration for a food item."""
    name: str
    shape: Literal["sphere", "cube", "cylinder"]
    
    # Dimensions (meters)
    radius: float = 0.015  # For sphere/cylinder
    size: tuple[float, float, float] = (0.02, 0.02, 0.02)  # For cube (x, y, z)
    height: float = 0.02  # For cylinder
    
    # Physical properties
    mass: float = 0.02  # kg
    friction: float = 0.8
    
    # Visual
    color: tuple[float, float, float] = (0.8, 0.2, 0.2)  # RGB
    
    # Grasp properties
    grasp_width: float = 0.01  # Target gripper width when grasped


# 10 food types with realistic properties
FOOD_CONFIGS: dict[str, FoodConfig] = {
    # Fruits
    "apple": FoodConfig(
        name="apple",
        shape="sphere",
        radius=0.035,  # ~7cm diameter
        mass=0.18,
        friction=0.7,
        color=(0.9, 0.1, 0.1),  # Red
        grasp_width=0.02,
    ),
    "grape": FoodConfig(
        name="grape",
        shape="sphere",
        radius=0.012,  # ~2.4cm diameter
        mass=0.005,
        friction=0.6,
        color=(0.4, 0.1, 0.5),  # Purple
        grasp_width=0.005,
    ),
    "strawberry": FoodConfig(
        name="strawberry",
        shape="sphere",
        radius=0.015,  # ~3cm diameter
        mass=0.012,
        friction=0.65,
        color=(0.9, 0.2, 0.2),  # Red
        grasp_width=0.008,
    ),
    "orange_slice": FoodConfig(
        name="orange_slice",
        shape="cylinder",
        radius=0.025,
        height=0.01,
        mass=0.02,
        friction=0.7,
        color=(1.0, 0.6, 0.1),  # Orange
        grasp_width=0.005,
    ),
    "blueberry": FoodConfig(
        name="blueberry",
        shape="sphere",
        radius=0.007,
        mass=0.002,
        friction=0.5,
        color=(0.1, 0.1, 0.5),  # Blue
        grasp_width=0.002,
    ),
    
    # Vegetables
    "carrot_cube": FoodConfig(
        name="carrot_cube",
        shape="cube",
        size=(0.015, 0.015, 0.015),
        mass=0.008,
        friction=0.75,
        color=(1.0, 0.5, 0.1),  # Orange
        grasp_width=0.008,
    ),
    "broccoli": FoodConfig(
        name="broccoli",
        shape="sphere",
        radius=0.02,
        mass=0.015,
        friction=0.8,
        color=(0.2, 0.6, 0.2),  # Green
        grasp_width=0.012,
    ),
    
    # Proteins
    "meat_cube": FoodConfig(
        name="meat_cube",
        shape="cube",
        size=(0.02, 0.02, 0.015),
        mass=0.025,
        friction=0.85,
        color=(0.6, 0.3, 0.3),  # Brown-red
        grasp_width=0.01,
    ),
    "tofu": FoodConfig(
        name="tofu",
        shape="cube",
        size=(0.025, 0.025, 0.02),
        mass=0.02,
        friction=0.6,
        color=(0.95, 0.95, 0.85),  # White-cream
        grasp_width=0.012,
    ),
    
    # Snacks
    "cookie": FoodConfig(
        name="cookie",
        shape="cylinder",
        radius=0.025,
        height=0.008,
        mass=0.015,
        friction=0.7,
        color=(0.8, 0.6, 0.4),  # Tan
        grasp_width=0.003,
    ),
    "chocolate": FoodConfig(
        name="chocolate",
        shape="cube",
        size=(0.03, 0.015, 0.008),
        mass=0.01,
        friction=0.65,
        color=(0.3, 0.15, 0.1),  # Dark brown
        grasp_width=0.004,
    ),
    "dumpling": FoodConfig(
        name="dumpling",
        shape="sphere",
        radius=0.018,
        mass=0.025,
        friction=0.75,
        color=(0.95, 0.9, 0.8),  # Cream
        grasp_width=0.01,
    ),
}


def get_food_spawn_cfg(food_cfg: FoodConfig) -> sim_utils.SpawnerCfg:
    """Create Isaac Sim spawn configuration for a food item.
    
    Args:
        food_cfg: Food configuration
        
    Returns:
        SpawnerCfg for the food object
    """
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        max_depenetration_velocity=1.0,
        disable_gravity=False,
    )
    mass_props = sim_utils.MassPropertiesCfg(mass=food_cfg.mass)
    collision_props = sim_utils.CollisionPropertiesCfg()
    physics_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=food_cfg.friction,
        dynamic_friction=food_cfg.friction * 0.8,
        restitution=0.1,
    )
    visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=food_cfg.color)
    
    if food_cfg.shape == "sphere":
        return sim_utils.SphereCfg(
            radius=food_cfg.radius,
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
            physics_material=physics_material,
            visual_material=visual_material,
        )
    elif food_cfg.shape == "cube":
        return sim_utils.CuboidCfg(
            size=food_cfg.size,
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
            physics_material=physics_material,
            visual_material=visual_material,
        )
    elif food_cfg.shape == "cylinder":
        return sim_utils.CylinderCfg(
            radius=food_cfg.radius,
            height=food_cfg.height,
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
            physics_material=physics_material,
            visual_material=visual_material,
        )
    else:
        raise ValueError(f"Unknown shape: {food_cfg.shape}")


def get_all_food_names() -> list[str]:
    """Get list of all available food names."""
    return list(FOOD_CONFIGS.keys())
