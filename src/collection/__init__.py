"""Data collection module for Franka Panda feeding task.

This module provides:
- FoodConfig: Configuration for different food types
- FeedingPolicy: Complete feeding motion trajectory  
- collect_feeding_data: Main collection function

Usage:
    cd /home/fliex/apps/IsaacLab
    ./isaaclab.sh -p /home/fliex/Tactile_VLA_Feeding/src/collection/collect.py \
        --food-types apple grape strawberry \
        --episodes-per-food 10 \
        --output data/feeding_dataset.hdf5
"""

from .foods import FOOD_CONFIGS, FoodConfig, get_food_spawn_cfg
from .policy import FeedingPolicy
from .scene import FeedingSceneCfg

__all__ = [
    "FOOD_CONFIGS",
    "FoodConfig", 
    "get_food_spawn_cfg",
    "FeedingPolicy",
    "FeedingSceneCfg",
]
