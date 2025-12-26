"""Feeding motion policy.

Implements a complete feeding trajectory with 6 phases:
1. approach  - Move arm to approach food
2. grasp     - Close gripper on food  
3. lift      - Lift food up
4. transport - Move to mouth position
5. feed      - Hold at mouth, open gripper
6. retract   - Return to home position
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import torch


class FeedingPhase(Enum):
    """Phases of the feeding motion."""
    APPROACH = "approach"
    GRASP = "grasp"
    LIFT = "lift"
    TRANSPORT = "transport"
    FEED = "feed"
    RETRACT = "retract"
    DONE = "done"


@dataclass
class FeedingPolicyConfig:
    """Configuration for feeding policy."""
    # Phase durations (simulation steps at 60Hz)
    approach_steps: int = 30
    grasp_steps: int = 60
    lift_steps: int = 40
    transport_steps: int = 60
    feed_steps: int = 40
    retract_steps: int = 40
    
    # Gripper settings
    gripper_open: float = 0.04  # meters
    gripper_closed: float = 0.0  # meters
    
    # Positions (relative to robot base)
    food_spawn_pos: tuple[float, float, float] = (0.5, 0.0, 0.1)  # On table
    lift_height: float = 0.3  # How high to lift
    mouth_pos: tuple[float, float, float] = (0.4, 0.3, 0.5)  # Person's mouth position
    
    # Motion smoothness
    interpolation_steps: int = 20


class FeedingPolicy:
    """Policy that executes complete feeding trajectory.
    
    The policy controls:
    - 7 arm joint positions
    - 2 finger joint positions (gripper)
    
    Motion is achieved by teleporting the food object to the gripper
    in the current approach (simplified IK-free method).
    """
    
    PHASE_ORDER = [
        FeedingPhase.APPROACH,
        FeedingPhase.GRASP,
        FeedingPhase.LIFT,
        FeedingPhase.TRANSPORT,
        FeedingPhase.FEED,
        FeedingPhase.RETRACT,
        FeedingPhase.DONE,
    ]
    
    def __init__(self, config: Optional[FeedingPolicyConfig] = None):
        self.cfg = config or FeedingPolicyConfig()
        self.reset()
        
    def reset(self):
        """Reset policy to initial state."""
        self.phase_idx = 0
        self.phase = self.PHASE_ORDER[0]
        self.step_in_phase = 0
        self.total_steps = 0
        self.gripper_target = self.cfg.gripper_open
        
    @property
    def current_phase(self) -> FeedingPhase:
        return self.phase
    
    @property
    def is_done(self) -> bool:
        return self.phase == FeedingPhase.DONE
    
    def get_phase_duration(self, phase: FeedingPhase) -> int:
        """Get duration of a phase in steps."""
        durations = {
            FeedingPhase.APPROACH: self.cfg.approach_steps,
            FeedingPhase.GRASP: self.cfg.grasp_steps,
            FeedingPhase.LIFT: self.cfg.lift_steps,
            FeedingPhase.TRANSPORT: self.cfg.transport_steps,
            FeedingPhase.FEED: self.cfg.feed_steps,
            FeedingPhase.RETRACT: self.cfg.retract_steps,
            FeedingPhase.DONE: 0,
        }
        return durations.get(phase, 30)
    
    def step(self) -> tuple[float, bool]:
        """Advance policy by one timestep.
        
        Returns:
            gripper_target: Target gripper width in meters
            done: Whether episode is complete
        """
        if self.is_done:
            return self.cfg.gripper_open, True
        
        self.step_in_phase += 1
        self.total_steps += 1
        
        # Check phase transition
        phase_duration = self.get_phase_duration(self.phase)
        if self.step_in_phase >= phase_duration:
            self.phase_idx += 1
            self.step_in_phase = 0
            if self.phase_idx < len(self.PHASE_ORDER):
                self.phase = self.PHASE_ORDER[self.phase_idx]
            else:
                self.phase = FeedingPhase.DONE
        
        # Set gripper based on phase
        if self.phase in [FeedingPhase.GRASP, FeedingPhase.LIFT, FeedingPhase.TRANSPORT]:
            self.gripper_target = self.cfg.gripper_closed
        else:
            self.gripper_target = self.cfg.gripper_open
            
        return self.gripper_target, self.is_done
    
    def get_target_ee_offset(self) -> np.ndarray:
        """Get target end-effector offset from home position.
        
        Returns:
            3D offset vector [x, y, z] in meters
        """
        phase_progress = self.step_in_phase / max(1, self.get_phase_duration(self.phase))
        
        if self.phase == FeedingPhase.APPROACH:
            # Move down towards food (interpolated)
            return np.array([0.0, 0.0, -0.1 * phase_progress])
            
        elif self.phase == FeedingPhase.GRASP:
            # Stay at food position
            return np.array([0.0, 0.0, -0.1])
            
        elif self.phase == FeedingPhase.LIFT:
            # Lift up (interpolated)
            lift_offset = self.cfg.lift_height * phase_progress
            return np.array([0.0, 0.0, -0.1 + lift_offset])
            
        elif self.phase == FeedingPhase.TRANSPORT:
            # Move towards mouth (interpolated)
            mouth_rel = np.array(self.cfg.mouth_pos) - np.array([0.5, 0.0, 0.5])
            return np.array([0.0, 0.0, self.cfg.lift_height - 0.1]) + mouth_rel * phase_progress
            
        elif self.phase == FeedingPhase.FEED:
            # Hold at mouth
            mouth_rel = np.array(self.cfg.mouth_pos) - np.array([0.5, 0.0, 0.5])
            return np.array([0.0, 0.0, self.cfg.lift_height - 0.1]) + mouth_rel
            
        elif self.phase == FeedingPhase.RETRACT:
            # Return to home (interpolated)
            mouth_rel = np.array(self.cfg.mouth_pos) - np.array([0.5, 0.0, 0.5])
            full_offset = np.array([0.0, 0.0, self.cfg.lift_height - 0.1]) + mouth_rel
            return full_offset * (1 - phase_progress)
            
        return np.zeros(3)
    
    def should_teleport_food(self) -> bool:
        """Check if food should be teleported to gripper (for simplified grasping)."""
        return self.phase == FeedingPhase.APPROACH and self.step_in_phase == 0
    
    def get_slip_label_hint(self) -> int:
        """Get hint for slip labeling based on phase.
        
        Returns:
            0: stable grasp expected
            1: slip possible (lifting/moving)
        """
        if self.phase in [FeedingPhase.LIFT, FeedingPhase.TRANSPORT]:
            return 1  # Higher slip risk during motion
        return 0


def create_feeding_policy(
    grasp_duration: int = 60,
    lift_height: float = 0.3,
    mouth_position: tuple[float, float, float] = (0.4, 0.3, 0.5),
) -> FeedingPolicy:
    """Factory function to create a feeding policy with custom settings.
    
    Args:
        grasp_duration: How long to grasp (steps)
        lift_height: How high to lift (meters)  
        mouth_position: Target mouth position (x, y, z)
        
    Returns:
        Configured FeedingPolicy
    """
    cfg = FeedingPolicyConfig(
        grasp_steps=grasp_duration,
        lift_height=lift_height,
        mouth_pos=mouth_position,
    )
    return FeedingPolicy(cfg)
