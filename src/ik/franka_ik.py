"""Franka Panda 7-DOF IK Solver using Numerical Optimization.

Based on the MrBravo IK implementation style with Lie algebra residuals
and geometric Jacobian computation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import least_squares
import transforms3d.euler
import transforms3d.quaternions as tq


class FrankaPandaIK:
    """7-DoF Franka Panda IK solver with URDF-aligned kinematic chain."""
    
    # Euler convention: fixed z-y-x order (yaw, pitch, roll)
    AXES_EULER = "rzyx"
    
    # Franka Panda DH-like kinematic chain
    # Reference: https://frankaemika.github.io/docs/control_parameters.html
    # Each tuple: (translation from prev frame, fixed rotation, rotation axis)
    # Link lengths from official Franka documentation
    _KINEMATIC_CHAIN = (
        # Base to joint 1
        ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), "panda_joint1"),
        # Joint 1 to joint 2
        ((0.0, 0.0, 0.0), (0.0, 0.0, -np.pi/2), (0.0, 0.0, 1.0), "panda_joint2"),
        # Joint 2 to joint 3
        ((0.0, -0.316, 0.0), (0.0, 0.0, np.pi/2), (0.0, 0.0, 1.0), "panda_joint3"),
        # Joint 3 to joint 4
        ((0.0825, 0.0, 0.0), (0.0, 0.0, np.pi/2), (0.0, 0.0, 1.0), "panda_joint4"),
        # Joint 4 to joint 5
        ((-0.0825, 0.384, 0.0), (0.0, 0.0, -np.pi/2), (0.0, 0.0, 1.0), "panda_joint5"),
        # Joint 5 to joint 6
        ((0.0, 0.0, 0.0), (0.0, 0.0, np.pi/2), (0.0, 0.0, 1.0), "panda_joint6"),
        # Joint 6 to joint 7
        ((0.088, 0.0, 0.0), (0.0, 0.0, np.pi/2), (0.0, 0.0, 1.0), "panda_joint7"),
        # Joint 7 to flange
        ((0.0, 0.0, 0.107), (0.0, 0.0, 0.0), None, "panda_flange"),
    )
    
    # End-effector offset from flange (panda_hand)
    _HAND_OFFSET = np.array([0.0, 0.0, 0.1034])
    
    # Joint limits in radians (from Franka documentation)
    JOINT_LIMITS_RAD = np.array([
        [-2.8973, 2.8973],   # joint 1
        [-1.7628, 1.7628],   # joint 2
        [-2.8973, 2.8973],   # joint 3
        [-3.0718, -0.0698],  # joint 4
        [-2.8973, 2.8973],   # joint 5
        [-0.0175, 3.7525],   # joint 6
        [-2.8973, 2.8973],   # joint 7
    ])
    
    def __init__(self):
        self.num_joints = 7
        # Precompute base transforms
        self._base_tfs = [self._compose_transform(trans, rpy) 
                          for (trans, rpy, axis, _) in self._KINEMATIC_CHAIN]
    
    def forward_kinematics(self, joints: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute forward kinematics.
        
        Args:
            joints: 7-element array of joint angles in radians
            
        Returns:
            pos: (3,) end-effector position
            rot: (3,3) end-effector rotation matrix
        """
        joints = np.asarray(joints, dtype=float)
        if joints.shape[0] != 7:
            raise ValueError("Expected 7 joint angles")
        
        current = np.eye(4)
        joint_idx = 0
        
        for k, ((trans, rpy, axis, name), base_tf) in enumerate(
            zip(self._KINEMATIC_CHAIN, self._base_tfs)
        ):
            # Apply base transform (translation + fixed rotation)
            current = current @ base_tf
            
            # Apply joint rotation if this is an active joint
            if axis is not None and joint_idx < 7:
                angle = joints[joint_idx]
                T_rot = self._axis_rotation(axis, angle)
                current = current @ T_rot
                joint_idx += 1
        
        # Apply hand offset
        pos = current[:3, 3] + current[:3, :3] @ self._HAND_OFFSET
        rot = current[:3, :3]
        
        return pos, rot
    
    def inverse_kinematics(
        self,
        target_pos: np.ndarray,
        target_quat: Optional[np.ndarray] = None,
        target_rpy: Optional[np.ndarray] = None,
        initial_guess: Optional[np.ndarray] = None,
        orientation_weight: float = 1.0,
    ) -> Optional[np.ndarray]:
        """Solve IK using numerical optimization.
        
        Args:
            target_pos: (3,) target position [x, y, z]
            target_quat: (4,) target quaternion [w, x, y, z] (optional)
            target_rpy: (3,) target rotation [yaw, pitch, roll] in radians (optional)
            initial_guess: (7,) initial joint angles (optional)
            orientation_weight: Weight for orientation error (default: 1.0)
            
        Returns:
            (7,) joint angles in radians, or None if IK fails
        """
        target_pos = np.asarray(target_pos, dtype=float)
        
        # Build target rotation matrix
        R_target = None
        if target_quat is not None:
            R_target = transforms3d.quaternions.quat2mat(target_quat)
        elif target_rpy is not None:
            R_target = transforms3d.euler.euler2mat(
                target_rpy[0], target_rpy[1], target_rpy[2], 
                axes=self.AXES_EULER
            )
        
        has_orientation = R_target is not None
        
        # Multiple initial guesses
        if initial_guess is not None:
            seeds = [initial_guess]
        else:
            seeds = [
                np.zeros(7),
                np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]),  # Home-like
                np.array([0.0, 0.5, 0.0, -1.5, 0.0, 2.0, 0.785]),  # Reaching forward
                np.array([0.5, 0.0, 0.0, -2.0, 0.0, 2.5, 0.0]),
                np.array([-0.5, 0.2, 0.5, -2.5, 0.3, 2.2, 0.4]),
            ]
        
        limits = self.JOINT_LIMITS_RAD
        
        def residual(joints: np.ndarray) -> np.ndarray:
            """Compute residual for optimization."""
            p_end, R_end = self.forward_kinematics(joints)
            
            pos_err = p_end - target_pos
            
            if has_orientation:
                R_err = R_target @ R_end.T
                ori_err = self._so3_log(R_err) * orientation_weight
                return np.concatenate([pos_err, ori_err])
            else:
                return pos_err
        
        best_x = None
        best_cost = float('inf')
        
        for seed in seeds:
            seed = np.clip(seed, limits[:, 0], limits[:, 1])
            
            try:
                result = least_squares(
                    residual,
                    seed,
                    bounds=(limits[:, 0], limits[:, 1]),
                    xtol=1e-8,
                    ftol=1e-8,
                    gtol=1e-8,
                    max_nfev=500,
                    method='trf',
                )
                
                if result.success:
                    cost = np.linalg.norm(result.fun[:3])  # Position error
                    if cost < best_cost:
                        best_cost = cost
                        best_x = result.x
                    
                    # Accept if position error is small enough
                    if cost < 0.01:
                        return result.x
                        
            except Exception:
                continue
        
        # Return best solution even if not perfect
        if best_x is not None and best_cost < 0.05:
            return best_x
        
        return None
    
    def _fk_and_jacobian(self, joints: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute FK and geometric Jacobian.
        
        Returns:
            p_end: (3,) end-effector position
            R_end: (3,3) end-effector rotation
            J_pos: (3,7) position Jacobian
            J_omega: (3,7) orientation Jacobian
        """
        joints = np.asarray(joints, dtype=float)
        
        current = np.eye(4)
        joint_idx = 0
        
        # Storage for Jacobian computation
        omega_cols = []
        p_cols = []
        
        for k, ((trans, rpy, axis, name), base_tf) in enumerate(
            zip(self._KINEMATIC_CHAIN, self._base_tfs)
        ):
            current = current @ base_tf
            
            if axis is not None and joint_idx < 7:
                # Store joint axis in world frame
                axis_local = np.asarray(axis, dtype=float)
                axis_world = current[:3, :3] @ axis_local
                omega_cols.append(axis_world)
                
                # Store joint origin
                p_cols.append(current[:3, 3].copy())
                
                # Apply joint rotation
                angle = joints[joint_idx]
                T_rot = self._axis_rotation(axis, angle)
                current = current @ T_rot
                joint_idx += 1
        
        # End-effector position and rotation
        p_end = current[:3, 3] + current[:3, :3] @ self._HAND_OFFSET
        R_end = current[:3, :3]
        
        # Build Jacobians
        J_omega = np.zeros((3, 7))
        J_pos = np.zeros((3, 7))
        
        for j in range(7):
            w = omega_cols[j]
            pj = p_cols[j]
            J_omega[:, j] = w
            J_pos[:, j] = np.cross(w, p_end - pj)
        
        return p_end, R_end, J_pos, J_omega
    
    @staticmethod
    def _compose_transform(translation, rpy):
        """Create 4x4 homogeneous transform from translation and RPY."""
        T = np.eye(4)
        T[:3, 3] = translation
        R = transforms3d.euler.euler2mat(rpy[0], rpy[1], rpy[2], axes=FrankaPandaIK.AXES_EULER)
        T[:3, :3] = R
        return T
    
    @staticmethod
    def _axis_rotation(axis, angle):
        """Create 4x4 rotation matrix around axis using Rodrigues' formula."""
        ax = np.asarray(axis, dtype=float)
        ax = ax / np.linalg.norm(ax)
        
        x, y, z = ax
        c = np.cos(angle)
        s = np.sin(angle)
        c_comp = 1.0 - c
        
        rot = np.array([
            [x*x*c_comp + c, x*y*c_comp - z*s, x*z*c_comp + y*s],
            [y*x*c_comp + z*s, y*y*c_comp + c, y*z*c_comp - x*s],
            [z*x*c_comp - y*s, z*y*c_comp + x*s, z*z*c_comp + c],
        ])
        
        T = np.eye(4)
        T[:3, :3] = rot
        return T
    
    @staticmethod
    def _so3_log(R: np.ndarray) -> np.ndarray:
        """Matrix logarithm for SO(3) → so(3) (axis-angle vector)."""
        tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        angle = np.arccos(tr)
        
        if np.isclose(angle, 0.0):
            return np.zeros(3)
        
        if np.isclose(angle, np.pi):
            rx = np.sqrt(max(0.0, (R[0, 0] + 1) / 2.0))
            ry = np.sqrt(max(0.0, (R[1, 1] + 1) / 2.0))
            rz = np.sqrt(max(0.0, (R[2, 2] + 1) / 2.0))
            axis = np.array([rx, ry, rz])
            axis[0] = np.copysign(axis[0], R[2, 1] - R[1, 2])
            axis[1] = np.copysign(axis[1], R[0, 2] - R[2, 0])
            axis[2] = np.copysign(axis[2], R[1, 0] - R[0, 1])
            if np.isclose(np.linalg.norm(axis), 0.0):
                return np.zeros(3)
            axis = axis / np.linalg.norm(axis)
            return axis * angle
        
        skew = (R - R.T) / 2.0
        axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) / np.sin(angle)
        return axis * angle


# Quick test
if __name__ == "__main__":
    ik = FrankaPandaIK()
    
    # Test FK with home position
    home = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741])
    pos, rot = ik.forward_kinematics(home)
    print(f"Home position FK:")
    print(f"  Position: {pos}")
    print(f"  Rotation diagonal: {np.diag(rot)}")
    
    # Test IK to reach a target
    target_pos = np.array([0.5, 0.0, 0.5])
    target_rpy = np.array([0.0, np.pi, 0.0])  # Pointing down
    
    joints = ik.inverse_kinematics(target_pos, target_rpy=target_rpy)
    
    if joints is not None:
        print(f"\nIK solution found:")
        print(f"  Joints (rad): {joints}")
        print(f"  Joints (deg): {np.rad2deg(joints)}")
        
        # Verify with FK
        pos_check, rot_check = ik.forward_kinematics(joints)
        print(f"\nFK verification:")
        print(f"  Target pos: {target_pos}")
        print(f"  Actual pos: {pos_check}")
        print(f"  Error: {np.linalg.norm(pos_check - target_pos):.6f}")
    else:
        print("\nIK failed to find a solution")
