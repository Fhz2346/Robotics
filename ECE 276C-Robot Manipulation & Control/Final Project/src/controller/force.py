import numpy as np
from init_task.pybullet import gravity


class CartesianForceController:
    """PD force controller for a world-frame 3D end-effector objective."""

    def __init__(self):
        self.kp = np.array([100.0, 100.0, 100.0], dtype=float)
        self.kd = np.array([30.0, 30.0, 30.0], dtype=float)
        self.max_force = 120.0

    def set_objective(self, pos, vel, acc):
        if any(value.shape != (3,) for value in (pos, vel, acc)):
            raise ValueError("Cartesian objectives must be 3D vectors")
        self.pos_des = pos
        self.vel_des = vel
        self.acc_des = acc

    def control(self, mass, pos, vel, gain_scale=None):
        if pos.shape != (3,) or vel.shape != (3,):
            raise ValueError("position and velocity must be 3D vectors")

        position_feedback = self.kp * (self.pos_des - pos)
        velocity_feedback = self.kd * (self.vel_des - vel)
        if gain_scale is not None:
            position_feedback = gain_scale @ position_feedback
            velocity_feedback = gain_scale @ velocity_feedback
        force = mass * (self.acc_des - gravity)
        force += position_feedback
        force += velocity_feedback

        force_norm = float(np.linalg.norm(force))
        if force_norm > self.max_force:
            force *= self.max_force / force_norm
        return force
