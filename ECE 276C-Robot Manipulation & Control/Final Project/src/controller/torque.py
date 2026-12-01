import numpy as np

from init_task.get import get_arm_gravity_torque


class TorqueController:

    def __init__(self):
        self.kd = 0.04
        self.max_torque = 100.0

    def control(self, force, J, q, dq):
        gravity_torque = get_arm_gravity_torque(q, dq)
        tau = J.T @ force + gravity_torque - self.kd * dq
        tau = np.clip(tau, -self.max_torque, self.max_torque)
        return tau
