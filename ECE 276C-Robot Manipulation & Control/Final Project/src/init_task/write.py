import numpy as np
from .robot import *
from .set import set_torque

control_steps = 5
control_dt = control_steps * DT


class TorqueActuator:
    """First-order actuator lag between commanded and applied joint torques."""

    def __init__(self, time_constant: float):
        if time_constant < 0.0:
            raise ValueError("time_constant must be positive")
        self.time_constant = time_constant
        self.alpha = 1.0 - np.exp(-float(DT) / self.time_constant) if self.time_constant > 0.0 else 1.0
        self.applied_torque = np.zeros(len(joints), dtype=float)

    def apply(self, commanded_torque):
        self.applied_torque += self.alpha * (commanded_torque - self.applied_torque)
        set_torque(self.applied_torque)

    def reset(self):
        self.applied_torque.fill(0.0)


actuator = TorqueActuator(time_constant=0.05)
