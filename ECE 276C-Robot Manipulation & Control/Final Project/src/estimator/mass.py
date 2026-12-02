import numpy as np
from .accelerate import *


class MassEstimator:

    def __init__(self, sample_period):
        self.accel_estimator = AccelerateEstimator(sample_period)
        self.mass = 0.0
        self.max_estimate = 15.0
        self.learning_rate = 0.08
        self.epsilon = 0.1
        self.prev_mass = self.mass

    def update(self, vz, force):
        self.accel_estimator.filter(vz)
        a = self.accel_estimator.get()
        regressor = a + G
        force_error = force - self.mass * regressor
        self.prev_mass = self.mass
        self.mass = self.mass + self.learning_rate * regressor * force_error / (
            regressor**2 + self.epsilon
        )
        self.mass = np.clip(self.mass, 0.0, self.max_estimate)

    def get(self):
        return self.mass

    def is_converged(self):
        return abs(self.mass - self.prev_mass) < 0.01