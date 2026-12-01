from init_task.pybullet import *


class AccelerateEstimator:

    def __init__(self, sample_period):
        self.sample_period = sample_period
        self.prior_vz = 0.0
        self.a = 0.0

    def estimate(self, vz):
        a_raw = (vz - self.prior_vz) / self.sample_period
        self.prior_vz = vz
        return a_raw

    def filter(self, vz):
        a_est = self.estimate(vz)
        self.a = 0.8 * self.a + 0.2 * a_est

    def get(self):
        return self.a
