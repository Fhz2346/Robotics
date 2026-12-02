import numpy as np

from .robot_without_payload import robot_without_payload


class ModelBasedGainScheduler:
    """Scale Cartesian feedback using the arm model and estimated payload."""

    def __init__(self, cfg):
        self.m_ref = cfg.reference_mass
        self.scale_range = cfg.scale_range

    def update(self, q, jacobian, m_hat):
        arm_inertia = robot_without_payload.get_inertia(q)
        mobility = jacobian @ np.linalg.inv(arm_inertia) @ jacobian.T
        inverse_inertias, directions = np.linalg.eigh((mobility + mobility.T) * 0.5)
        inverse_inertias = np.maximum(inverse_inertias, 0.0)
        scales = (1.0 + m_hat * inverse_inertias) / (
            1.0 + self.m_ref * inverse_inertias
        )
        scales = np.clip(scales, *self.scale_range)
        return (directions * scales) @ directions.T
