import numpy as np

from init_task.robot import P, p, payload_link


class ModelBasedGainScheduler:
    """Scale Cartesian force feedback to preserve nominal acceleration feedback."""

    def __init__(self, sample_period, reference_mass, filter_time, min_scale, max_scale):
        if not np.all(np.isfinite([sample_period, reference_mass, filter_time,
                                   min_scale, max_scale])):
            raise ValueError("scheduler settings must be finite")
        if sample_period <= 0 or reference_mass <= 0 or filter_time < 0:
            raise ValueError("invalid scheduler timing or reference mass")
        if not 0 < min_scale <= 1 <= max_scale:
            raise ValueError("scheduler scale bounds must contain 1")
        self.reference_mass = reference_mass
        self.filtered_mass = reference_mass
        self.alpha = -np.expm1(-sample_period / filter_time) if filter_time else 1.0
        self.min_scale = min_scale
        self.max_scale = max_scale

    def __enter__(self):
        # Separate model: the controller never reads the plant's payload mass.
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not connect to the PyBullet inertia model")
        try:
            self.arm = p.loadURDF(
                str(P.asset_dir / "three_link_payload.urdf"), useFixedBase=True,
                flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client,
            )
            p.changeDynamics(self.arm, payload_link, mass=0, localInertiaDiagonal=[0, 0, 0],
                             physicsClientId=self.client)
        except Exception:
            p.disconnect(self.client)
            raise
        return self

    def __exit__(self, *exc):
        p.disconnect(self.client)

    def update(self, q, jacobian, mass_estimate, trust_estimate=True):
        if trust_estimate and np.isfinite(mass_estimate) and mass_estimate >= 0:
            self.filtered_mass += self.alpha * (mass_estimate - self.filtered_mass)

        arm_inertia = np.asarray(p.calculateMassMatrix(
            self.arm, q.tolist(), physicsClientId=self.client,
        ))
        mobility = jacobian @ np.linalg.solve(arm_inertia, jacobian.T)
        inverse_inertias, directions = np.linalg.eigh((mobility + mobility.T) * 0.5)
        inverse_inertias = np.maximum(inverse_inertias, 0.0)
        # M(q,m) = M_arm(q) + m J.T J, so Lambda(q,m) = Lambda_arm(q) + m I
        # when J is full rank. Express the ratio through mobility for a
        # continuous unit scale in directions that lose mobility.
        scales = (1.0 + self.filtered_mass * inverse_inertias) / (
            1.0 + self.reference_mass * inverse_inertias
        )
        scales = np.clip(scales, self.min_scale, self.max_scale)
        return (directions * scales) @ directions.T
