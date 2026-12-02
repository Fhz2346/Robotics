import numpy as np
from init_task.robot import P, p, payload_link


class RobotWithoutPayload:

    def __init__(self):
        self.client = p.connect(p.DIRECT)
        self.robot = p.loadURDF(
            str(P.asset_dir / "three_link_payload.urdf"),
            useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.client,
        )
        p.changeDynamics(
            self.robot,
            payload_link,
            mass=0,
            localInertiaDiagonal=[0, 0, 0],
            physicsClientId=self.client,
        )

    def get_inertia(self, q):
        joint_positions = np.asarray(q, dtype=float).tolist()
        inertia = p.calculateMassMatrix(self.robot, joint_positions, physicsClientId=self.client)
        return np.array(inertia)


robot_without_payload = RobotWithoutPayload()
