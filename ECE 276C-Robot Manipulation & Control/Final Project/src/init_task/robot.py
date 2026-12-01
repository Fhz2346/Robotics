from .pybullet import *
from Pathes import P

robot = p.loadURDF(
    str(P.asset_dir / "three_link_payload.urdf"),
    useFixedBase=True,
    flags=p.URDF_USE_INERTIA_FROM_FILE,
)
JOINT_NAMES = ["baseHinge", "interArm", "interArm2"]
N = 3  # num of controllable joints
LINK_LENGTH = 0.2
LINK_NAMES = ["arm1", "arm2", "arm3"]
joint_name2id = {
    p.getJointInfo(robot, i)[1].decode("utf-8"): i for i in range(p.getNumJoints(robot))
}
joints = [joint_name2id[n] for n in JOINT_NAMES]
for jid in joints:
    p.setJointMotorControl2(robot, jid, p.VELOCITY_CONTROL, force=0)

link_name2id = {
    p.getJointInfo(robot, i)[12].decode("utf-8"): i
    for i in range(p.getNumJoints(robot))
}
arm_links = [link_name2id[n] for n in LINK_NAMES]
payload_link = link_name2id["payload"]


def fk(q: np.ndarray):
    if q.shape != (N,):
        raise ValueError("q must contain [q1, q2, q3]")

    q1, q2, q3 = q
    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c3, s3 = np.cos(q3), np.sin(q3)

    rotation_z1 = np.array([
        [c1, -s1, 0.0],
        [s1, c1, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation_x90 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    rotation_z2 = np.array([
        [c2, -s2, 0.0],
        [s2, c2, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation_z3 = np.array([
        [c3, -s3, 0.0],
        [s3, c3, 0.0],
        [0.0, 0.0, 1.0],
    ])

    rotation_arm2 = rotation_z1 @ rotation_x90 @ rotation_z2
    rotation_arm3 = rotation_arm2 @ rotation_z3

    arm1_tip = rotation_z1 @ np.array([0.0, 0.0, LINK_LENGTH])
    arm2_tip = arm1_tip + rotation_arm2 @ np.array([LINK_LENGTH, 0.0, 0.0])
    p_tip = arm2_tip + rotation_arm3 @ np.array([LINK_LENGTH, 0.0, 0.0])
    return p_tip


def get_Jacobian(q: np.ndarray):
    if q.shape != (N,):
        raise ValueError("q must contain [q1, q2, q3]")

    q1, q2, q3 = q
    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c3, s3 = np.cos(q3), np.sin(q3)

    rotation_z1 = np.array([
        [c1, -s1, 0.0],
        [s1, c1, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation_x90 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    rotation_z2 = np.array([
        [c2, -s2, 0.0],
        [s2, c2, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation_z3 = np.array([
        [c3, -s3, 0.0],
        [s3, c3, 0.0],
        [0.0, 0.0, 1.0],
    ])

    rotation_arm2 = rotation_z1 @ rotation_x90 @ rotation_z2
    rotation_arm3 = rotation_arm2 @ rotation_z3
    base = np.zeros(3)
    joint2_origin = rotation_z1 @ np.array([0.0, 0.0, LINK_LENGTH])
    joint3_origin = joint2_origin + rotation_arm2 @ np.array([LINK_LENGTH, 0.0, 0.0])
    p_tip = joint3_origin + rotation_arm3 @ np.array([LINK_LENGTH, 0.0, 0.0])

    axis1 = np.array([0.0, 0.0, 1.0])
    axis23 = rotation_z1 @ rotation_x90 @ np.array([0.0, 0.0, 1.0])
    return np.column_stack((
        np.cross(axis1, p_tip - base),
        np.cross(axis23, p_tip - joint2_origin),
        np.cross(axis23, p_tip - joint3_origin),
    ))


class ForceSensor:

    def __init__(self):
        self.name = "tipPayloadFixed"
        self.joint = joint_name2id[self.name]
        self.rng = np.random.default_rng(seed=42)
        self.noise_std = 0.05
        p.enableJointForceTorqueSensor(robot, self.joint, enableSensor=True)

    def read_wrench(self):
        reaction_wrench = np.asarray(p.getJointState(robot, self.joint)[2], dtype=float)
        return reaction_wrench + self.rng.normal(0, self.noise_std, size=6)


force_sensor = ForceSensor()
