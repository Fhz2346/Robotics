import numpy as np

from .robot import *


def set_q(q):
    for jid, angle in zip(joints, q):
        p.resetJointState(robot, jid, float(angle), targetVelocity=0.0)


def set_torque(tau):
    p.setJointMotorControlArray(robot, joints, p.TORQUE_CONTROL, forces=tau.tolist())
