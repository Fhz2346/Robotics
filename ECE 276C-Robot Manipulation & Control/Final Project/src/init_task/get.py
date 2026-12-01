import numpy as np
from .robot import *


def get_q():
    return np.array([p.getJointState(robot, jid)[0] for jid in joints])


def get_dq():
    return np.array([p.getJointState(robot, jid)[1] for jid in joints])


def get_link_com_jacobian(link, q, dq, local_com):
    zeros = [0.0, 0.0, 0.0]
    j_lin, j_ang = p.calculateJacobian(robot, link, local_com, q.tolist(), dq.tolist(), zeros)
    return np.asarray(j_lin), np.asarray(j_ang)


def get_arm_gravity_torque(q, dq):
    """Gravity compensation for the known arm links only."""
    tau = np.zeros(3)
    for link in arm_links:
        dyn = p.getDynamicsInfo(robot, link)
        mass = float(dyn[0])
        com_local = tuple(dyn[3])
        j_lin, _ = get_link_com_jacobian(link, q, dq, com_local)
        tau += j_lin.T @ np.array([0.0, 0.0, mass * G])
    return tau


def get_tip_pos():
    p_tip = p.getLinkState(robot, payload_link, computeForwardKinematics=True)[4]
    return np.asarray(p_tip)


def get_tip_state():
    tip_state = p.getLinkState(robot, payload_link, computeLinkVelocity=True, computeForwardKinematics=True)
    p_tip = np.asarray(tip_state[4])
    v_tip = np.asarray(tip_state[6])
    return p_tip, v_tip


def get_ground_force():
    return sum(
        float(contact[9])
        for contact in p.getContactPoints(
            bodyA=robot,
            bodyB=ground_body,
            linkIndexA=payload_link,
            linkIndexB=-1,
        )
    )

def is_ee_contact_ground():
    return bool(
        p.getContactPoints(
            bodyA=robot,
            bodyB=ground_body,
            linkIndexA=payload_link,
            linkIndexB=-1,
        )
    )
