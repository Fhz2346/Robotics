import numpy as np
from .robot import *
from .get import get_q, get_dq


def read_q():
    return get_q()


def read_dq():
    return get_dq()


def read_sensor_wrench_world():
    """Read a fixed-joint F/T sensor and rotate its wrench into world axes."""
    s_wrench = force_sensor.read_wrench()
    sensor_orn = p.getLinkState(robot, force_sensor.joint, computeForwardKinematics=True)[5]
    w_force = p.rotateVector(sensor_orn, s_wrench[:3])
    w_torque = p.rotateVector(sensor_orn, s_wrench[3:6])
    return np.asarray([*w_force, *w_torque], dtype=float)


def read_sensor_force_z_world():
    """Read the Z component of the sensor force in world axes."""
    w_wrench = read_sensor_wrench_world()
    w_force_z = w_wrench[2]
    return w_force_z
