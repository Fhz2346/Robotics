import math
from contextlib import nullcontext
import hydra
import numpy as np

from init_task import *
from ee_planner import EE1DQuinticPlanner 
from estimator import MassEstimator 
from controller import CartesianForceController, ModelBasedGainScheduler, TorqueController
from Pathes import P


def simulate(cfg, scheduler, animation_fps=None):
    if cfg.robot.payload_mass is not None:
        # Keep the URDF's tiny rotational inertia for its point payload.
        payload_inertia = p.getDynamicsInfo(robot, payload_link)[2]
        p.changeDynamics(
            robot,
            payload_link,
            mass=cfg.robot.payload_mass,
            localInertiaDiagonal=payload_inertia,
        )
    actuator.applied_torque.fill(0.0)
    force_sensor.rng = np.random.default_rng(seed=42)
    q0 = cfg.robot.initial_q
    set_q(q0)
    warmup_steps = max(12, int(math.ceil(5.0 * actuator.time_constant / DT)))
    for _ in range(warmup_steps):
        warm_q = get_q()
        warm_dq = get_dq()
        warm_tau = get_arm_gravity_torque(warm_q, warm_dq)
        actuator.apply(warm_tau)
        p.stepSimulation()
    p.performCollisionDetection()

    initial_p_tip = fk(read_q())
    goal_pz = cfg.task.target_height
    total_duration = cfg.task.duration.trajectory + cfg.task.duration.settling

    mass_estimator = MassEstimator(sample_period=control_dt)
    force_controller = CartesianForceController()
    torque_controller = TorqueController()
    ee_planner = EE1DQuinticPlanner(cfg.task.duration.trajectory, initial_p_tip[2], goal_pz)

    logs: list[dict] = []
    frames: list[dict] = []
    frame_every = max(1, int(round(1.0 / (animation_fps * DT)))) if animation_fps else None

    p_des = np.array(initial_p_tip)
    v_des = np.zeros(3)
    a_des = np.zeros(3)
    measured_force = 0.0
    m_hat = mass_estimator.get()
    gain_scale = None
    for step in range(int(math.ceil(total_duration / DT))):
        t = step * DT
        if step % control_steps == 0:
            q, dq = read_q(), read_dq()
            p_tip = fk(q)
            J = get_Jacobian(q)
            v_tip = J @ dq
            pz_des, vz_des, az_des = ee_planner.get(t)
            p_des[2] = pz_des
            v_des[2] = vz_des
            a_des[2] = az_des
            force_controller.set_objective(p_des, v_des, a_des)
            measured_force = read_sensor_force_z_world()
            mass_estimator.update(v_tip[2], measured_force)
            m_hat = mass_estimator.get()
            if scheduler is not None:
                gain_scale = scheduler.update(q, J, m_hat, not is_ee_contact_ground())
            commanded_force = force_controller.control(m_hat, p_tip, v_tip, gain_scale)
            commanded_torque = torque_controller.control(commanded_force, J, q, dq)

        # Hold the latest controller torque while the physics advances every DT.
        actuator.apply(commanded_torque)
        p.stepSimulation()

        q_log = read_q()
        p_log = fk(q_log)

        logs.append({
            "time": t + DT,
            "p": p_log,
            "p_desired": p_des.copy(),
            "mass_estimated": m_hat,
            "mass_filtered": scheduler.filtered_mass if scheduler is not None else m_hat,
            "vertical_gain_scale": float(gain_scale[2, 2]) if gain_scale is not None else 1.0,
            "force_measured": measured_force,
            "force_commanded": commanded_force.copy(),
            "torque_commanded": commanded_torque.copy(),
            "torque_applied": actuator.applied_torque.copy(),
        })

        if frame_every is not None and step % frame_every == 0:
            chain = [np.zeros(3)]
            for link_name in ("arm2", "arm3", "payload"):
                link_state = p.getLinkState(robot, link_name2id[link_name], computeForwardKinematics=True)
                chain.append(np.asarray(link_state[4], dtype=float))
            tip_now = np.asarray(
                p.getLinkState(robot, payload_link, computeForwardKinematics=True)[4],
                dtype=float,
            )
            frames.append(
                {
                    "time": t + DT,
                    "chain": np.asarray(chain),
                    "tip": tip_now,
                    "target": p_des.copy(),
                }
            )

    true_mass = float(p.getDynamicsInfo(robot, payload_link)[0])
    return logs, frames, true_mass


def run_simulation(cfg, animation_fps=None):
    settings = cfg.controller.scheduler
    scheduler = nullcontext()
    if settings.enabled:
        scheduler = ModelBasedGainScheduler(
            control_dt, settings.reference_mass, settings.filter_time,
            settings.min_scale, settings.max_scale,
        )
    with scheduler as active_scheduler:
        return simulate(cfg, active_scheduler, animation_fps)


@hydra.main(config_path=str(P.cfg_dir), config_name="baseline", version_base=None)
def main(cfg):
    from vis import ANIMATION_FPS, save_visualizations

    try:
        logs, frames, true_mass = run_simulation(cfg, ANIMATION_FPS)
        out_dir = save_visualizations(logs, frames, true_mass, cfg.controller.scheduler.enabled)
        print(f"Saved Matplotlib visualizations to: {out_dir}")
    finally:
        p.disconnect(physicsClientId=client_id)


if __name__ == "__main__":
    main()
