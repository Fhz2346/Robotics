import argparse
import csv
import math
from run import simulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from init_task import client_id, p
from Pathes import P


def summarize(logs, mass, mode, target, trajectory_duration):
    time = np.array([sample["time"] for sample in logs])
    height = np.array([sample["p"][2] for sample in logs])
    desired = np.array([sample["p_desired"][2] for sample in logs])
    error = desired - height
    # Settling requires remaining within 2% of the lift after trajectory end.
    tolerance = 0.02 * abs(target - desired[0])
    outside = np.flatnonzero((time > trajectory_duration) & (abs(height - target) > tolerance))
    settled_index = outside[-1] + 1 if outside.size else np.searchsorted(time, trajectory_duration)
    return {
        "payload_kg": mass,
        "mode": mode,
        "rmse_mm": 1000 * np.sqrt(np.mean(error**2)),
        "peak_tracking_error_mm": 1000 * np.max(np.abs(error)),
        "overshoot_mm": 1000 * max(0.0, np.max(height - target)),
        "settling_after_trajectory_s": (
            max(0.0, time[settled_index] - trajectory_duration)
            if settled_index < len(time) else None
        ),
        "final_error_mm": 1000 * error[-1],
        "final_mass_estimate_kg": logs[-1]["mass_estimated"],
        "final_vertical_gain_scale": logs[-1]["vertical_gain_scale"],
        "force_limit_samples": sum(
            np.linalg.norm(sample["force_commanded"]) >= 120.0 - 1e-9 for sample in logs
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masses", type=float, nargs=3, default=(0.1, 1, 10),
                        metavar="KG", help="three positive payload masses (default: 0.1 1 10)")
    masses = tuple(parser.parse_args().masses)
    if any(not math.isfinite(mass) or mass <= 0 for mass in masses):
        parser.error("all payload masses must be finite and positive")

    cfg = OmegaConf.load(P.cfg_dir / "lift.yaml")
    suffix = "" if masses == (0.1, 1, 10) else "_" + "_".join(map(str, masses))
    out_dir = P.out_dir / f"compare{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    state = p.saveState(physicsClientId=client_id)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, constrained_layout=True)
    summaries = []
    heights_by_mode = {"fixed": [], "scheduled": []}
    try:
        for mass, (height_ax, error_ax) in zip(masses, axes):
            cfg.robot.payload_mass = mass
            for enabled, mode in ((False, "fixed"), (True, "scheduled")):
                p.restoreState(stateId=state, physicsClientId=client_id)
                cfg.controller.scheduler.enabled = enabled
                logs, _, plant_mass = simulate(cfg)
                time = [sample["time"] for sample in logs]
                height = np.array([sample["p"][2] for sample in logs])
                desired = np.array([sample["p_desired"][2] for sample in logs])
                if not np.all(np.isfinite(height)):
                    raise RuntimeError(f"Non-finite height for {mass} kg, {mode}")
                heights_by_mode[mode].append(height)
                if not enabled:
                    height_ax.plot(time, desired, "--", color="0.3", label="Reference")
                height_ax.plot(time, height, label=mode)
                error_ax.plot(time, 1000 * (desired - height), label=mode)
                summary = summarize(logs, plant_mass, mode, cfg.task.target_height,
                                    cfg.task.duration.trajectory)
                summaries.append(summary)
                print(f"{plant_mass:g} kg {mode:9s} RMSE {summary['rmse_mm']:7.2f} mm"
                      f" | overshoot {summary['overshoot_mm']:7.2f} mm")
            height_ax.set_ylabel(f"{mass:g} kg height (m)")
            error_ax.set_ylabel("Height error (mm)")
            height_ax.legend()
            error_ax.axhline(0, color="0.6", linewidth=0.8)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        fig.savefig(out_dir / "response.png", dpi=150)
        with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        for mode, heights in heights_by_mode.items():
            spread = 1000 * np.sqrt(np.mean(np.var(heights, axis=0)))
            print(f"{mode}: RMS height spread across payloads {spread:.2f} mm")
        print(f"Saved response.png and metrics.csv to {out_dir}")
    finally:
        plt.close(fig)
        p.disconnect(physicsClientId=client_id)


if __name__ == "__main__":
    main()
