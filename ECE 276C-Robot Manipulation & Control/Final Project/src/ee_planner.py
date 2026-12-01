import numpy as np


class QuinticTimeScaling:

    def __init__(self, duration):
        self.duration = duration

    def get(self, t):
        s = t / self.duration
        s = np.clip(s, 0.0, 1.0)
        blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        rate = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / self.duration
        accel = (60.0 * s - 180.0 * s**2 + 120.0 * s**3) / self.duration**2
        return blend, rate, accel


class EE1DQuinticPlanner:

    def __init__(self, duration, initial_pz, goal_pz):
        self.duration = duration
        self.initial_pz = initial_pz
        self.goal_pz = goal_pz
        self.lift_distance = self.goal_pz - self.initial_pz
        self.qts = QuinticTimeScaling(duration)

    def get(self, t):
        blend, rate, accel = self.qts.get(t)
        pz = self.initial_pz + self.lift_distance * blend
        vz = self.lift_distance * rate
        az = self.lift_distance * accel
        return pz, vz, az


if __name__ == "__main__":
    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np
    from Pathes import P
    duration = 3.0
    initial_pz = 0.025
    goal_pz = 0.30
    planner = EE1DQuinticPlanner(duration, initial_pz, goal_pz)
    times = np.linspace(0.0, duration, 301)
    trajectory = np.asarray([planner.get(t) for t in times])

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    axes[0].plot(times, trajectory[:, 0], color="#2878b5", linewidth=2)
    axes[0].set_ylabel("Height (m)")
    axes[0].set_ylim(0.0, 0.33)
    axes[0].axhline(goal_pz, color="0.45", linestyle="--", linewidth=1)

    axes[1].plot(times, trajectory[:, 1], color="#e07a24", linewidth=2)
    axes[1].set_ylabel("Velocity (m/s)")

    axes[2].plot(times, trajectory[:, 2], color="#31945a", linewidth=2)
    axes[2].axhline(0.0, color="0.45", linewidth=1)
    axes[2].set_ylabel("Acceleration (m/s²)")
    axes[2].set_xlabel("Time (s)")

    fig.suptitle("Quintic vertical lift trajectory")
    output_path = (
        Path(__file__).resolve().parents[1]
        / "output"
        / "baseline"
        / "quintic_trajectory.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    print(f"Saved trajectory plot to: {output_path}")
    plt.show()
