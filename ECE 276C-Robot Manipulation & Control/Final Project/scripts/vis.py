import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import animation
import matplotlib.pyplot as plt
from Pathes import P


ANIMATION_FPS = 12
def save_visualizations(logs: list[dict], frames: list[dict], true_mass: float, scheduled=False):
    mode = "scheduled" if scheduled else "baseline"
    out_dir = P.out_dir / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    times = [sample["time"] for sample in logs]

    # Time histories used to understand the controller and estimator behavior.
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    axes[0].plot(times, [sample["p"][2] for sample in logs], label="Measured height", linewidth=1.8)
    axes[0].plot(times, [sample["p_desired"][2] for sample in logs], "--", label="Desired height", linewidth=1.5)
    axes[0].set_ylabel("Height (m)")
    axes[0].legend()

    axes[1].plot(times, [sample["p"][0] for sample in logs], label="X", linewidth=1.5)
    axes[1].plot(times, [sample["p_desired"][0] for sample in logs], "--", label="X desired", linewidth=1.2)
    axes[1].plot(times, [sample["p"][1] for sample in logs], label="Y", linewidth=1.5)
    axes[1].plot(times, [sample["p_desired"][1] for sample in logs], "--", label="Y desired", linewidth=1.2)
    axes[1].set_ylabel("Horizontal position (m)")
    axes[1].legend(ncol=2)

    axes[2].plot(times, [sample["mass_estimated"] for sample in logs], label="Estimated mass", linewidth=1.8)
    axes[2].axhline(true_mass, color="0.4", linestyle="--", label="Plant mass")
    axes[2].set_ylabel("Payload mass (kg)")
    axes[2].legend()

    force_commanded = np.asarray([sample["force_commanded"] for sample in logs])
    axes[3].plot(times, [sample["force_measured"] for sample in logs], label="Measured wrist Fz", linewidth=1.5)
    for axis, label in enumerate(("Fx command", "Fy command", "Fz command")):
        axes[3].plot(times, force_commanded[:, axis], label=label, linewidth=1.2)
    axes[3].set_ylabel("Cartesian force (N)")
    axes[3].legend(ncol=2)

    commanded_torque_norm = [
        float(np.linalg.norm(sample["torque_commanded"]))
        for sample in logs
    ]
    applied_torque_norm = [
        float(np.linalg.norm(sample["torque_applied"]))
        for sample in logs
    ]
    axes[4].plot(times, commanded_torque_norm, "--", label="Commanded torque norm")
    axes[4].plot(times, applied_torque_norm, label="Applied torque norm")
    axes[4].set_ylabel("Joint torque norm (N·m)")
    axes[4].set_xlabel("Time (s)")
    axes[4].legend()
    fig.suptitle(f"{mode.capitalize()} payload lift — controller traces")
    fig.savefig(out_dir / "controller_traces.png", dpi=160)
    plt.close(fig)

    # Matplotlib 3D animation of the link chain and end-effector path.
    if not frames:
        return out_dir
    fig = plt.figure(figsize=(8, 6), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Three-link payload lift with mass estimation")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_xlim(-0.1, 0.55)
    ax.set_ylim(-0.35, 0.35)
    ax.set_zlim(0.0, 0.55)
    ax.set_box_aspect((1.0, 1.0, 0.85))
    ax.view_init(elev=24, azim=135)
    ax.grid(True, alpha=0.25)

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    floor = Poly3DCollection(
        [[(-0.1, -0.35, 0.0), (0.55, -0.35, 0.0),
          (0.55, 0.35, 0.0), (-0.1, 0.35, 0.0)]],
        facecolor="#dfe7ec", edgecolor="#9aa8b1", alpha=0,
    )
    ax.add_collection3d(floor)

    robot_line, = ax.plot([], [], [], color="#34495e", linewidth=7,
                          solid_capstyle="round", label="Robot links")
    path_line, = ax.plot([], [], [], color="#2a9d8f", linewidth=2,
                         label="End-effector path")
    payload_dot = ax.scatter([], [], [], s=100, c="#f4a261",
                              edgecolors="#7f4f24", label="Payload")
    target_dot = ax.scatter([], [], [], s=60, marker="x", c="#e63946",
                            linewidths=2.5, label="Desired position")
    time_text = ax.text2D(0.03, 0.95, "", transform=ax.transAxes)
    ax.legend(loc="upper right")

    path_x, path_y, path_z = [], [], []

    def update(index):
        frame = frames[index]
        chain = frame["chain"]
        robot_line.set_data(chain[:, 0], chain[:, 1])
        robot_line.set_3d_properties(chain[:, 2])
        tip = frame["tip"]
        path_x.append(float(tip[0]))
        path_y.append(float(tip[1]))
        path_z.append(float(tip[2]))
        path_line.set_data(path_x, path_y)
        path_line.set_3d_properties(path_z)
        payload_dot._offsets3d = ([tip[0]], [tip[1]], [tip[2]])
        target = frame["target"]
        target_dot._offsets3d = ([target[0]], [target[1]], [target[2]])
        time_text.set_text(f"t = {frame['time']:.2f} s")
        return robot_line, path_line, payload_dot, target_dot, time_text

    movie = animation.FuncAnimation(
        fig, update, frames=len(frames),
        interval=1000 / ANIMATION_FPS, blit=False, repeat=True,
    )
    movie.save(
        out_dir / "robot_lift.gif",
        writer=animation.PillowWriter(fps=ANIMATION_FPS), dpi=110,
    )
    plt.close(fig)
    return out_dir
