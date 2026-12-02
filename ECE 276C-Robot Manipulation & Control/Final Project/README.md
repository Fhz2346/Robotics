# ECE 276C Final Project: Lifting Unknown Payloads with Online Mass Estimation and Model-Based Gain Scheduling

This project simulates a fixed-base, three-joint robot lifting a payload in PyBullet. The controller estimates the unknown payload mass online, tracks a smooth vertical end-effector trajectory, and maps Cartesian forces to joint torques. An optional model-based gain scheduler adjusts the Cartesian feedback gains using the estimated payload mass and robot configuration.

## Demo

### Baseline lift

The traces show the end-effector response, mass estimate, commanded/measured forces, and actuator torque.

<div align="center">
  <img src="output/baseline/controller_traces.png" alt="Baseline controller traces" width="48%">
  <img src="output/baseline/robot_lift.gif" alt="Baseline lift animation" width="48%">
</div>

the result is pretty good, response is quickly, mass estimation is accurate and there is no overshoot
### Fixed gains versus gain scheduling

The comparison plot shows the height response and tracking error for the tested payload masses. The full metrics are available in [`metrics.csv`](output/compare/metrics.csv).

<div align="center">
  <img src="output/compare/response.png" alt="Fixed versus scheduled gain comparison" width="75%">
</div>
fixed gain did a good job in 1kg because it was originally designed for 3 kg, but it crash in 0.1 kg and has significant overshoot in 10 kg

scheduled gain did a good job in all three settings but it did not outperform fixed gain in 1 kg

## Features

- Three-link robot and ground plane described by URDF files in `asset/`.
- Online payload mass estimation from noisy wrist force/torque sensor readings.
- Cartesian position and velocity feedback with acceleration and gravity feedforward.
- Joint torque control with arm gravity compensation, damping, and first-order actuator lag.
- Optional model-based gain scheduling, disabled by default.
- Matplotlib plots and a 3D lift animation for a single run.
- Multi-mass fixed-gain versus scheduled-gain comparison with summary metrics.

## Environment

The project was set up to run in the `ece276c` Conda environment. Activate it and install the Python packages if they are not already present:

```powershell
conda activate ece276c
python -m pip install numpy pybullet matplotlib hydra-core pillow
$env:PYTHONPATH = "$PWD/src"
```

Run commands from the project root. `PYTHONPATH` lets the scripts import modules from `src/`.

## Run a Single Lift

```powershell
python scripts/baseline.py
```

The default configuration uses the payload mass in the URDF (3 kg), lifts to 0.30 m over 3 seconds, and holds the target for another 4 seconds. The output is saved under `output/baseline/`; enabling gain scheduling changes the output folder to `output/scheduled/`.

Hydra settings can be overridden from the command line. For example, to lift a 1 kg payload with gain scheduling enabled:

```powershell
python scripts/baseline.py robot.payload_mass=1.0 controller.scheduler.enabled=true
```

The single-run script saves `controller_traces.png` and `robot_lift.gif`.

## Compare Fixed and Scheduled Gains

```powershell
python scripts/compare.py
```

By default, this runs both controller modes for payload masses of 0.1, 1, and 10 kg. A different set of three positive masses can be supplied:

```powershell
python scripts/compare.py --masses 0.25 1.0 5.0
```

The comparison saves `response.png` and `metrics.csv` under `output/compare/`. When custom masses are supplied, the output directory name includes those masses. Metrics include height-tracking RMSE, peak tracking error, overshoot, settling time after the trajectory, final height error, final estimated mass, and the number of force-limit samples.

## Configuration

The main configuration is `config/lift.yaml`:

| Setting | Default | Purpose |
| --- | ---: | --- |
| `robot.initial_q` | `[0.0, -1.0, 0.966459204643928]` | Initial joint angles in radians |
| `robot.payload_mass` | `null` | Use the URDF mass when null; otherwise set the simulated payload mass in kg |
| `controller.scheduler.enabled` | `false` | Select fixed gains (`false`) or model-based gain scheduling (`true`) |
| `controller.scheduler.reference_mass` | `3.0` kg | Reference payload mass used by the scheduler |
| `controller.scheduler.scale_range` | `[0.30, 2.0]` | Lower and upper limits on gain scaling |
| `task.target_height` | `0.30` m | Target end-effector height |
| `task.duration.trajectory` | `3.0` s | Duration of the smooth lift trajectory |
| `task.duration.settling` | `4.0` s | Additional time at the target height |

The physics simulation runs at 240 Hz. The controller and mass estimator update every five simulation steps (48 Hz). The joint actuator model has a 0.05 s time constant and is applied at each physics step.

## Control Loop

At each controller update, the simulation reads joint positions and velocities and a noisy wrist force/torque measurement. Forward kinematics and the translational Jacobian provide the end-effector position and velocity. The mass estimator uses vertical force and filtered vertical acceleration to update the payload mass estimate. The force controller combines mass-based feedforward with Cartesian position and velocity feedback; the gain scheduler optionally scales the feedback based on the robot model and estimated mass. Finally, the torque controller applies the Jacobian-transpose force mapping, arm gravity compensation, and joint damping. The actuator lag is modeled between the commanded and applied joint torques.

The payload starts in contact with the ground. PyBullet contact and true-mass data are used for simulation evaluation; they are not controller sensor inputs.

## Project Layout

```text
asset/                       Robot and ground URDF models
config/lift.yaml              Main task and controller configuration
scripts/baseline.py           Single-lift runner and visualization output
scripts/run.py                Shared simulation loop
scripts/compare.py            Fixed-gain versus scheduled-gain experiment
scripts/vis.py                Matplotlib plots and 3D animation
src/controller/               Cartesian force, torque, and gain scheduling
src/estimator/                Payload mass and acceleration estimators
src/init_task/                PyBullet setup, robot model, sensors, and actuators
report/                       Project methods, experiment setup, results, and discussion
output/                       Generated plots, animations, and comparison metrics
```
