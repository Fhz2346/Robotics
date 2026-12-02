We simulated the lifting task in PyBullet. The physics simulation ran at $240~\mathrm{Hz}$ with a fixed time step of $\Delta t=(1/240)=4.17~\mathrm{ms}$ and gravity $g=9.81~\mathrm{m/s^2}$ acted in the negative $z$ direction. The ground was a fixed surface at $z=0$.

The task was to lift a payload of unknown mass to a height of $0.30~\mathrm{m}$ above the ground. The payload was rigidly attached to the robot tip. The desired tip position followed a predefined smooth vertical trajectory over $3~\mathrm{s}$, with its horizontal coordinates held fixed. The target height was then held for another $4~\mathrm{s}$ to allow the system to settle. During the lift, the mass estimator used the measured vertical force $F_z^{\mathrm{meas}}$ and the computed vertical tip velocity $v_{\mathrm{tip},z}$ to estimate the payload mass.

The robot was a fixed-base manipulator with three revolute joints and three cylindrical links. Each link was $0.20~\mathrm{m}$ long and had a mass of $0.0754~\mathrm{kg}$. The first joint rotated the arm about the vertical axis. The second and third joints had parallel axes and moved the arm in a vertical plane. A point-mass payload was rigidly attached to the tip of the third link. Its default mass was $m=3.0~\mathrm{kg}$ and could be changed in the experiment configuration.

**Sensor readings available to the controller and mass estimator** We assumed that a physical robot could measure the joint angles $\mathbf{q}$, the joint angular velocities $\dot{\mathbf{q}}$, and the reaction forces and torques at the connection between the arm and the payload. In simulation, a six-axis force/torque sensor provided three force components and three torque components. We added zero-mean Gaussian noise with a standard deviation of $0.05$ to each component in its corresponding units, then expressed the readings in world coordinates. The controller computed the tip position and velocity from $\mathbf{q}$ and $\dot{\mathbf{q}}$. The mass estimator used the vertical force reading and the computed vertical tip velocity.

**Simulation data for evaluation.** PyBullet provided direct access to the payload position and linear velocity, whether the payload touched the ground, and the total normal force at the payload–ground contacts. These values were available for evaluation and were outside the feedback loop. The simulation also returned the true payload mass, which could be compared with the estimated mass.

The three revolute joints were independently torque-controlled. The controller computed a torque command every five simulation steps, giving a control time step of $\Delta t_c=5\Delta t=(1/48)~\mathrm{s}$

To model the response lag of real actuators, we used a first-order model for each joint. At each simulation step, the applied torque was updated as
$$
\boldsymbol{\tau}_{\mathrm{applied},k}
=
\boldsymbol{\tau}_{\mathrm{applied},k-1}
+
\alpha\left(\boldsymbol{\tau}_{\mathrm{cmd},k}
-
\boldsymbol{\tau}_{\mathrm{applied},k-1}\right),
\qquad
\alpha=1-e^{-\Delta t/T_a}.
$$
Here, $\boldsymbol{\tau}_{\mathrm{cmd},k}$ is the latest torque command and $\boldsymbol{\tau}_{\mathrm{applied},k}$ is the torque applied at simulation step $k$. The simulation time step was $\Delta t=(1/240)\,\mathrm{s}$, and the actuator time constant was $T_a=0.05\,\mathrm{s}$. When the command was held constant, the applied torque moved about $8\%$ of the remaining difference toward the command at each simulation step.
