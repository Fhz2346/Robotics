At each controller update, we read the three joint angles $\mathbf{q}$ and joint angular velocities $\dot{\mathbf{q}}$. We used forward kinematics to compute the Cartesian position of the robot tip.
$$
\mathbf{p}_{\mathrm{tip}} = f_{\mathrm{FK}}(\mathbf{q}).
$$
We then evaluated the Jacobian $\mathrm{J}(\mathbf{q})$ at the current joint angles. This $3\times 3$ matrix maps the joint angular velocities to the Cartesian velocity of the tip.
$$
\mathrm{J}(\mathbf{q}) = \frac{\partial f_{\mathrm{FK}}(q)}{\partial q},
\qquad
\mathbf{v}_{\mathrm{tip}} = \mathrm{J}(\mathbf{q})\dot{\mathbf{q}}.
$$
The $z$ component of $\mathbf{v}_{\mathrm{tip}}$ gives the vertical tip velocity $v_{\mathrm{tip},z}$ used by the mass estimator.
