The torque controller mapped $\mathbf{F}_{\mathrm{cmd}}$ to joint torques using the transpose of the translational Jacobian $\mathrm{J}(\mathbf{q})$. It then added gravity compensation for the three arm links and a damping term proportional to the joint angular velocities.
$$
\boldsymbol{\tau}_{\mathrm{raw}}
=
\mathrm{J}(\mathbf{q})^\top \mathbf{F}_{\mathrm{cmd}}
+
\boldsymbol{\tau}_{\mathrm{g,arm}}
-
b\dot{\mathbf{q}},
\qquad
\boldsymbol{\tau}_{\mathrm{g,arm}}
=
-\sum_{\ell=1}^{3} \mathrm{J}_{\mathrm{com},\ell}(\mathbf{q})^\top m_\ell\mathbf{g}.
$$
Here, $\mathrm{J}_{\mathrm{com},\ell}$ is the translational Jacobian at the center of mass of arm link $\ell$, $m_\ell$ is its mass, and $b=0.04~\mathrm{N\,m\,s/rad}$ is the joint damping coefficient. We clipped each joint torque to $[-100,\,100]~\mathrm{N\,m}$ to obtain $\boldsymbol{\tau}_{\mathrm{cmd}}$. The actuator model used this command to update the applied torque $\boldsymbol{\tau}_{\mathrm{applied}}$.
