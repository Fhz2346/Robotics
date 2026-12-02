When gain scheduling was enabled, the controller adjusted the Cartesian PD gains at each controller update. The scheduler used the current joint angles $\mathbf{q}$, the translational Jacobian $\mathrm{J}(\mathbf{q})$, and the latest payload mass estimate $\hat m_i$.

We first obtained the joint-space inertia matrix $\mathrm{D}_{\mathrm{arm}}(\mathbf{q})$ from the robot model with zero payload mass. We then computed the Cartesian mobility matrix of the unloaded arm.
$$
\mathrm{A}(\mathbf{q})
=
\mathrm{J}(\mathbf{q})\,\mathrm{D}_{\mathrm{arm}}(\mathbf{q})^{-1}
\mathrm{J}(\mathbf{q})^\top.
$$
At a fixed arm configuration, $\mathrm{A}$ maps an end-effector force $\mathbf{F}_\mathrm{ee}$ to the part of the end-effector acceleration caused by that force.
$$
\mathbf{a}_\mathrm{ee}=\mathrm{A}(\mathbf{q})\mathbf{F}_\mathrm{ee}.
$$
We decomposed $\mathrm{A}$ into orthonormal directions and their eigenvalues.
$$
\mathrm{A}
=
\mathrm{U}\operatorname{diag}(\lambda_1,\lambda_2,\lambda_3)\mathrm{U}^\top.
$$
Each column of $\mathrm{U}$ gives a Cartesian direction, and the corresponding $\lambda_j$ describes the inverse effective inertia of the unloaded arm in that direction. The implementation set any negative eigenvalue to zero before computing the gains. For each direction $j$, the gain scale was
$$
s_j=\frac{1+\hat m_i\lambda_j}{1+m_{\mathrm{ref}}\lambda_j}=\frac{1/\lambda_j+\hat{m}_i}{1/\lambda_j+m_\mathrm{ref}},
\qquad j=1,2,3.
$$
We clipped each $s_j$ to the range $[0.30,\,2.00]$.

The nominal gains $\mathrm{K}_p$ and $\mathrm{K}_d$ correspond to the reference payload mass $m_{\mathrm{ref}}=3.0~\mathrm{kg}$.
We formed the gain scaling matrix in world coordinates as
$$
\mathrm{S}
=
\mathrm{U}\operatorname{diag}(s_1,s_2,s_3)\mathrm{U}^\top.
$$
and give it to cartesian force controller.