At each controller update, the trajectory planner supplied the desired tip position $\mathbf{p}_{\mathrm{des}}$, velocity $\mathbf{v}_{\mathrm{des}}$, and acceleration $\mathbf{a}_{\mathrm{des}}$. We computed the position and velocity errors in world coordinates.
$$
\mathbf{e}_p=\mathbf{p}_{\mathrm{des}}-\mathbf{p}_{\mathrm{tip}},
\qquad
\mathbf{e}_v=\mathbf{v}_{\mathrm{des}}-\mathbf{v}_{\mathrm{tip}}.
$$
The force controller combined proportional–derivative (PD) feedback with a feedforward term based on the latest payload mass estimate $\hat m_i$.
$$
\mathbf{F}_{\mathrm{raw}}
=
\hat m_i(\mathbf{a}_{\mathrm{des}}-\mathbf{g})
+
\mathrm{S}(\mathrm{K}_p \mathbf{e}_p+\mathrm{K}_d \mathbf{e}_v),
\qquad
\mathbf{g}=[0,\,0,\,-g]^\top.
$$
The feedforward term accounts for the desired payload acceleration and its weight. The scalar gains were $K_p=100~\mathrm{N/m}$ and $K_d=30~\mathrm{N\,s/m}$. We used the same gain on all three Cartesian axes, so the corresponding gain matrices were $\mathrm{K}_p=K_p\mathrm{I}_3$ and $\mathrm{K}_d=K_d\mathrm{I}_3$, where $\mathrm{I}_3$ is the $3\times3$ identity matrix. Here, $\mathrm{S}$ is the gain scaling matrix. With gain scheduling disabled, $\mathrm{S}=\mathrm{I}_3$. If the magnitude of $\mathbf{F}_{\mathrm{raw}}$ exceeded $120~\mathrm{N}$, we scaled the vector to that magnitude while preserving its direction. The resulting force command was $\mathbf{F}_{\mathrm{cmd}}$.
