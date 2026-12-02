The mass estimator used the measured vertical force $F_z^{\mathrm{meas}}$ and the computed vertical tip velocity $v_{\mathrm{tip},z}$. It updated once per controller sample at $48~\mathrm{Hz}$. We use $i$ for the controller sample index and $\Delta t_c$ for the sample period.

We first estimated the vertical tip acceleration from two consecutive velocity samples. We then applied a low-pass filter to reduce noise from numerical differentiation.
$$
a^{\mathrm{raw}}_{\mathrm{tip},z,i}
=
\frac{v_{\mathrm{tip},z,i}-v_{\mathrm{tip},z,i-1}}{\Delta t_c},
\qquad
\hat a_{\mathrm{tip},z,i}
=
0.8\,\hat a_{\mathrm{tip},z,i-1}
+
0.2\,a^{\mathrm{raw}}_{\mathrm{tip},z,i}.
$$
When the payload is clear of the ground, Newton's second law gives $F_z=m(a_{\mathrm{tip},z}+g)$. We used this relation to predict the vertical force and compute the force error.
$$
\phi_i=\hat a_{\mathrm{tip},z,i}+g,
\qquad
\hat F_{z,i}=\hat m_{i-1}\phi_i,
\qquad
e_{F,i}=F_{z,i}^{\mathrm{meas}}-\hat F_{z,i}.
$$
The estimator updated the mass using a normalized gradient step.
$$
\hat m_i=\hat m_{i-1}+\eta\frac{\phi_i e_{F,i}}{\phi_i^2+\epsilon}.
$$
We clipped the mass estimate to the range $[0,\,15]~\mathrm{kg}$ after each update.
The initial mass estimate was $0~\mathrm{kg}$. We used a learning rate of $\eta=0.08$ and a regularization term of $\epsilon=0.1~\mathrm{m^2/s^4}$ to keep the denominator away from zero. The implementation applied the same update throughout the lift, including samples with ground contact. During contact, the ground reaction force also contributes to the vertical force balance.
