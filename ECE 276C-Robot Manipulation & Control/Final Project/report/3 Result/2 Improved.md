We compared fixed and scheduled gains for payloads of $0.1$, $1.0$, and $10.0~\mathrm{kg}$. The two tables report the vertical tracking root mean square error (RMSE) over the full run and the maximum height above the final target.

**Vertical Tracking RMSE (mm)**

| Payload (kg) |  Fixed | Scheduled |
| -----------: | -----: | --------: |
|          0.1 | 302.35 |     13.64 |
|          1.0 |  11.70 |     39.37 |
|         10.0 |  90.80 |     95.16 |

**Height Overshoot (mm)**

| Payload (kg) |  Fixed | Scheduled |
| -----------: | -----: | --------: |
|          0.1 | 297.81 |      0.00 |
|          1.0 |   0.00 |      0.00 |
|         10.0 |  28.17 |      0.00 |

For the $0.1~\mathrm{kg}$ payload, the fixed-gain response oscillated sharply and failed to complete the lift. With scheduled gains, the height rose smoothly and finished $12.34~\mathrm{mm}$ below the target. For the $1.0~\mathrm{kg}$ payload, the scheduled controller lifted off later and had a larger tracking error.

For the $10.0~\mathrm{kg}$ payload, both controllers lagged behind the reference during the lift. The fixed-gain response oscillated around the target and failed to settle within the run. Gain scheduling removed the overshoot and brought the height within the settling tolerance $0.72~\mathrm{s}$ after the reference trajectory ended, although the full-run RMSE rose slightly.

![Height and tracking error for fixed and scheduled gains at three payload masses](response.png)


