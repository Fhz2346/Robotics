
|     | $\hat{\mathbf{u}}$                  | $\begin{bmatrix}0&-u_z&u_y\\u_z&0&-u_x\\-u_y&u_x&0\end{bmatrix}$                                                                                                                                                                                       |
| --- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|     | $\exp(\hat{\boldsymbol{\theta}})$   | $\displaystyle\mathrm{I}+\left(\frac{\sin\|\boldsymbol{\theta}\|}{\|\boldsymbol{\theta}\|}\right)\hat{\boldsymbol{\theta}}+\left(\frac{1-\cos\|\boldsymbol{\theta}\|}{\|\boldsymbol{\theta}\|^{2}}\right)\hat{\boldsymbol{\theta}}^{2}$                |
|     | $\mathrm{J}_L(\boldsymbol{\theta})$ | $\mathrm{I}+\left(\frac{1-\cos\|\boldsymbol{\theta}\|}{\|\boldsymbol{\theta}\|^{2}}\right)\hat{\boldsymbol{\theta}}+\left(\frac{\|\boldsymbol{\theta}\|-\sin\|\boldsymbol{\theta}\|}{\|\boldsymbol{\theta}\|^{3}}\right)\hat{\boldsymbol{\theta}}^{2}$ |


| -   | $\boldsymbol{\xi}$       | $\begin{bmatrix}\boldsymbol{\rho}\\\boldsymbol{\theta}\end{bmatrix}$                                                             |
| --- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
|     | $\hat{\boldsymbol{\xi}}$ | $\begin{bmatrix}\hat{\boldsymbol{\theta}}&\boldsymbol{\rho}\\0&0\end{bmatrix}$                                                   |
| -   | $\mathrm{T}$             | $\begin{bmatrix}\mathrm{R}&\mathbf{p}\\\mathbf{0}^\top&1\end{bmatrix}$                                                           |
| --  | $\mathrm{T}$             | $\exp(\hat{\boldsymbol{\xi}})$                                                                                                   |
|     |                          | $\begin{bmatrix}\exp(\hat{\boldsymbol{\theta}})&\mathrm{J}_L(\boldsymbol{\theta})\boldsymbol{\rho}\\\mathbf{0}^T&1\end{bmatrix}$ |
|     | $\mathcal{T}$            | $Ad(\mathrm{T})$                                                                                                                 |
|     | $\mathcal{T}$            | $\begin{bmatrix}\mathrm{R}&\hat{\mathbf{p}}\mathrm{R}\\\mathbf{0}&\mathrm{R}\end{bmatrix}\in\mathbb{R}^{6\times6}$               |
