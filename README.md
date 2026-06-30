# PINN for Burgers' Equation — A JAX Implementation

A from-scratch implementation of Physics-Informed Neural Networks (PINNs) for solving the 1D viscous Burgers' equation in JAX, following Raissi et al. (2019). Reproduces the canonical benchmark with a relative L² error of **0.53%** against the spectral reference.

![Result](pinn_burgers_result.png)

## Problem

The 1D viscous Burgers' equation captures the interplay between nonlinear convection and viscous diffusion — the simplest setting in which a shock-like structure forms from smooth initial data. It is the standard first benchmark in the PINN literature.

$$
u_t + u \, u_x - \frac{0.01}{\pi} u_{xx} = 0, \qquad t \in [0, 1], \; x \in [-1, 1]
$$

with initial condition $u(0, x) = -\sin(\pi x)$ and Dirichlet boundary conditions $u(t, \pm 1) = 0$.

## Method

The solution $u(t, x)$ is represented directly by a neural network $u_\theta(t, x)$. Training enforces three constraints simultaneously through a composite loss:

$$
\mathcal{L} = \lambda_{\text{PDE}} \, \mathcal{L}_{\text{PDE}} + \lambda_{\text{IC}} \, \mathcal{L}_{\text{IC}} + \lambda_{\text{BC}} \, \mathcal{L}_{\text{BC}}
$$

where each term is the mean squared residual of the corresponding constraint, evaluated on sampled collocation points. PDE derivatives ($u_t$, $u_x$, $u_{xx}$) are obtained analytically via JAX's automatic differentiation — no finite differences anywhere.

**Configuration**

| Component | Choice |
|---|---|
| Architecture | 8-layer MLP, 20 units per hidden layer, tanh activation |
| Output layer | Linear (no activation) |
| Initialization | Xavier-scaled normal |
| Collocation points | 10,000 (uniform over domain) |
| Initial condition points | 50 |
| Boundary condition points | 50 (25 per boundary) |
| Loss weights | $\lambda_{\text{PDE}} = 1$, $\lambda_{\text{IC}} = 10$, $\lambda_{\text{BC}} = 1$ |
| Optimizer (phase 1) | Adam, 15,000 epochs, lr = 5e-4 |
| Optimizer (phase 2) | L-BFGS, 500 iterations, zoom line search |

The two-stage Adam → L-BFGS schedule is standard for PINNs: Adam locates a good basin quickly; L-BFGS uses curvature information to settle into the narrow valley around the optimum, which is essential for sharpening the shock region.

## Results

Comparison against `burgers_shock.mat` (Raissi's high-fidelity spectral reference, 256 × 100 grid):

| Metric | Value |
|---|---|
| Relative L² error | **0.53%** |
| L∞ error | **0.0559** |
| Training time (Colab T4) | ~5 min |

The left panel above shows training loss over Adam epochs; the middle panels compare the PINN prediction with the spectral reference; the rightmost panel visualizes the pointwise absolute error, concentrated in a thin band around the developing shock at $x = 0$.

Cross-sections at $t = 0.25, 0.50, 0.75$ show near-perfect agreement between the PINN prediction and the reference solution across the domain, including in the post-shock region:

![Cross-sections](pinn_burgers_slices.png)

## Repository contents

```
.
├── PINN.ipynb                  # Self-contained notebook (network → loss → training → comparison)
├── burgers_shock.mat           # Spectral reference (256 × 100), from Raissi's PINNs repo
├── pinn_burgers_result.png     # Loss curve + prediction/reference/error heatmaps
├── pinn_burgers_slices.png     # 1D cross-sections at three time slices
├── requirements.txt
└── README.md
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook PINN.ipynb
```

A GPU runtime is recommended; on Google Colab with a T4 the full training (Adam + L-BFGS) completes in roughly five minutes.

## Notes on what the implementation does and does not include

This implementation reproduces the core PINN method as introduced in Raissi et al. (2019). It does **not** include several refinements that are standard in more recent work and that would be needed to push the error well below 0.5%: residual-based adaptive resampling, NTK-informed or GradNorm loss balancing, Fourier feature embeddings, or domain decomposition. These are natural next steps for any extension of this work.

The error reported here is computed against the spectral reference on a 256 × 100 evaluation grid (i.e., out-of-sample relative to the 10,000 random collocation points used during training).

## References

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). [Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations](https://doi.org/10.1016/j.jcp.2018.10.045). *Journal of Computational Physics*, 378, 686–707.

Raissi's reference implementation and the spectral solution data: [maziarraissi/PINNs](https://github.com/maziarraissi/PINNs).

## Author

Kadir Gokdeniz — [kadirgokdeniz.com](https://kadirgokdeniz.com) · [LinkedIn](https://linkedin.com/in/gokdenizkadir)
