# `turbulence-cascade-invariants`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108947.svg)](https://doi.org/10.5281/zenodo.25108947)

Zero-parameter, zero-extra-FFT, scale-safe algebraic Subgrid-Scale (SGS) turbulence models in pure **NumPy / SciPy**, derived from the exact 3D Cayley–Hamilton decomposition of the velocity gradient tensor $A = \nabla \mathbf{u} = \mathbf{S} + \boldsymbol{\Omega}$.

> **Scope & Honest Caveat:** Verified across 3D periodic turbulence (rotating, extreme `4:1:1` and `2:1:1` stretched grids, forced chiral, decaying isotropic, $Re = 1600$ Taylor–Green Vortex, inviscid $\nu = 0$, and 5 RNG-sampled blind out-of-distribution flows) plus an analytical 3D near-wall profile and transitional 3D channel flow. **Not yet validated on high-$Re_\tau$ fully developed wall-bounded turbulent channels or compressible/shocked flows.**

## Core Operators (`v0.1.0`)

Given the local $3 \times 3$ velocity gradient tensor $A_{ij} = \partial u_i / \partial x_j$, we first Frobenius-normalize $A_n = A / \max(\|A\|_F, 10^{-300})$ (guaranteeing exact scale homogeneity across 20 orders of magnitude, $10^{-10} \le |\nabla\mathbf{u}| \le 10^{+10}$) and form three dimensionless local invariants:

- **Vortex-stretching alignment:** $\Phi_{\text{VS}} = \frac{3}{2}\frac{|\mathbf{S}_n \boldsymbol{\omega}_n|^2}{\|\mathbf{S}_n\|_F^2 |\boldsymbol{\omega}_n|^2 + \varepsilon} \in [0, 1]$
- **Signed stretching vs. compression:** $\sigma_{\text{VS}} = \frac{\boldsymbol{\omega}_n^T \mathbf{S}_n \boldsymbol{\omega}_n}{|\mathbf{S}_n \boldsymbol{\omega}_n|\,|\boldsymbol{\omega}_n| + \varepsilon} \in [-1, 1]$
- **Signed Betchov strain self-amplification:** $\Phi_{\text{SSA}}^+ = 3\sqrt{6}\,\frac{\max(0, -\det \mathbf{S}_n)}{\|\mathbf{S}_n\|_F^3 + \varepsilon} \in [0, 1]$

1. **`gi_vreman_svs_boost(A, dx, dy, dz)` (Default All-Rounder):**
   $$\nu_t = \Phi_{\text{VS}} \cdot \min\!\left(1,\; \frac{1 + \sigma_{\text{VS}}}{2} + \frac{1}{2}\Phi_{\text{SSA}}^+\right) \cdot \nu_{t,\text{Vreman,aniso}}$$
2. **`gi_vreman_svs(A, dx, dy, dz)` (Rotating-Flow Specialist):**
   $$\nu_t = \Phi_{\text{VS}} \cdot \frac{1 + \sigma_{\text{VS}}}{2} \cdot \nu_{t,\text{Vreman,aniso}}$$

## Verified Benchmarks (`v0.1.0`, Zero Free Parameters)

| Model | 5-Regime Mean RMS | Worst RMS | Extreme 4:1:1 Box | Blind OOD Mean (Seed 7600) | Near-Wall $y^p$ | Axisym. Strain | $32^3$ CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GI-Vreman-SVS-Boost (Default)** | **10.40%** | **12.84%** | **9.47%** | **10.84%** (worst `12.50%`) | **$y^{3.05}$** | **`0.00`** | **8.5 ms** |
| **GI-Vreman-SVS (Rotating)** | **9.98%** | **14.62%** | **14.36%** | **7.79%** (worst `11.69%`) | **$y^{3.04}$** | **`0.00`** | **8.4 ms** |
| Dynamic Smagorinsky | 23.04% | 38.99% | 53.19% | 24.21% (worst `60.73%`) | $y^{0}$ | `0.00` | 19.2 ms |
| Sigma (2011) | 26.17% | 32.29% | 29.68% | 35.33% (worst `50.67%`) | $y^{2.92}$ | `0.00` | 21.1 ms |
| Vreman (2004) | 27.12% | 32.94% | 35.16% | 36.90% (worst `53.66%`) | $y^{1.02}$ | `0.0885` | 6.6 ms |
| WALE (1999) | 27.22% | 33.80% | 31.27% | 36.99% (worst `53.19%`) | $y^{3.01}$ | `0.0377` | 8.8 ms |

## Quickstart

```bash
pip install -r requirements.txt
python3 cascade_sgs.py --verify-invariants     # ~2s: scale, SO(3), Poiseuille, axisym, y^3 wall, speed
python3 cascade_sgs.py --blind-audit           # frozen-seed 7600 blind OOD 48^3->24^3 benchmark
```

```python
from cascade_sgs import gi_vreman_svs_boost, gi_vreman_svs
# A has shape (3, 3, Nx, Ny, Nz) with A[i, j] = du_i / dx_j
nu_t = gi_vreman_svs_boost(A, dx, dy, dz)
```

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (mathematical derivation, spectral/DNS benchmarking, and implementation).

## License

MIT License — see [LICENSE](LICENSE).

## Companion Zero-HPC Labs

- **[yang-mills-lattice-invariants](https://github.com/hugstr33s-art/yang-mills-lattice-invariants)** ([DOI: 10.5281/zenodo.25108949](https://doi.org/10.5281/zenodo.25108949)) — Pure-NumPy/SciPy 3D & 4D SU(N) lattice Yang–Mills laboratory (zero-gauge-fixing Casimir ratio $R_{\text{Cas}}$, Brown–Woch over-relaxation, finite-$T$ deconfinement split, center vortices, Dyson RMT, and topology).
- **[neumann-weil-lift](https://github.com/hugstr33s-art/neumann-weil-lift)** ([DOI: 10.5281/zenodo.25108871](https://doi.org/10.5281/zenodo.25108871)) — Uncapped Neumann Laplacian spectral lift & Rank-Deflated Chebyshev–Weil matrix pencil for $L$-function zeros and elliptic-curve BSD ranks (up to Rank 4) directly from finite prime tables.
