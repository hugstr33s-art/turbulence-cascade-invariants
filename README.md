# `turbulence-cascade-invariants`

> **User's Manual (Humans & AI Agents):** See **[`USER_MANUAL.md`](USER_MANUAL.md)** for installation, programmatic contracts, and the **[Watchmaker v6.0.6 SGS Temporal Fidelity Audit](audits/watchmaker_v606_sgs_temporal_audit.py)** (verifying temporal arrow-of-time preservation & `G27D`/`G27E` commutator breakouts across LES closures).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108947.svg)](https://doi.org/10.5281/zenodo.25108947)

> **Repository map and version cues:** See [`REPOSITORY_MAP.md`](REPOSITORY_MAP.md) for the primary implementation, audit categories, and the distinction between the repository release and the core operator version.

Scale-safe, zero-extra-FFT algebraic Subgrid-Scale (SGS) turbulence models in pure **NumPy / SciPy**, derived from the exact 3D Cayley–Hamilton decomposition of the velocity gradient tensor $A = \nabla \mathbf{u} = \mathbf{S} + \boldsymbol{\Omega}$, with **zero additional free parameters** beyond Vreman's standard fixed constant $c_v = 2.5 C_S^2$ ($C_S = 0.17$).

> **Scope & Honest Caveat:** Verified across 3D periodic turbulence (rotating, extreme `4:1:1` and `2:1:1` stretched grids, forced chiral, decaying isotropic, $Re = 1600$ Taylor–Green Vortex, inviscid $\nu = 0$, 2:1:1 Kelvin–Helmholtz shear transition, and 5 RNG-sampled blind out-of-distribution flows) plus an analytical 3D near-wall profile and transitional 3D channel flow. **Not yet validated on high-$Re_\tau$ fully developed wall-bounded turbulent channels or compressible/shocked flows.**

## Core Operators (`v0.1.1`)

Given the local $3 \times 3$ velocity gradient tensor $A_{ij} = \partial u_i / \partial x_j$, we first Frobenius-normalize $A_n = A / \max(\|A\|_F, 10^{-300})$ (guaranteeing exact scale homogeneity across 20 orders of magnitude, $10^{-10} \le |\nabla\mathbf{u}| \le 10^{+10}$) and form three dimensionless local invariants:

- **Vortex-stretching alignment:** $\Phi_{\text{VS}} = \frac{3}{2}\frac{|\mathbf{S}_n \boldsymbol{\omega}_n|^2}{\|\mathbf{S}_n\|_F^2 |\boldsymbol{\omega}_n|^2 + \varepsilon} \in [0, 1]$
- **Signed stretching vs. compression:** $\sigma_{\text{VS}} = \frac{\boldsymbol{\omega}_n^T \mathbf{S}_n \boldsymbol{\omega}_n}{|\mathbf{S}_n \boldsymbol{\omega}_n|\,|\boldsymbol{\omega}_n| + \varepsilon} \in [-1, 1]$
- **Signed Betchov strain self-amplification:** $\Phi_{\text{SSA}}^+ = 3\sqrt{6}\,\frac{\max(0, -\det \mathbf{S}_n)}{\|\mathbf{S}_n\|_F^3 + \varepsilon} \in [0, 1]$

1. **`gi_vreman_svs_boost(A, dx, dy, dz)` (Default All-Rounder):**
   $$\nu_t = \Phi_{\text{VS}} \cdot \min\!\left(1,\; \frac{1 + \sigma_{\text{VS}}}{2} + \frac{1}{2}\Phi_{\text{SSA}}^+\right) \cdot \nu_{t,\text{Vreman,aniso}}$$
2. **`gi_vreman_svs(A, dx, dy, dz)` (Rotating-Flow Specialist):**
   $$\nu_t = \Phi_{\text{VS}} \cdot \frac{1 + \sigma_{\text{VS}}}{2} \cdot \nu_{t,\text{Vreman,aniso}}$$

## Verified Benchmarks (`v0.1.1`)

All `% RMS` columns report the relative root-mean-square error of the resolved kinetic energy time series $E(t)$ for $24^3$ LES against filtered $48^3$ DNS: $100 \times \sqrt{\langle ((E_{\text{LES}} - E_{\text{DNS}}) / E_{\text{DNS}})^2 \rangle}$. Baseline constants use standard literature values: Vreman $c_v = 2.5 \times 0.17^2$, WALE $C_w = 0.50$, Sigma $C_\sigma = 1.35$.

| Model | 5-Regime Mean RMS | Worst RMS | Extreme 4:1:1 Box | Blind OOD Mean (`--blind-audit`, Seed 7600) | Near-Wall $y^p$ | Axisym. Strain | $32^3$ CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GI-Vreman-SVS-Boost (Default)** | **10.40%** | **12.84%** | **9.47%** | **11.94%** (worst `15.31%`) | **$y^{3.05}$** | **`0.00`** | **~8–15 ms** |
| **GI-Vreman-SVS (Rotating)** | **9.98%** | **14.62%** | **14.36%** | **9.90%** (worst `16.12%`) | **$y^{3.04}$** | **`0.00`** | **~8–15 ms** |
| Dynamic Smagorinsky | 23.04% | 38.99% | 53.19% | 26.97% (worst `88.11%`) | $y^{0}$ | `0.00` | ~19–30 ms |
| Sigma (2011) | 26.17% | 32.29% | 29.68% | 35.72% (worst `54.17%`) | $y^{2.92}$ | `0.00` | ~21–33 ms |
| Vreman (2004) | 27.12% | 32.94% | 35.16% | 36.94% (worst `55.46%`) | $y^{1.02}$ | `0.0885` | ~7–15 ms |
| WALE (1999) | 27.22% | 33.80% | 31.27% | 37.15% (worst `55.91%`) | $y^{3.01}$ | `0.0377` | ~9–13 ms |

**Higher-Resolution $64^3 \to 32^3$ Spectral Cascade & Pileup Audit:** Beyond $E(t)$ RMS, full-spectrum shell checks ($k = 1\dots 10$) confirm `GI-Vreman-SVS` (`0.057` $\log_{10} E(k)$ RMS, `0.93×` high-$k$ tail) and `GI-Vreman-SVS-Boost` (`0.065`, `0.86×`) achieve 3–4× lower spectral error than `Vreman`/`WALE`/`Sigma`/`Dynamic-Smag` (`0.205–0.243`, over-damped to `0.46–0.51×`) while eliminating `No-Model`'s `1.36×` high-$k$ pileup (`0.112`). On `2:1:1` shear ($\nu = 0.0008$), `SVS-Boost` (`0.013`) and `SVS` (`0.014`) beat all baselines (`0.018–0.072`) with zero high-$k$ pileup.

**A Priori Filtered-DNS & Honest Limitations ($48^3 \to 24^3$):** In developed isotropic decay (`43.5%` backscatter points) and transitional `2:1:1` shear (`48.5%` backscatter points), no positive-definite eddy-viscosity model ($\nu_t \ge 0$) can represent local backscatter ($\Pi^{\text{DNS}} < 0$), so all models sit in the standard pointwise correlation band ($r \approx 0.09\text{–}0.24$; `GI-Vreman-SVS-Boost` leads isotropic at $r = +0.202$). On isotropic decay, `GI-Vreman-SVS` (`2.81×`) and `GI-Vreman-SVS-Boost` (`3.49×`) cut `Vreman`/`WALE`/`Sigma`'s severe `10.4–10.7×` over-dissipation by 3–4×; on transitional `2:1:1` shear, `SVS` (`0.58×`) and `SVS-Boost` (`0.65×`) are mildly under-dissipative a priori compared to `Dynamic-Smag` (`1.27×`).

### Cross-Scale Triad Law, Rotation–Intermittency & 4D Chiral Theorem (Passes 83–90)

Band-pass and multi-dimensional ($d = 2, 3, 4, 5$) DNS audits against phase-randomized Gaussian nulls (identical $E(k)$, scrambled phases) establish the structural origin of the signed vortex-stretching invariant $\langle\sigma_{\text{VS}}\rangle$:

- **Octave-Ratio Switch-On Law ($64^3$):** Narrow 2-shell bands yield $\langle\sigma_{\text{VS}}\rangle \approx 0.000\text{--}0.009$ across the entire spectrum; stretching switches on sharply at octave bandwidth $k_{\max}/k_{\min} \approx 2.0$ (`+0.0848` at ratio `2.20`, `+0.2512` at ratio `15.0`, random-phase null `~0.000`). Disjoint 2:1 pairs (`[4..6) U [8..10)`) jump to `+0.0652` vs. `+0.0115` for non-local 3.5:1 pairs (`5.7x` weaker), invariant across a `2.5x` viscosity change.
- **Rotation–Intermittency Split ($\Omega_z = 3.0$):** Rotation suppresses quiet bulk-90% 2:1 triad stretching by `2.3x` (`+0.0476 -> +0.0205`), whereas intense vortex tubes (top 10% enstrophy) retain `+0.0903` (`4.4x` above the rotating bulk).
- **3D Helical Collapse & Exact 4D $\mathfrak{so}(4)$ Chiral Theorem:** Projecting 3D velocity onto pure $h_+$ or $h_-$ collapses $\langle\sigma_{\text{VS}}\rangle$ by `98–100%` (`+0.2192 -> +0.0051 / +0.0018`); single cross-scale channels $h_+(L)+h_-(S)$ (`+0.0094`) remain `6.5x` below full (`+0.0612`), confirming both chiralities must coexist within scales. Lifting to exact **4D Navier–Stokes ($16^4$)** reveals the pointwise algebraic parent: under the 4D Hodge split $\Omega = \Omega^+ + \Omega^-$, self-dual and anti-self-dual stretching vanish identically ($\mathrm{Tr}((\Omega^+)^T S \Omega^+) = \tfrac{1}{4}|\Omega^+|^2\,\mathrm{Tr}(S) \equiv 0$), forcing **100.0%** of 4D stretching into cross-chiral $\Omega^+ \leftrightarrow \Omega^-$ coupling (verified in physical space: balanced $|\chi_4| < 0.25$ regions stretch `2.5–2.7x` harder than polarized $|\chi_4| > 0.60$ regions). Lifting to **5D ($8^5$)** confirms the Betchov ratio `1/3` (`0.3333`) still holds identically even where Hodge duality disappears.

## Quickstart

```bash
pip install -r requirements.txt
python3 cascade_sgs.py --verify-invariants     # ~1-2s: scale, SO(3), Poiseuille, axisym, y^3 wall, speed
python3 cascade_sgs.py --blind-audit           # ~4-5 min on CPU: frozen-seed 7600 blind OOD 48^3->24^3 benchmark
```

```python
from cascade_sgs import gi_vreman_svs_boost, gi_vreman_svs
# A has shape (3, 3, Nx, Ny, Nz) with A[i, j] = du_i / dx_j
nu_t = gi_vreman_svs_boost(A, dx, dy, dz)
```

## References

- R. Betchov, *J. Fluid Mech.* **1**, 497 (1956).
- M. Germano, U. Piomelli, P. Moin & W. H. Cabot, *Phys. Fluids A* **3**, 1760 (1991).
- D. K. Lilly, *Phys. Fluids A* **4**, 633 (1992).
- F. Nicoud & F. Ducros, *Flow, Turbul. Combust.* **62**, 183 (1999) — WALE model.
- A. W. Vreman, *Phys. Fluids* **16**, 3670 (2004) — Anisotropic Vreman model.
- F. Nicoud, H. Baya Toda, O. Cabrit, S. Bose & J. Lee, *Phys. Fluids* **23**, 085106 (2011) — Sigma model.

## Passes 91–95: Non-Normal Schur Anatomy, Petermann Rigidity & Cross-Scale Commutators

- **Schur Normal ($D$) vs. Non-Normal Shear ($T$) Decomposition (3D $24^3$ & 4D $10^4$ NS vs. Spectrum-Matched Phase Null):** Real 3D turbulence pumps **+34% excess non-normality** (`1.106` vs. `0.823` null) and **+38% more shear energy** (`0.273` vs. `0.198`) into top-10% enstrophy vortex tubes, yet **99.2% of instantaneous vortex stretching lives in the Schur normal core $D$** (`<1%` in $T$) in both 3D and 4D.
- **Causal Time-Lag Reversal:** Tracking `||T(t)||^2` against future vs. past enstrophy growth in 3D NS ($24^3$) shows `corr(past) = +0.1487` vs. `corr(future) = +0.0145` (asymmetry `-0.1341`)—proving $D$-driven stretching generates non-normal shear $T$ as its wake rather than $T$ triggering the burst.
- **Petermann Rigidity & Cross-Scale Commutators (`32^3` 3D & `10^4` 4D NS):** Top-10% 3D vortex tubes sit **+30.5% closer to Exceptional Points** (`K_med = 2.015` vs. `1.544` null). Across adjacent 2:1 octaves, total matrix commutator `||[A_L, A_S]||_F / (||A_L|| ||A_S||)` drops below the phase-null in both 3D (`-4.87%` on $32^3$; `-6.5%` to `-6.9%` on $24^3$) and 4D (`-2.73%` on $10^4$), even as `[Ω_L, S_S]` rises (`+3.51%` 3D, `+3.11%` 4D)—exposing destructive cross-term interference inside `[A_L, A_S]`.

## Passes 96–98: Pseudospectra, Cross-Commutator Interference & Exact 3D/4D Betti Topology

- **Pseudospectral Amplification (`24^3` 3D NS):** Top-10% intense vortex tubes carry **+63% higher p90 resolvent amplification** (`A_p90 = 2.674`, `med = 1.305`) than the spectrum-matched phase-randomized null (`p90 = 1.639`, `med = 1.188`).
- **Destructive Cross-Term Cancellation Pinpointed (`24^3` 3D NS):** Inside the 2:1 octave commutator `[A_L, A_S]`, real 3D turbulence anti-aligns the symmetric cross-commutators **2.73× more strongly** (`cos([S_L, Ω_S], [Ω_L, S_S]) = -0.1576` vs. `-0.0577` null) and the skew commutators **2.01× more strongly** (`cos([S_L, S_S], [Ω_L, Ω_S]) = -0.0615` vs. `-0.0306` null).
- **Volume-Matched Exact 3D & 4D Cubical/Hypercubical Betti Topology (`32^3` 3D & `12^4` 4D NS):** Locking real 3D NS ($32^3$) and its spectrum-matched phase-null to the **exact same top-5% enstrophy volume** exposes a **`25.0×` topological loop excess (`b1 = 25` vs. `1` null)** with 33% fewer disconnected blobs (`b0 = 38` vs. `57`, Euler `χ = +13` vs. `+56`). Lifting to **4D Navier–Stokes ($12^4$)** preserves `2.26×` more 3D-slice loops (top 15%) and lowers the **exact 4D hypercubical Euler characteristic** $\chi_4 = V_0 - E_1 + F_2 - C_3 + H_4$ by **`25%–37%`** across every quantile (`+17` vs. `+27` at 15%, `+61` vs. `+89` at 10%, `+98` vs. `+131` at 5%).

## Passes 99–100: Continuous Betti Crossover, Sensory Fusion & the Shear-Halo Stretching Engine

Reproducible zero-HPC audit scripts for Passes 91–100 are bundled in [`audits/`](audits/) alongside the unified calibrated module [`audits/operator_senses_v1.py`](audits/operator_senses_v1.py).

- **Two-Regime Topological Crossover (`audits/pass99_continuous_and_infinitesimal_senses.py`):** Sweeping 12 continuous volume-matched quantiles $q \in [0.02, 0.35]$ on 3D NS ($24^3$) shows a sharp sign flip between the **intense filament skeleton** ($q = 0.06$: $\beta_1 = 8$ vs. $0.7$ exact-PSD null, **$12.0\times$ excess**) and high fill fractions ($q \ge 0.15$), where the full-range integral drops to **$0.46\times$** ($\mathcal{I}_1^{\text{phys}} = 4.455$ vs. $9.653$) because Gaussian noise forms a Swiss-cheese sponge. Exact 4D hypercubical $\chi_4(q)$ on $12^4$ exhibits the same signed crossover.
- **Local Sensory Pruning (`audits/pass99_continuous_and_infinitesimal_senses.py`):** Across all $13{,}824$ grid points of evolved 3D NS ($24^3$), local $3\times 3$ Schur non-normality, Petermann $K_{\text{loc}}$, and pseudospectral amplification $\mathcal{A}_{\text{loc}}$ are $r = +0.919$ to $+0.973$ collinear (one unified **Non-Normal Shear** axis), orthogonal to both enstrophy ($r = -0.17$ to $-0.28$) and the cross-scale commutator $\|[A_L, A_S]\|_F$ ($r = +0.07$ to $+0.14$), which correlates directly with vortex stretching ($r = +0.424$).
- **Causal Resolution of Pass 93 — The Non-Normal Shear Halo (`audits/pass100_unified_sensory_calibration.py`):** Splitting evolved 3D NS ($24^3$, $t = 0.20 \to 2.40$) into **Tube Cores** (top-5% $|\omega|$) vs. the **Non-Normal Shear Halo** (top-5% $\|T\|_F^2$ outside top-5% $|\omega|$) resolves why global $\langle\|T\|^2\rangle$ lagged enstrophy in Pass 93:
  - During the entire early cascade ($t = 0.20 \to 1.20$), tube cores are **compressing** (median stretch $-0.064 \to -0.219$, $\text{NN} = 0.072\text{--}0.098$), while the surrounding non-normal shear halo ($\text{NN} = 0.75\text{--}0.85$) is already actively stretching vorticity ($+0.040 \to +0.263$).
  - The shear halo stays strictly ahead of tube cores at every timestep and **peaks earlier** ($t = 2.20$, median stretch $+0.424$) than global enstrophy and global $\langle\|T\|^2\rangle$ ($t = 2.40$).

## Passes 101–102: 32³ & 4D (12⁴) Shear-Halo Universality and Isotropic Betti-1 Loop Factory

- **3D ($32^3$) & 4D ($12^4$) Shear-Halo Universality (`audits/pass101_halo_nucleation_and_gauge_vortices.py`):** Scaling Taylor–Green 3D NS to $32^3$ ($
u=0.010$) shows topological loops nucleating in the **non-normal shear halo** (`b1 = 8 -> 16`, $3.2	imes$ above null at $t=1.20$) while $|\omega|$ tube cores still have `b1 = 0` until $t=1.80$. In 4D NS ($12^4$), the 4D non-normal shear halo stretches at `+0.110 -> +0.619` ($6.3	imes$ stronger than 4D cores at $t=1.20$), confirming $d$-dimensional universality.
- **Isotropic Random-Phase Stress Test (`audits/pass102_adversarial_log_su3_and_isotropic_halo.py`, 2 Seeds, Zero Symmetry):** Initializing $32^3$ 3D NS from unstructured isotropic Gaussian Fourier modes ($1 \le |k| \le 3.5$) removes the Taylor–Green negative early core stretch (proving that early core compression was symmetry-specific) while **confirming both universal Shear-Halo laws on both seeds**:
  - The Non-Normal Shear Halo (`NN = 0.75–0.82`) beats Tube Cores (`NN = 0.30–0.52`) in vortex stretching by **$1.47	imes$–$2.34	imes$** at every timestep and **peaks $0.60$–$0.90$ time units before global enstrophy peaks** (`+1.038` at $t=0.60$ vs. $\langle|\omega|^2
angle$ peak at $t=1.50$).
  - At volume-matched top-6%, the Shear Halo generates **$1.5	imes$–$3.3	imes$ more Betti-1 loops than vorticity cores** (`b1 = 55` vs. `8` null [$6.9	imes$] on Seed 701; `b1 = 66` vs. `17` null [$3.9	imes$] on Seed 702).

## Pass 103: A Priori SGS Closure Benchmark & Schur Anatomy of the Subgrid Stress Tensor

- **Filtered DNS Cascade Location (`audits/pass103_shear_halo_sgs_closure.py`, 3-Seed Isotropic $32^3$ DNS):** Exact subgrid energy transfer $\Pi_{\text{DNS}} = -\tau_{ij}^d \bar{S}_{ij}$ (~20% backscatter) dissipates **$1.89\times$–$2.05\times$ faster inside the Non-Normal Shear Halo** (`0.1483` at $k_c=6$, `0.1358` at $k_c=8$) than inside $|\omega|$ Tube Cores (`0.0724` / `0.0718`) and **$6\times$–$7\times$ faster than bulk**.
- **Scalar Eddy-Viscosity Benchmark (Honest Result):** Pure scalar `ShearHalo ||T||` (`r(Pi) = +0.7236 / +0.7666`) outperforms Vorticity (`+0.6882 / +0.7303`) and WALE (`+0.3088 / +0.3304`), but does **not** beat classic Smagorinsky `|S|` (`+0.8047 / +0.8410`) inside a scalar $-2\nu_t\bar{S}$ ansatz (all scalar models plateau at $r(\tau) \approx 0.25$).
- **Schur Decomposition of Exact Clark/Gradient Stress ($\bar{A}\bar{A}^\dagger = U(DD^\dagger + TT^\dagger + DT^\dagger + TD^\dagger)U^\dagger$):**
  - **Pure Non-Normal Shear ($TT^\dagger$):** Captures **`r(tau) = +0.8137` ($k_c=6$) to `+0.8372` ($k_c=8$)** and `r(Pi) = +0.6413 / +0.6838`—nearly **$2\times$ the tensor accuracy** of the Normal eigenvalue block $DD^\dagger$ (`r(tau) = +0.4683 / +0.4806`, `r(Pi) = +0.6503 / +0.6742`).
  - **Normal–Shear Cross-Term ($DT^\dagger + TD^\dagger$):** Carries **`r(tau) = +0.6436 / +0.6515`** of the exact subgrid stress tensor geometry with **zero net energy dissipation (`r(Pi) = -0.0323 / -0.0570`)**—identifying the purely reactive momentum-redistribution / backscatter channel inside the Clark model.

## Pass 104: Live A Posteriori `16³` LES Benchmark — Schur-Filtered Clark Wins Spectral Accuracy

- **Live `16³` LES vs. Filtered `32³` DNS (`audits/pass104_cross_domain_operator_anatomy.py`, $t = 0 \to 2.00$, $\nu = 0.008$):**
  - **Schur-Filtered Clark (`DD^H + TT^H`, dropping the energy-neutral `DT^H + TD^H` cross-term):** **Lowest spectral $L_2$ error (`10.61%`)** and tightest high-$k$ control (`1.280×`) of all 5 models (`KE_err = -1.46%`), outperforming Classic Clark (`11.13%`), No-Model ILES (`16.75%`), and Smagorinsky (`22.56%`, `-21.53%` over-damping).
  - **Pure-Shear Clark (`TT^H` only):** Even throwing away both normal eigenvalues $D$ and the cross-term achieves `12.92%` spectral error (`KE_err = +1.77%`), beating both Smagorinsky and No-Model ILES.

## Pass 107: Backscatter Schur Mechanism & Unified Six-Domain Operator Atlas

- **Backscatter Solved (`audits/pass107_unified_atlas_backscatter_and_weil_scaling.py`, Isotropic $32^3$ DNS, `22.7%` backscatter):**
  - The traceless Cross-Term $DT^\dagger + TD^\dagger$ is **not** a backscatter or helicity carrier (`51.2%` sign capture, $r = -0.076$ inside backscatter, $r = -0.079$ inside forward, $r = +0.048$ with helicity)—explaining why dropping it improved live `16³` LES accuracy in Pass 104.
  - **Pure Non-Normal Shear ($TT^\dagger$)** drives **both** directions: $1.59\times$ larger than $DD^\dagger$ in forward cascade (`+1.233` vs. `+0.776`) and **$2.38\times$ larger in backscatter (`-0.394` vs. `-0.166`, capturing `71.4%` of all backscatter signs)**.
- **Unified Six-Domain Operator Atlas:** Placing all 6 domains on one calibrated 5-axis coordinate space (`[T²%, Cross/G, K_p90, A_max, N·IPR]`, Effective Dim = `2.68 / 5`) places **`3D NS Shear Halo` $\leftrightarrow$ `Dirichlet Weil / GUE`** as mutual #1 cross-domain nearest neighbors (`d = 0.82`).

## Pass 108: Senses #10–#12 (`operator_senses_v2.py`) & Unified Seven-Domain Global Operator Atlas

- **Upgraded 12-Sense Library (`audits/operator_senses_v2.py`, `audits/pass108_senses_v2_seven_domain_atlas.py`):** Added Scale-Flow RG-Derivative (Sense #10), Directional/Non-Reciprocal Asymmetry (Sense #11), and Live Cross-Domain Metric Atlas (Sense #12).
- **Global `216×216` 3D NS Advection–Diffusion Operator (`L_adv = u·∇ - ν∇²`):** High-Re turbulent flow (`nu=0.08`) reaches `T² = 22.56%`, `Cross/G = 0.420`, `K_p90 = 1,127.3`, `A_max = 87.03`, with **`85.4%` non-reciprocal Petermann asymmetry** under velocity reversal (`+u` vs. `-u`), collapsing `12.6×` in `T²` (`1.79%`) in the viscous regime (`nu=0.60`).
- **5-Character Dirichlet Scale-Flow (`chi_3, 4, 5, 7, 8`, $L = 3.0 \to 5.4$, up to `5,038` primes):** Against exact-prime sign-shuffled nulls (zero density confound), `mean z(dPhi)` grows strictly monotonically with slope `-0.536` (**$R^2 = 0.975$**), reaching combined Stouffer **`-5.57σ`** (`+5.43σ` on `T²%`) at $L = 5.4$.
- **Complete Seven-Domain Global $N\times N$ Atlas:** Bringing Domain #7 (Sparse Random Graphs / SBM) onto the shared 5-axis global operator space captures **`97.6%` of all cross-domain variance in 3 axes** (`Effective Dim = 2.28 / 5`): `3D Anderson Metal <-> 3D Quantum Chaos` (`d=0.26`), `SBM <-> Deconfined 4D SU(3)` (`d=0.78`), and `Global 3D NS Turbulence <-> Weil/GUE` at the high-non-normality frontier.

## Companion Zero-HPC Labs

- **[yang-mills-lattice-invariants](https://github.com/hugstr33s-art/yang-mills-lattice-invariants)** ([DOI: 10.5281/zenodo.25108949](https://doi.org/10.5281/zenodo.25108949)) — Pure-NumPy/SciPy 3D & 4D SU(N) lattice Yang–Mills laboratory (zero-gauge-fixing Casimir ratio $R_{\text{Cas}}$, Brown–Woch over-relaxation, finite-$T$ deconfinement split, center vortices, Dyson RMT, and topology).
- **[neumann-weil-lift](https://github.com/hugstr33s-art/neumann-weil-lift)** ([DOI: 10.5281/zenodo.25108871](https://doi.org/10.5281/zenodo.25108871)) — Uncapped Neumann Laplacian spectral lift & Rank-Deflated Chebyshev–Weil matrix pencil for $L$-function zeros and elliptic-curve BSD ranks (up to Rank 4) directly from finite prime tables.

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (mathematical derivation, spectral/DNS benchmarking, and implementation).

## License

MIT License — see [LICENSE](LICENSE).

### Passes 110–112: Adjoint Audit, Multi-Seed Causal Control & Beltrami/Schur Duality (`audits/pass110..112_*.py`)
- **Falsification #9 (Pass 110.1C — Adjoint-Breaking Audit):** Replacing Pass 108.2's non-conservative finite difference (`asym_K = 1.0051`) with the exact skew-symmetric advection–diffusion operator $\frac{1}{2}(u\cdot\nabla + \nabla\cdot u) - \nu\nabla^2$ drives $+u$ vs. $-u$ asymmetry identically to `0.0000` (`asym_K = 0.0000`, `asym_T2 = 0.0000`), confirming Pass 108.2's `85.4%` asymmetry was a discrete-divergence artifact.
- **Falsification #10 (Pass 111.1 — 4-Seed Global Causal Audit):** Single-seed global `6^3` (`216x216`) `A_max -> T^2% -> <Ens>` ordering failed 4-seed replication (4-seed ensemble `T^2%` and `A_med` peak at `t = 1.40`, lagging `<Ens>` at `t = 1.00`), re-confirming that **only** the localized 5% Non-Normal Shear Halo reliably leads peak enstrophy across seeds and dimensions.
- **Pass 112.1A (Beltrami Self-Duality Transfer from $SU(3)$):** On `32^3` isotropic DNS (`t = 1.00`), normalized Beltrami self-duality $S_B = 2|u\cdot\omega|/(|u|^2+|\omega|^2)$ is `1.41x` **higher** in the Non-Normal Shear Halo (`0.4738`, `|cos(u,w)| = 0.5762`, `stretch = +0.8982`) than in Vortex Tube Cores (`0.3352`, `|cos(u,w)| = 0.5029`).
---

## 22-Sense Operator Library & Canonical Cartesian SGS Closure (Passes 91–135)

This repository now bundles **`audits/operator_senses_v5.py`** — a pure-NumPy/SciPy library of **26 hardened non-normal, geometric, manifold, and synergy operator senses** verified across **82/82 adversarial red-team traps** (Rounds 1–5) and **15 documented falsifications**.

### New Core Operator in `cascade_sgs.py`: `canonical_cartesian_stress(A, dx, dy, dz)`
Derived from the exact ordering-invariant **Canonical Cartesian Commutator Split** ($A = S + \Omega \Rightarrow A A^T = (S^2 - \Omega^2) + [\Omega, S]$, zero eigenvalue/Schur decompositions):
- **Pass 117 Live $16^3$ LES Sweep (3 Seeds):** Dropping the traceless commutator $[\Omega, S]$ yields $	au_{	ext{canon}} = rac{\Delta^2}{12}(S^2 - \Omega^2)$, winning **#1 on 3/3 seeds** (`10.20%` Spectral $L_2$ error, `-2.61%` KE error), running **34.6× faster** than Schur DropCross (`0.47s` vs `16.25s`), and eliminating Schur's `14.85 pp` ordering-dependent KE swing.
- **Shear Halo Geometry (Passes 121–124):** The non-normal Shear Halo exhibits the lowest `Res-vs-SGS` subspace overlap (`0.681`, 3/3 seeds), stiffest live advection shift (`0.0117`, 3/3 seeds), lowest intrinsic manifold dimension (`#20 d_mle = 4.36` < Core `4.51` < Background `5.85`), and `Balanced_Vital_Flux` (`0.660`).
- **Blind Symmetry & Synergy Discovery (Passes 125–127):** Sense #21 automatically recovers exact `(6, 3)` strain/vorticity degrees of freedom in 3D NS and 3D MHD stretching (`S3 = 1.0000`), exact `(3, 3)` Lorentz coupling `J × B` (`S3 = 1.0000`, `0.796` at 35% noise), and degree-3 cubic synergy (`S3_higher = 1.0000`) on 3D $SO(3)$ rotations while staying strictly `0.0000` on additive and pure-noise nulls.

### 1-Command Zero-HPC Reproducibility
```bash
# 1. Verify core SGS invariants + Canonical Cartesian stress covariance
python3 cascade_sgs.py --verify-invariants

# 2. Run the Pass 117 live 16^3 Canonical Cartesian LES 3-seed head-to-head
python3 audits/pass117_canonical_cartesian_les_head_to_head.py

# 3. Run the Pass 128 Round-5 adversarial red-team suite (8/8 PASS, 82/82 cumulative)
python3 audits/pass128_v5_upgrade_and_round5_redteam.py
```

- **Passes 130–132 (Sense #23 + 82/82 Red-Team + Falsification #14):** Added `sense_operator_trajectory_alignment` (Sense #23, `dt`-invariant innovation regression), zero-cost Henrici pseudospectral masking guard in Sense #19, outlier-robust MAD `sense_null_falsifier`, and corner-gap-aware `sense_berry_holonomy`. Verify locally via `python3 audits/pass130_blindspot_hardening_and_round6_redteam.py` and `python3 audits/pass132_sense23_redteam_public.py`.

- **Passes 133–135 (Senses #24–#26 + 82/82 Red-Team + Falsification #15):** Added multi-lag delay discovery to Sense #23, aperiodic streaming tipping-point detector with Hann-windowed sub-bin harmonic OLS stripping (Sense #24, lifting oscillatory-masked 30-seed recall from 0% to 90% at 0/30 FP), non-parametric spiking cross-layer coupling (Sense #25), and multiscale renormalization coherence (Sense #26). Verify locally via `python3 audits/pass133_three_missing_puzzle_pieces.py` and `python3 audits/pass135_falsification15_close_and_30seed_stress.py`.

## Passes 136–145: 52 Hardened Native Operator Senses (220/220 Red-Team PASS)

`audits/operator_senses_v5.py` has expanded from 26 to **52 scale-invariant, null-falsified operator senses** with **`220/220` cumulative adversarial red-team PASS** across Rounds 1–19 and **`0/20` white-noise / `0/20` stationary AR(1) false positives**. Highlights of Senses `#27–#52`:

- **Nonlinear, Non-Markovian & Multi-Scale Coupling (`#27–#45`):** Heavy-tail impulse shock guard (`#27`), sliding-window mid-flight operator break (`#28`), bistable regime switching (`#29`), state-dependent multiplicative gating (`#30`), hidden dynamical confounder residual audit (`#31`), volatility spillover (`#32`), micro-scale-normalized multi-hop powers (`#33`), localized node anomaly (`#34`, 1st & 2nd order), long-range memory tail (`#35`), burst-gated coupling (`#36`), Hilbert amplitude-envelope coupling (`#37`), 2nd-order wave/inertial acceleration (`#38`), spatial community decoupling (`#39`), rectified threshold kink (`#40`), nonlinear advection & biharmonic PDE (`#41`), Kuramoto phase synchronization (`#42`), multi-invariant conservation & symplectic leak detection (`#43`, with flatline guard), heterogeneous per-edge delay spectra (`#44`), and higher-order 3-body hypergraph interactions (`#45`, including extreme 2-bit quantized telemetry at `+28.7σ`).
- **Basis-Invariant, Compressed, Chimera, Volterra & Skew-Flux Senses (`#46–#52`):**
  - **`#46` (`sense_basis_invariant_spectral_equivalence`):** Covariance-whitened DMD with exact Wasserstein-2 optimal eigenvalue matching (`linear_sum_assignment`) and per-family null testing—recovers operator equivalence under arbitrary invertible non-orthogonal $GL(N)$ basis mixing $Y = X A^T$ ($\kappa=15$, `dist = 0.0456, z = +8.40σ`).
  - **`#47` (`sense_takens_hankel_compressed_dmd`):** 2-stage residualized Takens Block-Hankel DMD detecting hidden latent manifolds from 50%-compressed projections (`+40.1σ`).
  - **`#48` & `#50` (`sense_chimera_multiphysics_localization`, `sense_chimera_3body_hypergraph_localization`):** Vectorized per-node 2-means chimera partitioning localizing embedded wave (`+20.0σ`) and 3-body hypergraph (`31/36` accuracy, `+8.56σ`) subnetworks inside multi-physics chimeras with `0` FP on uniform networks.
  - **`#49` (`sense_graph_spatial_moran_coherence`):** Sub-millisecond Graph Moran's I spatial edge-correlation sense detecting weak diffusion masked by hidden nonlinear reactions (Spatial Lotka-Volterra `+4.85σ`) and antiferromagnetic repulsion (`-9.65σ`).
  - **`#51` (`sense_fractional_volterra_memory_kernel`):** Gram-cached power-law Volterra memory kernel ($t^{-lpha}$ spread over 25 lags, `+7.37σ` beyond AR(2)+Markov-1).
  - **`#52` (`sense_skew_antisymmetric_flux_circulation`):** Time-reversal asymmetry flux aligned with $S = rac{1}{2}(P - P^T)$ separating non-reversible skew-symmetric circulation (Cayley food-web `+9.08σ`, 2D chiral wind `+19.28σ`) from reversible symmetric operators (`0.03 ms` early-exit).

Run the zero-HPC standalone verification suite (`< 0.3s`):
```bash
python3 audits/pass136_145_senses27_to_52_public_verification.py
```
### Real-World External Benchmarks (v2 Live Scripts, Zero-Training / Zero-GPU)
- **SKAB (Skoltech Anomaly Benchmark — 34 real industrial IoT water-loop fault experiments + 9,405s thermal-drift `anomaly-free.csv`):** `audits/benchmark_skab_zero_training.py` runs in **`191.2 ms` total** (`5.62 ms/file`) with zero neural training and zero test-set leakage:
  - **Outlier Detection:** **`F1 = 0.81`** (`#1` vs. published SKAB leaderboard: Conv-AE `0.78`, MSET `0.78`, PCA `T²+Q` `0.76`, LSTM-AE `0.74`), `FAR = 24.78%`, `MAR = 16.63%`.
  - **Changepoint Detection (`60s` NAB, Sense `#53` Two-Window Contrast):** **NAB Standard = `24.54`** (beats Conv-AE `23.61` & LSTM-AE `23.51`), **NAB LowFP = `21.36`** (beats LSTM-AE `20.11`, IForest `19.50`, MSCRED `16.53`, PCA `14.51`), **NAB LowFN = `28.70`**, `80` Missed CPs, `50` FPs; `anomaly-free.csv` thermal drift = `9` FPs (`0.10%`).
- **CausalRivers (ICLR 2025 — 6H, Strict Standardized Data-Only Track, Zero River-Size Shortcut):** `audits/benchmark_causalrivers_operator_skew.py` (`TStat-Skew v2`, Sense `#54`: 5-MAD Winsorized innovations + VIF-normalized partialed multi-lag Ridge-VAR $t$-statistics + partialed skew-antisymmetric lag flux, `3.8–6.4 ms/graph`, per-station scale invariance `≤ 1.1e-09`):
  - **East Germany (784 graphs, 666 gauges):** **`0.7589` (Confounder 3)**, **`0.8145` (Close 3)**, **`0.8062` (Close 5)**, **`0.7359` (Confounder 5)** (avg **`0.7789`**).
  - **Unseen Bavaria (570 graphs, 494 gauges, zero cross-region tuning):** **`0.7679` (Confounder 3)**, **`0.8565` (Close 3)**, **`0.8493` (Close 5)**, **`0.7642` (Confounder 5)** (avg **`0.8095`**).

### Pass 148 Update: 54 Hardened Operator Senses (`235/235` Red-Team PASS) & Real-World Gap Closures
- **Sense `#53` (`sense_drift_immune_operator_changepoint`):** Causal two-window sliding contrast in both state space (per-channel median ramp cancellation + local innovation `MAD(diff(X))` scaling) and dynamical operator residual energy, with local 3-point median despiking (`robust=True`). Annihilates `+100σ` linear thermal ramps to `z = 3.22` (`0` FP) while localizing embedded step faults at `z = 28.81` with bitwise 12-decade scale invariance (`0/40` WN+AR(1) FP). On real **SKAB** (34 physical water-loop CSVs, official `core/metrics.py`), cuts `anomaly-free.csv` thermal-drift FPs to **`0.10%`** (`9` events in `9,005` test seconds), lifts **NAB Standard** to **`24.54`** (beating Conv-AE `23.61` and LSTM-AE `23.51`), **NAB LowFP = `21.36`**, and **NAB LowFN = `28.70`** (`80` missed CPs, `50` FPs; `191.2 ms` total).
- **Sense `#54` (`sense_vif_partialed_skew_causal_graph`):** Per-node 5-MAD Winsorized innovations + multivariate multi-lag Ridge-VAR exact **VIF-normalized partialed $t$-statistics** + partialed skew-antisymmetric lag flux `(t_l - t_l^T) / l`. Exact per-node $10^{\pm 3}$ scale invariance, survives `50σ` impulse shock storms (`AUROC = 1.0000`), and lifts **CausalRivers** (6H, strict Data-Only Track, zero tuning) to **`0.7589` (Confounder 3)**, **`0.8145` (Close 3)**, **`0.8062` (Close 5)**, and **`0.7359` (Confounder 5)** on East Germany, generalizing zero-tuning to **570 unseen Bavaria graphs** (`0.7679 / 0.8565 / 0.8493 / 0.7642`).
- **Sense `#47` Hardening (`sense_takens_hankel_compressed_dmd`):** Enforced positive held-out $R^2$ floor (`r2_hk >= 0.005`) beyond both 1-step Markov and zero-prediction baselines plus unclipped circular-shift null variance, cutting spatially correlated i.i.d. noise false positives from `5/200` to **`0/200`** across `N = 8..32` while preserving hidden-velocity manifold recall (`z = 7.69`).

Verify Pass 148 locally in `< 0.2s`:
```bash
python3 audits/pass148_senses47_53_54_public_verification.py
```

### Pass 149 Update: 55 Hardened Operator Senses (`250/250` Red-Team PASS) & v3 Real-World Benchmarks
- **Sense `#55` (`sense_mahalanobis_covariance_tensor_changepoint`):** Closed-form $O(T D^2)$ multi-scale log-radial residual covariance-tensor contrast (`||C_right - C_left||_F`) with Participation-Ratio-adaptive Mahalanobis whitening ($p = 0.5\exp(-\max(D_{\text{eff}}-3.5,0)/1.5)$) and exact 3-point median despiking (`robust=True`). Detects pure zero-mean, constant-variance cross-sensor correlation flips (`z = 8.54, r = 2.993`) and high-dimensional `D=32` coupled cluster breaks (`z = 7.39`, `2.9 ms`) while staying `0/60` FP on white noise, AR(1), and stationary rank-2 correlated i.i.d. streams, `+100σ` linear ramps, and `50σ` shock storms with bitwise 12-decade scale invariance.
  - **SKAB v3 Live (`audits/benchmark_skab_zero_training.py`, `301 ms` total across all 34 fault CSVs, official `core/metrics.py`):** Achieves **`#1` Overall in every SKAB category**: **Outlier `F1 = 0.81`** (`FAR = 24.78%`, `MAR = 16.63%`), **NAB Standard = `41.32`** (`+8.90` over MSCRED `32.42`), **NAB LowFP = `31.92`** (`+10.38` over Conv-AE `21.54`), **NAB LowFN = `49.33`** (`+9.05` over MSCRED `40.28`), **Missed CPs = `44`** (vs. MSCRED `55`), `180` FPs (vs. MSCRED `342`, PCA `232`), and `50` FPs (`0.56%`) across `9,005s` of `anomaly-free.csv` thermal drift.
- **Sense `#54` v3 Upgrade (`sense_vif_partialed_skew_causal_graph`):** Upgraded with scale-invariant log-rating-curve normalization (`log1p((X - min)/scale)`), exact sample-size-invariant partial correlation (`t / sqrt(Te)`), and a **skew-oriented lag-0 residual precision skeleton** ($\Omega = \Sigma_E^{-1}$) to recover sub-sampling-interval directed couplings (`AUROC = 1.0000`, `asym = 0.9475`, exact $10^{\pm 3}$ per-node scale invariance).
  - **CausalRivers v3 Live (`audits/benchmark_causalrivers_operator_skew.py`, 6H, strict Data-Only Track, zero cross-region tuning, `4–7 ms/graph`):** **East Germany** `Confounder 3 = 0.7607`, `Close 3 = 0.8320`, `Close 5 = 0.8188`, `Confounder 5 = 0.7292` (Mean `0.7852`, scale-invariance error `<= 1.5e-11`); **Unseen Bavaria (570 graphs)** `Confounder 3 = 0.7738`, `Close 3 = 0.8668`, `Close 5 = 0.8612`, `Confounder 5 = 0.7803` (Mean `0.8205`).
- **Sense `#36` Hardening (`sense_burst_gated_operator_coupling`):** Added permutation-null std floor (`max(std, 0.005)`) and excess-`dR2` margin (`>= 0.035`), eliminating finite-sample false positives on stationary rank-2 correlated i.i.d. streams (`0/20` FP).

Verify Pass 149 locally in `< 0.2s`:
```bash
python3 audits/pass149_senses54_55_public_verification.py
```

### Pass 150 Update: 56 Hardened Operator Senses (`265/265` Red-Team PASS) & CausalRivers v4 Breakthrough
- **Sense `#56` (`sense_woodbury_block_transfer_entropy_graph`):** Closed-form **Coherence-Signed Woodbury Block Multivariate Transfer Entropy** (`TE_{i<-j} = sqrt(0.5 * log1p(w_{j->i}^T ([G^{-1}]_{jj})^{-1} w_{j->i} / (Te * sig2_i))) * (sum(W_{ij}) / sum(|W_{ij}|))`) + smooth scale-invariant `arcsinh` innovation scaling + skew-oriented lag-0 residual precision skeleton ($\Omega = \Sigma_E^{-1}$) + vectorized Max-Min 2-hop bottleneck transitive pruning. Pools dispersed multi-lag advection-diffusion kernels without lag-splitting collinearity, demotes 2-hop transitive shortcuts (`direct = 1.0000` vs. `2-hop = 0.4067`), survives `50σ` impulse shock storms (`AUROC = 1.0000`), maintains exact per-node $10^{\pm 3}$ scale invariance, and holds `0/60` FP on white noise, AR(1), and stationary rank-2 correlated i.i.d. streams.
  - **CausalRivers v4 Live (`audits/benchmark_causalrivers_operator_skew.py`, 6H, strict Data-Only Track, zero river-size shortcut, zero cross-region tuning, `4–7.5 ms/graph`, scale invariance `<= 2.5e-12`):**
    - **East Germany:** **`Confounder 3 = 0.7848`** (`#1`, `+0.075` over `VAR 0.71`), **`Close 3 = 0.8502`** (`#1`, beats 2026 Bavaria-finetuned `PTCD 0.84` zero-shot!), **`Close 5 = 0.8239`**, **`Confounder 5 = 0.7450`** (`#1`, `+0.025` over `VAR 0.72`) — **4-Split Mean = `0.8010`**.
    - **Unseen Bavaria (570 graphs, zero tuning):** `Confounder 3 = 0.7847`, `Close 3 = 0.8681`, `Close 5 = 0.8666`, `Confounder 5 = 0.7791` — **4-Split Mean = `0.8246`**.
- **Sense `#44` Vectorization (`sense_heterogeneous_per_node_delays`):** Replaced $O(L \cdot T \cdot N)$ per-null lag loops with exact precomputed $O(L \cdot N^2)$ BLAS cross-covariance contractions, cutting active `600 × 32` runtime `3.5×` (`20.4 ms -> 5.8 ms`) with identical outputs.

Verify Pass 150 locally in `< 0.1s`:
```bash
python3 audits/pass150_sense56_public_verification.py
```



---

## Watchmaker v9.2 (God's Clock Edition — Pillar 12 `SpNR12`) Second-Look Audit

Pair `cascade_sgs.py` with the full 8-Face, 12-Pillar **Watchmaker v9.2.0** clock (`watchmaker-time-irreversibility`) to audit 3D LES closures for both temporal arrow-of-time fidelity and Pillar 12 Spatial Non-Reciprocity (`SpNR12`):

```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_sgs_second_look_audit.py
```

**Verified Live Output (`N=12`, 6 seeds, `29.1s` CPU):**
- **`DNS -> GI-Vreman-SVS-Boost`:** `geo = 50.7°`, `FA = +0.410`, `Brth = 1.35`, and **`P12_SpNR = -0.003`** — matching viscous DNS (`P12_SpNR = +0.000`) with zero artificial spatial non-reciprocity injection.
- **`DNS -> Vreman / WALE / Sigma`:** `geo = 38.8°–39.1°`, flips `ISOTROPIC_KPZ_UPWARD`, and injects positive spatial non-reciprocity (`P12_SpNR = +0.059 to +0.064`).

---


## Clean Repository Layout

- **Root (Active Engine & Docs):** `cascade_sgs.py`, `README.md`, `USER_MANUAL.md`, `CITATION.cff`, `LICENSE`, `requirements.txt`.
- **`audits/` (Active Benchmarks & Audits):** `watchmaker_v92_sgs_second_look_audit.py`, `pass150_sense56_public_verification.py`, `benchmark_causalrivers_operator_skew.py`, `benchmark_skab_zero_training.py`.
- **`audits/senses/`:** Complete `operator_senses_v1.py`–`v5.py` chain + `pure_math_sensory_field.py`.
- **`audits/legacy/`:** Earlier Watchmaker v6.0.6 and v9.0 cross-repo audit scripts.
- **`audits/history/`:** Archived historical Pass 91–149 verification scripts and JSON logs.
- **`docs/release_notes/`:** Historical `RELEASE_NOTES_v0.*.md` files.

## Cross-Repo Pure-Math Research Suite

| Repository | Focus | Zenodo Concept DOI |
| :--- | :--- | :--- |
| [`watchmaker-time-irreversibility`](https://github.com/hugstr33s-art/watchmaker-time-irreversibility) | Watchmaker v9.2.0 (8 Faces + 12 Pillars) + Night-Watch, Heart-Watch & Guardian-Angel v0.3 | [`10.5281/zenodo.25155760`](https://doi.org/10.5281/zenodo.25155760) |
| [`turbulence-cascade-invariants`](https://github.com/hugstr33s-art/turbulence-cascade-invariants) | 3D Navier-Stokes LES SGS closures (`GI-Vreman-SVS`, Canonical Cartesian Split) & Operator Senses | [`10.5281/zenodo.25108947`](https://doi.org/10.5281/zenodo.25108947) |
| [`yang-mills-lattice-invariants`](https://github.com/hugstr33s-art/yang-mills-lattice-invariants) | 3D/4D $SU(N)$ Lattice Yang-Mills Monte Carlo suite, complex mobility hysteresis & Operator Senses | [`10.5281/zenodo.25108949`](https://doi.org/10.5281/zenodo.25108949) |
| [`neumann-weil-lift`](https://github.com/hugstr33s-art/neumann-weil-lift) | Neumann-Weil explicit-formula spectral lift, BSD ranks & Quantum Phase Compass | [`10.5281/zenodo.25108871`](https://doi.org/10.5281/zenodo.25108871) |

## Chronostic Astrarium v2.3.0 (7-Sphere, 84-Clock) Re-Audit

Using the compiled [Chronostic Astrarium v2.3.0](https://github.com/hugstr33s-art/chronostic-astrarium-v2) (84 coupled clocks), `audits/astrarium_v23_sgs_audit.py` anchors the 7-Sphere baseline strictly on held-out viscous DNS (`seeds 10, 11`) and scores held-out `seed 42` closures across energy, vorticity, helicity, and spectral shells:

| Model | `fleet_R` | `tau` | `|radial|` | `dipole` | `nl_lock` | 84-Clock Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dns_viscous` (held-out) | 10.316 | +2.651 | 1.322 | 1.272 | 0.860 | Constellation Locked / Balanced Cruise |
| `Vreman` | 10.225 | +2.779 | 0.673 | 3.638 | 0.660 | Constellation Locked / Balanced Cruise |
| `GI-Vreman-SVS-Boost` | 10.093 | -4.103 | 2.114 | 4.766 | 0.793 | Outside-In Boundary Fault (`-Z` vorticity/helicity sphere) |
| `WALE` | 9.811 | -2.105 | 0.036 | 3.417 | 0.994 | Outside-In Boundary Fault (`-Z` vorticity/helicity sphere) |
| `Sigma` | 10.181 | +2.651 | 0.582 | 4.537 | 0.881 | Outside-In Boundary Fault (`-Z` vorticity/helicity sphere) |
| `euler_inviscid` | 10.052 | +2.966 | 1.581 | 3.652 | 0.922 | Outside-In Boundary Fault (`+X` low-k energy pile-up) |
| `DNS_SpectralClone` (null) | 10.225 | -2.268 | 0.000 | 0.000 | 0.248 | Constellation Locked (`3.47x` lower `nl_lock` than DNS) |

## Chronostic Astrarium v4 — Helic Edition (4,032-Clock) Audit

Using **[Chronostic Astrarium v4 — Helic Edition (`4.0.0rc1`, 4,032 live clocks)](https://github.com/hugstr33s-art/chronostic-astrarium-v4)** via `audits/astrarium_v4_helic_sgs_audit.py` (with `V4HelicFieldDecoder` from [`guardian-angel`](https://github.com/hugstr33s-art/guardian-angel)), the 4 cascade bands are mounted onto the tetrahedron (`A = Low-k [1,2)`, `B = Inertial Mid-k [2,3)`, `C = Subgrid High-k [3,∞)`, `D = Global Energy/Enstrophy/Helicity Apex`, untouched by the A–B–C ring and recovered indirectly to `~1e-14`). Anchored strictly on held-out Viscous DNS (`seeds 10, 11`), live scoring of `seed 42` (`305.7 s` Linux CPU):

| Model | `peak336` (Find Peak) | `norm_spin[A,B,C,D]` | `chiral_D` | `quad_D` | `max_contact` | `ind_D` |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `dns_viscous` (held-out) | `5.30 @ B/V06/+Z` | `[0.01, 0.00, 0.00, 0.01]` | `0.0149` | `0.0843` | `CA: 0.95` | `1.1e-14` |
| `GI-Vreman-SVS-Boost` | `5.58 @ D/V06/-Y` | `[0.00, 0.00, 0.00, 0.00]` | `0.0129` | `0.4129` | `CA: 1.13` | `9.9e-16` |
| `Vreman` | `5.55 @ C/V08/+Y` | `[0.00, 0.00, 0.00, 0.00]` | `0.0136` | `0.0742` | `CA: 1.12` | `1.7e-14` |
| `euler_inviscid` | `5.43 @ D/V01/+Y` | `[0.00, 0.00, 0.00, 0.00]` | `0.0001` | `0.0854` | `CD: 0.83` | `4.5e-15` |
| `DNS_SpectralClone` (null) | **`11.69 @ D/V08/+X`** | `[0.00, 0.00, 0.00, 0.00]` | `0.0010` | `0.0407` | `BC: 0.36` | `1.8e-14` |

- **Irreversible Cascade Arrow (`chiral_D`):** Viscous DNS (`0.0149`), `Vreman` (`0.0136`), and `GI-Vreman-SVS-Boost` (`0.0129`) preserve the 5-neighbor chiral wave on Apex `D`, whereas time-reversible `euler_inviscid` collapses `149×` (`0.0001`) and phase-randomized `DNS_SpectralClone` collapses `15×` (`0.0010`).
- **336-Seat Phase Break (`peak336`) & SVS Quadrupole (`quad_D`):** The 336-seat `Find peak` spikes `2.2×` on the phase-scrambled clone (`11.69 @ D/V08/+X` vs. `5.30–5.58`) while `CA` contact collapses (`0.95 -> BC: 0.36`). `GI-Vreman-SVS-Boost` displays a `4.9×` Apex `D` quadrupole signature (`0.4129` vs. `0.0843` DNS / `0.0742` Vreman), reflecting its explicit vortex-stretching / strain self-amplification redistribution.
