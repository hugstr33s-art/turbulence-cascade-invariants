# Turbulence Cascade Invariants — Complete User's Manual (v0.2.1)

**Authors:** Christopher Daniel Kelley & Soren  
**Repository:** `https://github.com/hugstr33s-art/turbulence-cascade-invariants`  
**Zenodo DOI:** `10.5281/zenodo.25108947`  
**Dependencies:** Python 3.9+, `numpy`, `scipy` (100% CPU-only)

---

# Part I — Human User's Manual

## 1. Quick Start & Verification
```bash
git clone https://github.com/hugstr33s-art/turbulence-cascade-invariants.git
cd turbulence-cascade-invariants
pip install -r requirements.txt

# 1. Verify exact Galilean / rotation / scaling invariants on cascade_sgs.py
python3 cascade_sgs.py --verify

# 2. Run the blind multi-seed 3D LES head-to-head audit
python3 cascade_sgs.py --audit
```

## 2. Core Components & When to Use Them
- **`cascade_sgs.py`:** Standalone 3D pseudo-spectral SGS closure library implementing:
  - `canonical_cartesian_stress(A, dx, dy, dz)`: Canonical Cartesian Split $\tau = \frac{\Delta^2}{12}(S^2 - \Omega^2)$ (swept 3/3 seeds #1 in Pass 117, `Spec L2 = 10.20%`, `34.6×` faster than Schur).
  - `gi_vreman_svs_boost(A, dx, dy, dz)` and `gi_vreman_svs(A, dx, dy, dz)`: Gauge-invariant Vreman + Shear-Vortex-Stretching closures.
  - Standard baselines: `nut_vreman`, `nut_wale`, `nut_sigma`, and `sgs_force_hat(..., model_name=...)`.
- **`audits/operator_senses_v5.py`:** 22 quadruple-hardened pure-math operator senses (including Non-Normal Shear Halo `#20 d_mle`, `Balanced_Vital_Flux`, and Sense `#21` adaptive Lie-algebra SVD discovering exact `(6, 3)` strain/vorticity dimensions out of 9D at `S3 = 1.0000`).
- **`audits/watchmaker_v606_sgs_temporal_audit.py`:** Optional cross-repo temporal arrow-of-time fidelity audit pairing `cascade_sgs.py` with **Watchmaker v6.0.6** (`watchmaker-time-irreversibility`).

## 3. Running the Temporal Arrow-of-Time Fidelity Audit (with Watchmaker v6.0.6)
Spatial energy spectra alone cannot tell whether an SGS closure preserves the **time-irreversibility arrow** of 3D DNS. Clone `watchmaker-time-irreversibility` alongside this repo and run:
```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v606_sgs_temporal_audit.py
```
**What to look for:**
- Classical eddy-viscosity closures (`Vreman`, `WALE`, `Sigma`) can over-damp high-$k$ shells so strongly that they flip Watchmaker's Phase Compass out of `DRIVEN-DISSIPATIVE VORTICAL TURBULENCE` into `EDGE OF CHAOS`.
- Compare `arcsinh_shift` (calm bulk arrow distance from DNS) against `l4_shift` (hypersensitive dormant-gear breakout microscope) to catch non-Abelian holonomy (`G27D`) or commutator-current (`G27E`) breakouts injected by a closure.

---

# Part II — AI & Autonomous Agent Manual

## 4. Programmatic Contract (`cascade_sgs.py`)
- **`make_grid(N: int, Lx=2π, Ly=2π, Lz=2π)`** $\to$ `(KX, KY, KZ, K2, K2s, de)` (half-complex `rfftn` grid with 2/3 dealiasing mask `de`).
- **`sgs_force_hat(uh, model_name, KX, KY, KZ, K2, K2s, de, N, Ds)`**:
  - `uh`: complex128 array of shape `(3, N, N, N//2 + 1)` (velocity in `rfftn` Fourier space).
  - `Ds`: 3-tuple `(dx, dy, dz)` grid spacings.
  - Valid `model_name` strings: `"GI-Vreman-SVS-Boost"`, `"GI-Vreman-SVS"`, `"Vreman"`, `"WALE"`, `"Sigma"`, `"Dynamic-Smag"`.
- **`canonical_cartesian_stress(A, dx, dy, dz)`**:
  - `A`: velocity-gradient tensor `(3, 3, N, N, N)` where `A[i, j] = du_i / dx_j`. Returns `(3, 3, N, N, N)` symmetric traceless stress tensor $\tau_{ij}$.

## 5. Hard Guardrails for AI Agents
1. **Always use `rfftn` / `irfftn` (`s=(N, N, N)`):** `make_grid` returns half-complex `kz = rfftfreq(N)`. Passing full `fftn` arrays into `sgs_force_hat` will raise a shape mismatch.
2. **Watch for Inviscid Euler Transients:** When testing zero-viscosity (`nu = 0`) truncated Euler from a low-$k$ initial condition under RK2/RK4, expect a nonzero forward arrow of time (`d ~ -3.3` in Watchmaker) during the UV-equipartition thermalization transient—do not misinterpret that transient as an SGS bug.
3. **Never Evaluate Watchmaker Gears Individually:** When auditing SGS trajectories with Watchmaker v6.0.6, always pass the full shell-energy/enstrophy trajectory `(T, 4)` through the whole clock (`watchmaker_v60_core_audit` and `whole_clock_state_distance(..., base_recordings=...)`). Treat `l4_shift >> arcsinh_shift` as a diagnostic clue to inspect which symmetry sector (`G27D`/`G27E`) woke up, not automatically as noise.

---

## Watchmaker v9.0 ("God's Clock Edition") Second-Look Audit

Run the upgraded v9.0 second-look SGS audit (8 Faces + 11 Pure-Math Pillars + Face 8 Algebraic Reference Manifold from viscous DNS):

```bash
PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v90_sgs_second_look_audit.py
```

**Verified Second-Look Findings (`N=12`, 6 seeds):**
- **Pillar 9 Resonant 3-Wave Bispectrum:** `dns_viscous` measures `-0.334`; `GI-Vreman-SVS-Boost` stays closest (`-0.408`), whereas classical eddy-viscosity closures (`Vreman`, `WALE`, `Sigma`) over-damp 3-wave coupling by ~2.5× (`-0.849 / -0.826 / -0.833`) and flip Pillar 8 `Iso-KPZ` strongly upward (`+0.258 to +0.276` vs. DNS `-0.170`).
- **Face 8 Unified Core Compass (`DNS -> Closure`):** `GI-Vreman-SVS-Boost` surfaces `SLOWING_DOWN/DILATED | 3BODY_WIRING_CHANGED | SINGLE_GEAR_SPIKE(G27D_NonAbelianHolonomy) | RESONANT_3WAVE`, capturing its active backscatter/vortex-stretching dynamics cleanly.

---

## Watchmaker v9.2 (Pillar 12 `SpNR12`) Second-Look Audit

```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_sgs_second_look_audit.py
```

- **Verified Live (`N=12`, 6 seeds):** `GI-Vreman-SVS-Boost` matches viscous DNS on Pillar 12 Spatial Non-Reciprocity (`P12_SpNR = -0.003` vs. DNS `+0.000`; `geo = 50.7°`, `FA = +0.410`, `Brth = 1.35`), whereas `Vreman / WALE / Sigma` drift to `P12_SpNR = +0.059 to +0.064` with `ISOTROPIC_KPZ_UPWARD`.
