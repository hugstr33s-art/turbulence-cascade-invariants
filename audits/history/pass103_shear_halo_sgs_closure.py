#!/usr/bin/env python3
"""
Pass 103: A Priori Subgrid-Scale (SGS) Turbulence Closure Benchmark —
Does the Non-Normal Shear Halo (||T||_F) Beat Smagorinsky, WALE, and Vorticity
on Filtered Isotropic 32^3 3D Navier-Stokes DNS?

Tests 3 independent isotropic random-phase DNS seeds at two Gaussian filter widths
(Delta corresponding to k_c = 6 and k_c = 8), evaluating:
  1. Eddy-viscosity energy transfer correlation r(Pi_mod, Pi_DNS)
  2. Deviatoric tensor correlation r(tau_mod, tau_DNS)
  3. Conditional accuracy inside Tube Cores vs. Non-Normal Shear Halos
  4. Normal (D) vs. Non-Normal (T) decomposition of the Clark/Gradient stress tensor!

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import os
import time
import numpy as np
from scipy.linalg import schur
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
t0_global = time.perf_counter()

N = 32
nu = 0.010
dt = 0.005
k1d = np.fft.fftfreq(N, d=1.0 / N)
kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
k2 = kx**2 + ky**2 + kz**2
kmag = np.sqrt(k2)
k2_safe = np.where(k2 == 0, 1.0, k2)
dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
K_vec = [kx, ky, kz]

def project3(uh_in):
    kdu = kx * uh_in[0] + ky * uh_in[1] + kz * uh_in[2]
    uh_in[0] -= kx * kdu / k2_safe
    uh_in[1] -= ky * kdu / k2_safe
    uh_in[2] -= kz * kdu / k2_safe
    uh_in[:, 0, 0, 0] = 0.0
    return uh_in

def rhs3(uh_in):
    uh_d = uh_in * dealias
    ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(3)])
    wx = np.fft.ifftn(1j * (ky * uh_d[2] - kz * uh_d[1])).real
    wy = np.fft.ifftn(1j * (kz * uh_d[0] - kx * uh_d[2])).real
    wz = np.fft.ifftn(1j * (kx * uh_d[1] - ky * uh_d[0])).real
    nlh = np.array([
        np.fft.fftn(ur[1] * wz - ur[2] * wy),
        np.fft.fftn(ur[2] * wx - ur[0] * wz),
        np.fft.fftn(ur[0] * wy - ur[1] * wx)
    ]) * dealias
    return project3(nlh) - nu * k2 * uh_in

def evolve_isotropic_dns(seed, n_steps=280):
    r = np.random.default_rng(seed)
    u0 = r.normal(size=(3, N, N, N))
    uh = np.array([np.fft.fftn(u0[i]) for i in range(3)])
    uh *= ((kmag >= 1.0) & (kmag <= 3.5))
    uh = project3(uh)
    ur = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    uh /= max(np.sqrt(np.mean(np.sum(ur ** 2, axis=0))), 1e-12)
    for _ in range(n_steps):
        k1 = rhs3(uh)
        k2_r = rhs3(uh + 0.5 * dt * k1)
        k3 = rhs3(uh + 0.5 * dt * k2_r)
        k4 = rhs3(uh + dt * k3)
        uh = project3(uh + (dt / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))
    u_dns = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    return u_dns, uh

def gaussian_filter_field(f_real, kc):
    """Smooth Gaussian LES filter G(k) = exp(-k^2 / (2 * kc^2)) (standard in a priori LES tests)."""
    G = np.exp(-k2 / (2.0 * kc ** 2))
    return np.fft.ifftn(np.fft.fftn(f_real) * G).real

def deviatoric(M):
    """Traceless part of (pts, 3, 3) symmetric tensor."""
    tr = np.trace(M, axis1=1, axis2=2)[:, None, None] / 3.0
    return M - tr * np.eye(3)[None, :, :]

def evaluate_sgs_models(u_dns, kc):
    # Filtered velocity u_bar
    u_bar = np.array([gaussian_filter_field(u_dns[i], kc) for i in range(3)])
    uh_bar = np.array([np.fft.fftn(u_bar[i]) for i in range(3)])

    # Exact SGS stress tau_ij = bar(u_i u_j) - u_bar_i u_bar_j
    pts = N ** 3
    tau_dns = np.zeros((3, 3, N, N, N))
    for i in range(3):
        for j in range(3):
            tau_dns[i, j] = gaussian_filter_field(u_dns[i] * u_dns[j], kc) - u_bar[i] * u_bar[j]
    tau_dns_f = deviatoric(tau_dns.reshape(3, 3, pts).transpose(2, 0, 1))

    # Resolved velocity gradient A_bar_{ij} = d u_bar_i / d x_j
    A_bar = np.zeros((3, 3, N, N, N))
    for i in range(3):
        for j in range(3):
            A_bar[i, j] = np.fft.ifftn(1j * K_vec[j] * uh_bar[i]).real
    Af = A_bar.reshape(3, 3, pts).transpose(2, 0, 1)  # (pts, 3, 3)
    Sf = 0.5 * (Af + np.swapaxes(Af, 1, 2))
    Omf = 0.5 * (Af - np.swapaxes(Af, 1, 2))

    # Exact SGS energy transfer Pi_DNS = -tau^d_{ij} S_{ij}
    Pi_dns = -np.einsum('nij,nij->n', tau_dns_f, Sf)

    # Scalar invariants for eddy-viscosity models:
    # 1. Smagorinsky: |S| = sqrt(2 S:S)
    S2 = np.sum(Sf ** 2, axis=(1, 2))
    S_mag = np.sqrt(2.0 * S2)
    # 2. Vorticity: |w| = sqrt(2 Om:Om)
    w_mag = np.sqrt(2.0 * np.sum(Omf ** 2, axis=(1, 2)))
    # 3. WALE (Nicoud & Ducros 1999): Sd_{ij} = 0.5*(A^2 + (A^2)^T) - 1/3 Tr(A^2) I
    A2 = np.matmul(Af, Af)
    Sd = deviatoric(0.5 * (A2 + np.swapaxes(A2, 1, 2)))
    Sd2 = np.sum(Sd ** 2, axis=(1, 2))
    wale_op = (Sd2 ** 1.5) / np.maximum((S2 ** 2.5) + (Sd2 ** 1.25), 1e-12)
    # 4. Schur Non-Normal Shear ||T||_F = sqrt(||A||_F^2 - sum |lambda_k|^2)
    ev = np.linalg.eigvals(Af)
    Af2 = np.sum(Af ** 2, axis=(1, 2))
    Tf2 = np.maximum(Af2 - np.sum(np.abs(ev) ** 2, axis=1), 0.0)
    T_mag = np.sqrt(Tf2)
    # 5. Hybrid Strain-Shear: sqrt(|S| * ||T||_F)
    hybrid_ST = np.sqrt(S_mag * T_mag)
    # 6. Non-Normal-Weighted Smagorinsky: |S| * (1 + ||T||_F^2 / ||A||_F^2)
    nn_frac = Tf2 / np.maximum(Af2, 1e-12)
    smag_nn = S_mag * (0.5 + nn_frac)
    # 7. Exact Clark / Gradient Model: tau_clark = deviatoric(A @ A^T) (standard 2nd-order Taylor expansion of Gaussian filter!)
    tau_clark = deviatoric(np.matmul(Af, np.swapaxes(Af, 1, 2)))
    Pi_clark = -np.einsum('nij,nij->n', tau_clark, Sf)

    # 8. Decompose Clark Model into Normal-part vs Non-Normal-Shear part using exact 3x3 real Schur on 4096-point subsample
    # Wait: on 3x3 real matrices, A = Q (D_block + T_strict) Q^T where D_block is block-diagonal (1x1 + 2x2) and T_strict is strictly upper block!
    # Even simpler & exact on all 32,768 points: complex Schur A = U (D + T) U^H -> A A^H = U (D D^H + D T^H + T D^H + T T^H) U^H!
    # Let's compute exact complex Schur on 4096 strided points (16^3) to measure exact D-only vs T-only vs cross-term Clark correlation!
    sub_idx = np.arange(0, pts, 8)
    tau_clark_D = np.zeros((len(sub_idx), 3, 3))
    tau_clark_T = np.zeros((len(sub_idx), 3, 3))
    tau_clark_cross = np.zeros((len(sub_idx), 3, 3))
    for m_i, p_i in enumerate(sub_idx):
        R_sc, U_sc = schur(Af[p_i], output='complex')
        D_sc = np.diag(np.diag(R_sc))
        T_sc = R_sc - D_sc
        # A = U (D + T) U^H => A A^H = U (D D^H + T T^H + D T^H + T D^H) U^H
        DD = (U_sc @ (D_sc @ D_sc.conj().T) @ U_sc.conj().T).real
        TT = (U_sc @ (T_sc @ T_sc.conj().T) @ U_sc.conj().T).real
        CR = (U_sc @ (D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T) @ U_sc.conj().T).real
        tau_clark_D[m_i] = DD - np.trace(DD) / 3.0 * np.eye(3)
        tau_clark_T[m_i] = TT - np.trace(TT) / 3.0 * np.eye(3)
        tau_clark_cross[m_i] = CR - np.trace(CR) / 3.0 * np.eye(3)

    # Evaluate all eddy-viscosity closures: Pi_mod = 2 * nu_t * S:S = nu_t * |S|^2, tau_mod = -2 * nu_t * S
    ev_models = {
        "Smagorinsky_|S|": S_mag,
        "Vorticity_|w|": w_mag,
        "WALE": wale_op,
        "ShearHalo_||T||": T_mag,
        "Hybrid_sqrt(|S|||T||)": hybrid_ST,
        "Smag_x_(0.5+NN)": smag_nn,
    }

    # Regional masks (resolved)
    m_core = (w_mag ** 2) >= np.quantile(w_mag ** 2, 0.95)
    m_halo = (Tf2 >= np.quantile(Tf2, 0.95)) & (~m_core)

    metrics = {}
    # Backscatter fraction of DNS
    metrics["dns_backscatter_pct"] = float(100.0 * np.mean(Pi_dns < 0))
    metrics["dns_Pi_core_med"] = float(np.median(Pi_dns[m_core]))
    metrics["dns_Pi_halo_med"] = float(np.median(Pi_dns[m_halo]))
    metrics["dns_Pi_all_med"] = float(np.median(Pi_dns))

    for name, nut in ev_models.items():
        Pi_m = nut * (S_mag ** 2)
        tau_m = -2.0 * nut[:, None, None] * Sf
        r_Pi = float(pearsonr(Pi_m, Pi_dns).statistic)
        rho_Pi = float(spearmanr(Pi_m, Pi_dns).statistic)
        r_tau = float(pearsonr(tau_m.ravel(), tau_dns_f.ravel()).statistic)
        r_Pi_core = float(pearsonr(Pi_m[m_core], Pi_dns[m_core]).statistic)
        r_Pi_halo = float(pearsonr(Pi_m[m_halo], Pi_dns[m_halo]).statistic)
        metrics[name] = {
            "r_Pi": r_Pi, "rho_Pi": rho_Pi, "r_tau": r_tau,
            "r_Pi_core": r_Pi_core, "r_Pi_halo": r_Pi_halo
        }

    # Clark / Gradient + Schur D/T/Cross decomposition
    metrics["Clark_Full_AA^T"] = {
        "r_Pi": float(pearsonr(Pi_clark, Pi_dns).statistic),
        "rho_Pi": float(spearmanr(Pi_clark, Pi_dns).statistic),
        "r_tau": float(pearsonr(tau_clark.ravel(), tau_dns_f.ravel()).statistic),
        "r_Pi_core": float(pearsonr(Pi_clark[m_core], Pi_dns[m_core]).statistic),
        "r_Pi_halo": float(pearsonr(Pi_clark[m_halo], Pi_dns[m_halo]).statistic),
    }
    tau_dns_sub = tau_dns_f[sub_idx]
    Sf_sub = Sf[sub_idx]
    Pi_dns_sub = Pi_dns[sub_idx]
    for cname, t_sub in [("Clark_Normal_DD^H", tau_clark_D),
                         ("Clark_Shear_TT^H", tau_clark_T),
                         ("Clark_Cross_DT^H", tau_clark_cross)]:
        Pi_sub = -np.einsum('nij,nij->n', t_sub, Sf_sub)
        metrics[cname] = {
            "r_Pi": float(pearsonr(Pi_sub, Pi_dns_sub).statistic),
            "r_tau": float(pearsonr(t_sub.ravel(), tau_dns_sub.ravel()).statistic),
            "energy_share_pct": float(100.0 * np.mean(Pi_sub) / max(np.mean(Pi_dns_sub), 1e-12)),
        }
    return metrics

print("=" * 78)
print("PASS 103 — A PRIORI SGS CLOSURE BENCHMARK ON ISOTROPIC 32^3 3D NS (3 SEEDS)")
print("=" * 78)

seeds = [801, 802, 803]
all_res = {}
for kc in [6.0, 8.0]:
    runs = []
    for sd in seeds:
        u_dns, _ = evolve_isotropic_dns(sd, n_steps=280)
        runs.append(evaluate_sgs_models(u_dns, kc))
    all_res[f"kc={kc}"] = runs

    print(f"\n--- Filter cutoff k_c = {kc:.0f} (3-seed mean) ---")
    print(f"  DNS Backscatter = {np.mean([r['dns_backscatter_pct'] for r in runs]):.1f}% | "
          f"Median Pi_DNS: Core={np.mean([r['dns_Pi_core_med'] for r in runs]):.4f} vs "
          f"Halo={np.mean([r['dns_Pi_halo_med'] for r in runs]):.4f} vs "
          f"All={np.mean([r['dns_Pi_all_med'] for r in runs]):.4f}")
    print(f"  {'Model':24s} | {'r(Pi)':>7s} | {'rho(Pi)':>7s} | {'r(tau)':>7s} | {'r_Core':>7s} | {'r_Halo':>7s}")
    print("  " + "-" * 70)
    for mname in ["Smagorinsky_|S|", "Vorticity_|w|", "WALE", "ShearHalo_||T||",
                  "Hybrid_sqrt(|S|||T||)", "Smag_x_(0.5+NN)", "Clark_Full_AA^T"]:
        r_pi = np.mean([r[mname]["r_Pi"] for r in runs])
        rho_pi = np.mean([r[mname]["rho_Pi"] for r in runs])
        r_tau = np.mean([r[mname]["r_tau"] for r in runs])
        r_c = np.mean([r[mname]["r_Pi_core"] for r in runs])
        r_h = np.mean([r[mname]["r_Pi_halo"] for r in runs])
        print(f"  {mname:24s} | {r_pi:+7.4f} | {rho_pi:+7.4f} | {r_tau:+7.4f} | {r_c:+7.4f} | {r_h:+7.4f}")
    print("  Schur Decomposition of Exact Clark Stress (A A^H = D D^H + T T^H + Cross):")
    for cname in ["Clark_Normal_DD^H", "Clark_Shear_TT^H", "Clark_Cross_DT^H"]:
        r_pi = np.mean([r[cname]["r_Pi"] for r in runs])
        r_tau = np.mean([r[cname]["r_tau"] for r in runs])
        print(f"    {cname:22s}: r(Pi)={r_pi:+.4f} | r(tau)={r_tau:+.4f}")

out = {"meta": {"pass": 103, "elapsed_sec": round(time.perf_counter() - t0_global, 2)}, "results": all_res}
out_path = os.path.join(SCRIPT_DIR, "pass103_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 103 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
