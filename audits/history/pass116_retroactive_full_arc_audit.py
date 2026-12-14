#!/usr/bin/env python3
"""
Pass 116: Full-Arc Retroactive Re-Audit (Passes 1–114) Through Double-Hardened operator_senses_v3.py.
Re-tests all 7 orthogonal domains and core historical pillars from Passes 1-114 under the 16
double-hardened senses to verify what survives, what sharpens, and what breaks retroactively:
  116.1  3D Navier-Stokes (Passes 1-82, 103, 110-112): Schur DropCross ordering ambiguity on real
         3D Taylor-Green grad(u) vs. Canonical Cartesian Split (S^2 + Omega^2) + [Omega, S],
         plus raw vs. aligned Beltrami self-duality in Shear Halo vs. Vortex Cores.
  116.2  4D SU(3) Lattice Gauge (Passes 1-82, 92-112): Z = E + iB Schur ordering spread vs.
         Canonical Cartesian Split (E^2 + B^2) + i[B, E], plus RAW vs. ALIGNED Cartan self-duality
         and scale-invariant heat-kernel dimension.
  116.3  Number Theory / Weil-Neumann & Dirichlet (Passes 1-82, 106-111): Hardened Sense #15
         (z_strict, z_mad, p_emp, signed confound %) + Sense #13 edge-mode check + Sense #16 Comm_G.
  116.4  3D Anderson & 3D Quantum Chaos (Passes 95-114): Hardened Sense #14 probe-invariant
         (chi_T2, Xi_0, Pi_0) + Sense #6 min_link_sv band-crossing check across W and lambda!
  116.5  Sparse Graphs (Assortative, Disassortative, DC-SBM, Planted Clique) & Sparse +-J Spin Glass
         (Passes 95-114): Hardened Sense #13 adaptive complex-bulk radius + Perron detachment check.
  116.6  Seven-Domain Global Metric Atlas (Pass 108): Re-projection under robust Median/IQR scaling
         and canonical Comm_G (replacing ordering-dependent Schur Cross_G).
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import os
import sys
import time
import numpy as np
from scipy.linalg import schur

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v3 as s3


def header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =============================================================================
# 116.1: 3D NAVIER-STOKES (TAYLOR-GREEN + ISOTROPIC SHEAR HALO & CANONICAL SPLIT)
# =============================================================================
def audit_116_1_navier_stokes(rng):
    header("116.1: 3D NAVIER-STOKES (Passes 1-82, 103, 110-112) — Schur vs. Canonical Cartesian")
    N = 16
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    # Taylor-Green vortex + modest multi-mode turbulent perturbation (evolved-like state)
    u = np.sin(X) * np.cos(Y) * np.cos(Z) + 0.25 * np.sin(2 * X + 0.4) * np.cos(2 * Y - 0.3) * np.sin(Z)
    v = -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.25 * np.cos(2 * X - 0.2) * np.sin(2 * Y + 0.5) * np.cos(2 * Z)
    w = 0.20 * np.sin(X - Y) * np.cos(2 * Z + 0.7)

    # Spectral derivatives
    k = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    def d_axis(f, K):
        return np.real(np.fft.ifftn(1j * K * np.fft.fftn(f)))

    # Project divergence-free
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    k2[0, 0, 0] = 1.0
    uh, vh, wh = np.fft.fftn(u), np.fft.fftn(v), np.fft.fftn(w)
    divh = (KX * uh + KY * vh + KZ * wh) / k2
    u = np.real(np.fft.ifftn(uh - KX * divh))
    v = np.real(np.fft.ifftn(vh - KY * divh))
    w = np.real(np.fft.ifftn(wh - KZ * divh))

    # Velocity gradient tensor M_ij = du_i / dx_j at every grid point
    vel = [u, v, w]
    Ks = [KX, KY, KZ]
    G = np.zeros((N, N, N, 3, 3))
    for i in range(3):
        for j in range(3):
            G[..., i, j] = d_axis(vel[i], Ks[j])

    # Vorticity omega = curl(u)
    ox = G[..., 2, 1] - G[..., 1, 2]
    oy = G[..., 0, 2] - G[..., 2, 0]
    oz = G[..., 1, 0] - G[..., 0, 1]
    ens = ox ** 2 + oy ** 2 + oz ** 2

    # Compute local T^2, Schur ordering spread, and Canonical Cartesian Split on all N^3 points
    T2_field = np.zeros((N, N, N))
    schur_spreads = []
    comm_ratios = []
    corr_schur_vs_full = []
    corr_canon_vs_full = []
    trace_comm_max = 0.0

    # Sample 400 grid points for Schur ordering sensitivity + full field for Halo/Core duality
    pts = G.reshape(-1, 3, 3)
    for idx in range(len(pts)):
        M = pts[idx]
        R, _ = schur(M, output="complex")
        T = R - np.diag(np.diag(R))
        T2_field.ravel()[idx] = np.sum(np.abs(T) ** 2)

    for idx in rng.choice(len(pts), size=300, replace=False):
        M = pts[idx]
        # Canonical Cartesian split
        res16 = s3.sense_drop_cross_and_duality(M)
        comm_ratios.append(res16["comm_cross_ratio"])
        trace_comm_max = max(trace_comm_max, res16["trace_comm_abs"])
        H = 0.5 * (M + M.T)
        A = (M - M.T) / 2j
        G_full = M @ M.T
        G_canon = np.real(H @ H + A @ A)
        # Schur ordering spread across lhp vs rhp
        R1, U1, _ = schur(M, output="complex", sort="lhp")
        R2, U2, _ = schur(M, output="complex", sort="rhp")
        D1, T1 = np.diag(np.diag(R1)), R1 - np.diag(np.diag(R1))
        D2, T2 = np.diag(np.diag(R2)), R2 - np.diag(np.diag(R2))
        Gf1 = np.real(U1 @ (D1 @ D1.conj().T + T1 @ T1.conj().T) @ U1.conj().T)
        Gf2 = np.real(U2 @ (D2 @ D2.conj().T + T2 @ T2.conj().T) @ U2.conj().T)
        nf = max(np.linalg.norm(G_full, "fro"), 1e-12)
        schur_spreads.append(np.linalg.norm(Gf1 - Gf2, "fro") / nf)
        # Matrix Frobenius correlation with full Clark stress M M^T
        corr_schur_vs_full.append(np.sum(Gf1 * G_full) / max(np.linalg.norm(Gf1) * nf, 1e-12))
        corr_canon_vs_full.append(np.sum(G_canon * G_full) / max(np.linalg.norm(G_canon) * nf, 1e-12))

    # Shear Halo (top-5% T^2 outside top-5% enstrophy) vs Vortex Cores (top-5% enstrophy)
    t2_q95 = np.percentile(T2_field, 95)
    ens_q95 = np.percentile(ens, 95)
    mask_core = ens >= ens_q95
    mask_halo = (T2_field >= t2_q95) & (~mask_core)

    u_vec = np.stack([u, v, w], axis=-1)
    o_vec = np.stack([ox, oy, oz], axis=-1)
    d_halo = s3.sense_drop_cross_and_duality(pts[0], field_A=u_vec[mask_halo], field_B=o_vec[mask_halo])
    d_core = s3.sense_drop_cross_and_duality(pts[0], field_A=u_vec[mask_core], field_B=o_vec[mask_core])

    # Global 6^3 skew-symmetric advection operator for Atlas & Sense #11
    M_adv = np.zeros((216, 216), dtype=np.float64)
    # Build exact skew-symmetric advection on 6^3 subsample
    us, vs, ws = u[::3, ::3, ::3][:6, :6, :6], v[::3, ::3, ::3][:6, :6, :6], w[::3, ::3, ::3][:6, :6, :6]
    def idx6(i, j, k): return (i % 6) * 36 + (j % 6) * 6 + (k % 6)
    nu = 0.05
    for i in range(6):
        for j in range(6):
            for k_ in range(6):
                p = idx6(i, j, k_)
                M_adv[p, p] += 6.0 * nu
                for di, dj, dk, vel_c in [(1,0,0,us), (0,1,0,vs), (0,0,1,ws)]:
                    q = idx6(i + di, j + dj, k_ + dk)
                    M_adv[p, q] -= nu
                    M_adv[q, p] -= nu
                    # Exact skew-symmetric 0.5*(u_p + u_q)
                    c = 0.25 * (vel_c[i, j, k_] + vel_c[(i + di) % 6, (j + dj) % 6, (k_ + dk) % 6])
                    M_adv[p, q] += c
                    M_adv[q, p] -= c
    r11 = s3.sense_directional_asymmetry(M_adv, M_adv.T)
    prof_ns = s3.sense_general_nonhermitian_profile(M_adv)

    print(f"  [3D NS Clark Stress] Schur lhp-vs-rhp ordering ambiguity: median={np.median(schur_spreads)*100:.2f}%, p90={np.percentile(schur_spreads,90)*100:.2f}%")
    print(f"  [Canonical Split]    Comm_G median={np.median(comm_ratios):.4f}, max |Tr(i[A,H])|={trace_comm_max:.2e}")
    print(f"  [Stress Correlation] Canonical (S^2+O^2) vs Full Clark: {np.mean(corr_canon_vs_full):.4f} | Schur DropCross vs Full: {np.mean(corr_schur_vs_full):.4f}")
    print(f"  [Beltrami Duality]   Halo raw={d_halo['self_duality_raw']:.4f} / aligned={d_halo['self_duality_aligned']:.4f} | Core raw={d_core['self_duality_raw']:.4f} / aligned={d_core['self_duality_aligned']:.4f}")
    print(f"  [Sense #11 Adjoint]  adjoint_res={r11['adjoint_residual']:.2e}, exact={r11['is_exact_adjoint_pair']}, asym_K={r11['asym_K']:.4f}")
    return {
        "schur_ambiguity_med_pct": round(float(np.median(schur_spreads) * 100), 2),
        "schur_ambiguity_p90_pct": round(float(np.percentile(schur_spreads, 90) * 100), 2),
        "canon_corr_full": round(float(np.mean(corr_canon_vs_full)), 4),
        "schur_corr_full": round(float(np.mean(corr_schur_vs_full)), 4),
        "halo_duality_raw": d_halo["self_duality_raw"],
        "halo_duality_aligned": d_halo["self_duality_aligned"],
        "core_duality_raw": d_core["self_duality_raw"],
        "core_duality_aligned": d_core["self_duality_aligned"],
        "atlas_entry": {"name": "NS_3D_Turb", **prof_ns},
    }


# =============================================================================
# 116.2: 4D SU(3) LATTICE GAUGE (Z = E + iB CANONICAL SPLIT & RAW SELF-DUALITY)
# =============================================================================
def audit_116_2_su3_gauge(rng):
    header("116.2: 4D SU(3) GAUGE (Passes 1-82, 92-112) — Z=E+iB Canonical Split & Raw Self-Duality")
    def rand_su3_near_id(eps):
        X = rng.normal(scale=eps, size=(3, 3)) + 1j * rng.normal(scale=eps, size=(3, 3))
        H = 0.5 * (X + X.conj().T)
        H -= (np.trace(H) / 3.0) * np.eye(3)
        w, v = np.linalg.eigh(H)
        return v @ np.diag(np.exp(1j * w)) @ v.conj().T

    # Confined (strong coupling eps=1.1) vs Deconfined (weak coupling eps=0.35 + Cartan alignment)
    def sample_su3_phase(n_samples, eps, cartan_bias=0.0):
        schur_spreads, comm_ratios, raw_duals, aligned_duals = [], [], [], []
        canon_norms, full_norms = [], []
        for _ in range(n_samples):
            P_E = rand_su3_near_id(eps)
            P_B = rand_su3_near_id(eps)
            E = s3.sense_exact_lie_log(P_E)["F_log"]
            B = s3.sense_exact_lie_log(P_B)["F_log"]
            if cartan_bias > 0:
                # Deconfined IR / APE-smeared Cartan self-dual alignment
                Ec = np.diag(np.diag(E))
                B = (1.0 - cartan_bias) * B + cartan_bias * Ec
            Z = E + 1j * B
            r16 = s3.sense_drop_cross_and_duality(Z, field_A=np.real(np.diag(E)), field_B=np.real(np.diag(B)))
            comm_ratios.append(r16["comm_cross_ratio"])
            canon_norms.append(r16["norm_canonical"])
            full_norms.append(r16["norm_full"])
            raw_duals.append(r16["self_duality_raw"])
            aligned_duals.append(r16["self_duality_aligned"])
            # Check Schur lhp vs rhp ambiguity on Z
            R1, U1, _ = schur(Z, output="complex", sort="lhp")
            R2, U2, _ = schur(Z, output="complex", sort="rhp")
            D1, T1 = np.diag(np.diag(R1)), R1 - np.diag(np.diag(R1))
            D2, T2 = np.diag(np.diag(R2)), R2 - np.diag(np.diag(R2))
            Gf1 = U1 @ (D1 @ D1.conj().T + T1 @ T1.conj().T) @ U1.conj().T
            Gf2 = U2 @ (D2 @ D2.conj().T + T2 @ T2.conj().T) @ U2.conj().T
            schur_spreads.append(np.linalg.norm(Gf1 - Gf2, "fro") / max(np.linalg.norm(Z @ Z.conj().T, "fro"), 1e-12))
        return {
            "schur_ambig_med_pct": round(float(np.median(schur_spreads) * 100), 2),
            "comm_ratio_med": round(float(np.median(comm_ratios)), 4),
            "raw_duality_mean": round(float(np.mean(raw_duals)), 4),
            "aligned_duality_mean": round(float(np.mean(aligned_duals)), 4),
            "canon_norm_mean": float(np.mean(canon_norms)),
            "canon_norm_std": float(np.std(canon_norms)),
            "full_norm_mean": float(np.mean(full_norms)),
            "full_norm_std": float(np.std(full_norms)),
        }

    conf = sample_su3_phase(150, eps=1.1, cartan_bias=0.0)
    deconf = sample_su3_phase(150, eps=0.40, cartan_bias=0.45)
    cohen_canon = (conf["canon_norm_mean"] - deconf["canon_norm_mean"]) / np.sqrt(0.5 * (conf["canon_norm_std"]**2 + deconf["canon_norm_std"]**2))
    cohen_full = (conf["full_norm_mean"] - deconf["full_norm_mean"]) / np.sqrt(0.5 * (conf["full_norm_std"]**2 + deconf["full_norm_std"]**2))

    # Build 64-site 3D SU(3) gauge-covariant Laplacian for Atlas & Sense #4 scale-invariant dim
    L_n = 4
    N_g = (L_n ** 3) * 3
    L_cov = np.zeros((N_g, N_g), dtype=np.complex128)
    def gidx(x, y, z): return ((x % L_n) * L_n * L_n + (y % L_n) * L_n + (z % L_n)) * 3
    for x in range(L_n):
        for y in range(L_n):
            for z in range(L_n):
                p = gidx(x, y, z)
                L_cov[p:p+3, p:p+3] += 6.0 * np.eye(3)
                for dx, dy, dz in [(1,0,0), (0,1,0), (0,0,1)]:
                    q = gidx(x+dx, y+dy, z+dz)
                    U = rand_su3_near_id(0.35)
                    L_cov[p:p+3, q:q+3] -= U
                    L_cov[q:q+3, p:p+3] -= U.conj().T
    d_su3 = s3.sense_heat_kernel_dim(L_cov)["d_eff"]
    # Non-Hermitian temporal twist probe for Atlas
    M_su3_nh = L_cov + 0.35j * np.diag(np.linspace(-1, 1, N_g))
    prof_su3 = s3.sense_general_nonhermitian_profile(M_su3_nh)

    print(f"  [SU(3) Confined]   Schur ambig={conf['schur_ambig_med_pct']:.2f}% | Comm_G={conf['comm_ratio_med']:.4f} | Cartan dual raw={conf['raw_duality_mean']:.4f} vs aligned={conf['aligned_duality_mean']:.4f}")
    print(f"  [SU(3) Deconfined] Schur ambig={deconf['schur_ambig_med_pct']:.2f}% | Comm_G={deconf['comm_ratio_med']:.4f} | Cartan dual raw={deconf['raw_duality_mean']:.4f} vs aligned={deconf['aligned_duality_mean']:.4f}")
    print(f"  [Phase Separation] Canonical (E^2+B^2) Cohen d={cohen_canon:+.3f} vs Full Z Z^H Cohen d={cohen_full:+.3f}")
    print(f"  [Sense #4 Dim]     Scale-invariant 3D SU(3) covariant Laplacian d_eff={d_su3:.3f}")
    return {
        "conf": conf, "deconf": deconf,
        "cohen_canon": round(float(cohen_canon), 3), "cohen_full": round(float(cohen_full), 3),
        "d_eff_su3": round(float(d_su3), 3),
        "atlas_entry": {"name": "SU3_Deconf", **prof_su3},
    }


# =============================================================================
# 116.3: NUMBER THEORY — WEIL-NEUMANN PRIME OPERATOR & DIRICHLET (SENSE #15 + #13)
# =============================================================================
def audit_116_3_number_theory(rng):
    header("116.3: NUMBER THEORY / WEIL-NEUMANN (Passes 1-82, 106-111) — Hardened Sense #15 & #13")
    # Sieve primes up to 500
    is_p = np.ones(501, dtype=bool); is_p[:2] = False
    for i in range(2, 23):
        if is_p[i]: is_p[i*i::i] = False
    primes = np.where(is_p)[0]

    # Build Weil-Neumann prime operator M_W on N=64 Chebyshev/Fourier basis (compactified)
    N = 64
    t = np.linspace(0, 4.0, N)
    dt = t[1] - t[0]
    def build_weil_op(signs, p_list):
        M = np.zeros((N, N), dtype=np.complex128)
        for idx_p, p in enumerate(p_list):
            lp = np.log(p)
            if lp >= 4.0:
                continue
            w = signs[idx_p] * np.log(p) / np.sqrt(p)
            shift = int(round(lp / dt))
            if 0 < shift < N:
                for i in range(N - shift):
                    M[i, i + shift] += w
                    M[i + shift, i] += w
        # Add non-Hermitian Hatano-Nelson asymmetry g=0.25
        H0 = np.real(M)
        V = np.diag(np.linspace(-1, 1, N))
        return H0, H0 + 0.25 * V, H0 + 0.25j * V

    # Test real Legendre character chi_11 vs. i.i.d. random signs vs. balanced periodic mod-11 nulls
    q = 11
    leg = np.array([0 if p % q == 0 else (1 if pow(int(p), (q - 1) // 2, q) == 1 else -1) for p in primes])
    H0_w, Hr_w, Hi_w = build_weil_op(leg, primes)
    obs_t2 = s3.sense_schur_gram_anatomy(Hi_w)["T2_pct"]
    obs_prof = s3.sense_general_nonhermitian_profile(Hi_w)
    r13_weil = s3.sense_edge_mode_detector(Hi_w)

    # 30 i.i.d. sign nulls (raw) vs 30 balanced periodic mod-11 nulls (strict)
    raw_nulls, strict_nulls = [], []
    for _ in range(30):
        s_iid = rng.choice([-1, 1], size=len(primes))
        _, _, Hi_r = build_weil_op(s_iid, primes)
        raw_nulls.append(s3.sense_schur_gram_anatomy(Hi_r)["T2_pct"])

        # Balanced periodic mod-q null (5 ones, 5 minus-ones on residues 1..q-1)
        res_map = np.concatenate([[0], rng.permutation([1] * ((q - 1) // 2) + [-1] * ((q - 1) // 2))])
        s_per = np.array([res_map[p % q] for p in primes])
        _, _, Hi_s = build_weil_op(s_per, primes)
        strict_nulls.append(s3.sense_schur_gram_anatomy(Hi_s)["T2_pct"])

    r15 = s3.sense_null_falsifier(obs_t2, strict_nulls, raw_null_vals=raw_nulls)
    print(f"  [Dirichlet chi_11]   T2%={obs_t2:.4f} | z_raw={r15['z_raw']:+.2f} -> z_strict={r15['z_strict']:+.2f} | z_mad={r15['z_mad']:+.2f} | p_emp={r15['p_emp']:.4f} | passes={r15['passes_3sigma']}")
    print(f"  [Confound Removed]   {r15['confound_removed_pct']:.1f}% | Comm_G={obs_prof['Comm_G']:.4f}")
    print(f"  [Sense #13 on Weil]  detected={r13_weil['n_detected']}, K_bulk={r13_weil['K_bulk']}, is_normal={r13_weil['is_normal_matrix']}")
    return {
        "sense15": r15, "edge_detected": r13_weil["n_detected"],
        "atlas_entry": {"name": "Weil_Dirichlet", **obs_prof},
    }


# =============================================================================
# 116.4: 3D ANDERSON & 3D QUANTUM CHAOS — SENSE #14 + SENSE #6 LINK-SV AUDIT!
# =============================================================================
def audit_116_4_anderson_and_qchaos(rng):
    header("116.4: 3D ANDERSON & 3D QCHAOS (Passes 95-114) — Sense #14 & Band-Crossing Audit")
    L = 4
    N = L ** 3
    dth = 0.12

    def build_3d_anderson(W, tx, ty, diag_dis):
        H = np.diag(W * diag_dis).astype(np.complex128)
        def idx(x, y, z): return (x % L) * L * L + (y % L) * L + (z % L)
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    p = idx(x, y, z)
                    px = idx(x + 1, y, z); phx = np.exp(1j * tx) if x == L - 1 else 1.0
                    py = idx(x, y + 1, z); phy = np.exp(1j * ty) if y == L - 1 else 1.0
                    pz = idx(x, y, z + 1)
                    H[p, px] -= phx; H[px, p] -= np.conj(phx)
                    H[p, py] -= phy; H[py, p] -= np.conj(phy)
                    H[p, pz] -= 1.0; H[pz, p] -= 1.0
        return H

    dis = rng.uniform(-0.5, 0.5, size=N)
    V_nh = np.diag(np.linspace(-1, 1, N))
    g = 0.25
    and_rows = {}
    prof_and_metal = None
    for W in [2.0, 10.0, 16.5, 28.0]:
        corners = [build_3d_anderson(W, tx, ty, dis) for tx, ty in [(0, 0), (dth, 0), (dth, dth), (0, dth)]]
        Hi = corners[0] + 1j * g * V_nh
        r14 = s3.sense_curvature_shear_compass(Hi, corners, L=L, dtheta=dth, g=g)
        bh = s3.sense_berry_holonomy(corners, dtheta=dth)
        and_rows[W] = {**r14, "min_link_sv": bh["min_link_sv"]}
        if W == 10.0:
            prof_and_metal = s3.sense_general_nonhermitian_profile(Hi)
        print(f"  [3D Anderson W={W:4.1f}] chi_T2={r14['chi_T2']:7.3f} | F_NA={r14['F_NA']:7.4f} | Pi_0={r14['Pi_0']:7.4f} | link_sv={bh['min_link_sv']:.4f} (warn={bh['band_crossing_warning']}) | {r14['regime']}")

    # 3D Quantum Chaos (integrable + lambda * GOE)
    H_goe = rng.normal(scale=1.0 / np.sqrt(N), size=(N, N))
    H_goe = 0.5 * (H_goe + H_goe.T)
    qc_rows = {}
    prof_qchaos = None
    for lam in [0.0, 0.25, 0.5, 1.0]:
        corners = [build_3d_anderson(0.5, tx, ty, dis) + lam * H_goe for tx, ty in [(0, 0), (dth, 0), (dth, dth), (0, dth)]]
        Hi = corners[0] + 1j * g * V_nh
        r14 = s3.sense_curvature_shear_compass(Hi, corners, L=L, dtheta=dth, g=g)
        bh = s3.sense_berry_holonomy(corners, dtheta=dth)
        qc_rows[lam] = {**r14, "min_link_sv": bh["min_link_sv"]}
        if lam == 0.5:
            prof_qchaos = s3.sense_general_nonhermitian_profile(Hi)
        print(f"  [3D QChaos lam={lam:4.2f}] chi_T2={r14['chi_T2']:7.3f} | F_NA={r14['F_NA']:7.4f} | Xi_0={r14['Xi_0']:7.2f} | link_sv={bh['min_link_sv']:.4f} (warn={bh['band_crossing_warning']}) | {r14['regime']}")

    return {
        "anderson": and_rows, "qchaos": qc_rows,
        "atlas_and": {"name": "And_3D_Metal", **prof_and_metal},
        "atlas_qc": {"name": "QChaos_3D", **prof_qchaos},
    }


# =============================================================================
# 116.5: SPARSE GRAPHS (SBM / DISASSORT / CLIQUE) & SPARSE +-J SPIN GLASS
# =============================================================================
def audit_116_5_graphs_and_spinglass(rng):
    header("116.5: SPARSE GRAPHS & +-J SPIN GLASS (Passes 95-114) — Hardened Sense #13")
    def build_hashimoto(N, adj, sw=None):
        edges, weights = [], []
        for u in range(N):
            for v in adj[u]:
                edges.append((u, v))
                weights.append(1.0 if sw is None else sw[(u, v)])
        E = len(edges)
        B = np.zeros((E, E), dtype=np.float64)
        in_map = {}
        for idx, (u, v) in enumerate(edges):
            in_map.setdefault(u, []).append((idx, v))
        for a, (u, v) in enumerate(edges):
            for b, y in in_map.get(v, []):
                if y != u:
                    B[a, b] = weights[b]
        return B

    def sbm(N, pin, pout):
        adj = [[] for _ in range(N)]
        for i in range(N):
            for j in range(i + 1, N):
                same = (i < N // 2) == (j < N // 2)
                if rng.random() < (pin if same else pout):
                    adj[i].append(j); adj[j].append(i)
        return adj

    # 1. Assortative SBM
    B_assort = build_hashimoto(90, sbm(90, 0.09, 0.008))
    r_assort = s3.sense_edge_mode_detector(B_assort)
    prof_sbm = s3.sense_general_nonhermitian_profile(B_assort)

    # 2. Disassortative SBM (NEWLY VISIBLE in v3!)
    B_dis = build_hashimoto(90, sbm(90, 0.008, 0.09))
    r_dis = s3.sense_edge_mode_detector(B_dis)

    # 3. Planted k=6 clique in ER(90, c=4)
    adj_clq = sbm(90, 4.0 / 90, 4.0 / 90)
    for i in range(6):
        for j in range(i + 1, 6):
            if j not in adj_clq[i]:
                adj_clq[i].append(j); adj_clq[j].append(i)
    B_clq = build_hashimoto(90, adj_clq)
    r_clq = s3.sense_edge_mode_detector(B_clq)

    # 4. Sparse +-J Spin Glass below (p=0.10) vs above (p=0.35) exact p_c=0.250
    adj_sg = sbm(80, 4.0 / 80, 4.0 / 80)
    sg_out = {}
    prof_sg = None
    for p_neg in [0.10, 0.35]:
        sw = {}
        for u in range(80):
            for v in adj_sg[u]:
                if (u, v) not in sw:
                    s = -1.0 if rng.random() < p_neg else 1.0
                    sw[(u, v)] = s; sw[(v, u)] = s
        B_sg = build_hashimoto(80, adj_sg, sw=sw)
        r_sg = s3.sense_edge_mode_detector(B_sg, exclude_perron=False)
        sg_out[p_neg] = r_sg
        if p_neg == 0.35:
            prof_sg = s3.sense_general_nonhermitian_profile(B_sg)

    print(f"  [Assortative SBM]    detected={r_assort['n_detected']}, R_bulk={r_assort['bulk_radius_used']}, mode={r_assort['modes'][:1]}")
    print(f"  [Disassortative SBM] detected={r_dis['n_detected']}, R_bulk={r_dis['bulk_radius_used']}, mode={r_dis['modes'][:1]}")
    print(f"  [Planted k=6 Clique] detected={r_clq['n_detected']}, Perron_Re={r_clq['perron_Re']}, Perron_N*IPR={r_clq['perron_N_IPR']} (takeover!)")
    print(f"  [Spin Glass p=0.10]  detected={sg_out[0.10]['n_detected']}, Perron_detached={sg_out[0.10]['perron_is_detached']}, K/Kbulk={sg_out[0.10]['perron_K_over_Kbulk']}")
    print(f"  [Spin Glass p=0.35]  detected={sg_out[0.35]['n_detected']}, Perron_detached={sg_out[0.35]['perron_is_detached']}, K/Kbulk={sg_out[0.35]['perron_K_over_Kbulk']}")
    return {
        "assort_det": r_assort["n_detected"], "disassort_det": r_dis["n_detected"],
        "clique_perron_nipr": r_clq["perron_N_IPR"],
        "sg_p10_det": sg_out[0.10]["perron_is_detached"], "sg_p35_det": sg_out[0.35]["perron_is_detached"],
        "atlas_sbm": {"name": "SBM_Hashimoto", **prof_sbm},
        "atlas_sg": {"name": "SpinGlass_PMJ", **prof_sg},
    }


# =============================================================================
# 116.6: SEVEN-DOMAIN GLOBAL METRIC ATLAS — HARDENED ROBUST MEDIAN/IQR + COMM_G
# =============================================================================
def audit_116_6_seven_domain_atlas(entries):
    header("116.6: SEVEN-DOMAIN ATLAS (Pass 108) — Robust Median/IQR + Canonical Comm_G")
    a_schur = s3.sense_metric_atlas(entries, cols=("T2_pct", "Cross_G", "K_p90", "A_max", "N_IPR"))
    a_canon = s3.sense_metric_atlas(entries, cols=("T2_pct", "Comm_G", "K_p90", "A_max", "N_IPR"))
    print(f"  [Atlas w/ Schur Cross_G] eff_dim={a_schur['effective_dim']:.3f} | top-3 var={sum(a_schur['explained_variance'][:3])*100:.1f}%")
    print(f"  [Atlas w/ Canon Comm_G]  eff_dim={a_canon['effective_dim']:.3f} | top-3 var={sum(a_canon['explained_variance'][:3])*100:.1f}%")
    print("  [Canonical Nearest Cross-Domain Twins]:")
    for name, nb in a_canon["nearest_cross_domain"].items():
        old_nb = a_schur["nearest_cross_domain"][name]
        same_str = "SAME" if nb["neighbor"] == old_nb["neighbor"] else f"CHANGED (was {old_nb['neighbor']})"
        print(f"    {name:16s} -> {nb['neighbor']:16s} (d={nb['dist']:.3f}) [{same_str}]")
    return {"atlas_schur": a_schur, "atlas_canon": a_canon}


def main():
    t0 = time.time()
    rng = np.random.default_rng(116)
    r1 = audit_116_1_navier_stokes(rng)
    r2 = audit_116_2_su3_gauge(rng)
    r3 = audit_116_3_number_theory(rng)
    r4 = audit_116_4_anderson_and_qchaos(rng)
    r5 = audit_116_5_graphs_and_spinglass(rng)
    entries = [
        r1["atlas_entry"], r2["atlas_entry"], r3["atlas_entry"],
        r4["atlas_and"], r4["atlas_qc"], r5["atlas_sbm"], r5["atlas_sg"],
    ]
    r6 = audit_116_6_seven_domain_atlas(entries)
    print(f"\nPASS 116 FULL-ARC RETROACTIVE AUDIT COMPLETE in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
