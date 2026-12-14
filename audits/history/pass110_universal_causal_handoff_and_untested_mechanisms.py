#!/usr/bin/env python3
"""
Pass 110: Chasing Down All Five Untested Causal & Reactional Mechanisms Across 5 Domains
  110.1: 3D Navier-Stokes Real-Time Movie (t=0.0->2.4: A_max vs T^2% vs <Ens>),
         Viscosity Trigger-Fragility Sweep (A_max / T^2% across nu=0.02->1.50),
         AND the 85.4% Adjoint-Breaking Audit (Non-Conservative vs Skew-Symmetric vs Compressible)
  110.2: 4D SU(3) Gradient-Flow / APE-Smearing Time Movie (tau=0->16, Confined vs Deconfined):
         Does Off-Diagonal curvature actively drain into Cartan self-duality (Halo->Core mirror)?
  110.3: 3D Quantum Chaos Coupling Ramp (lambda=0.0->1.0, L=5, 125x125):
         Tests A_max/T^2% Trigger Precursor AND F_NA (Berry Holonomy) <-> T^2% Conversion Law
  110.4: Intrinsic Non-Hermitian SBM — Exact Hashimoto Non-Backtracking Matrix B (Zero Artificial Twist!)
         across Kesten-Stigum KS = 0.2 -> 5.0 (N=120, c=4.0, 5-graph ensemble)
  110.5: Dirichlet Pure-Multiplicativity RG Scale-Flow (L=3.0 -> 5.4, chi_11,13,17,19,23)
         directly against Non-Multiplicative Periodic Mod-q Nulls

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
import sys
import time
import numpy as np
from scipy.linalg import eig, logm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v2 as osv2

t0_all = time.perf_counter()

# =============================================================================
# 110.1 — 3D NS REAL-TIME MOVIE + VISCOSITY TRIGGER SWEEP + ADJOINT AUDIT
# =============================================================================
print("=" * 90)
print("110.1 — 3D NS REAL-TIME CAUSAL MOVIE + TRIGGER-FRAGILITY SWEEP + ADJOINT-BREAKING AUDIT")
print("=" * 90)


def build_advdiff_operator(u_c, nu_op, mode="skew"):
    """
    Build N_c^3 x N_c^3 Advection-Diffusion operator on periodic 3D grid.
      mode='noncons': L_pos = u_i . grad_h - nu Lap (Pass 108.2 form)
      mode='skew':    L_pos = 0.5*(u . grad_h + grad_h . u) - nu Lap (exact skew-Hermitian advection!)
    """
    Nc = u_c.shape[1]
    N_tot = Nc ** 3
    dx = 2.0 * np.pi / Nc
    L_pos = np.zeros((N_tot, N_tot), dtype=np.complex128)
    L_neg = np.zeros((N_tot, N_tot), dtype=np.complex128)
    for x in range(Nc):
        for y in range(Nc):
            for z in range(Nc):
                i = x * Nc * Nc + y * Nc + z
                L_pos[i, i] += 6.0 * nu_op / (dx ** 2)
                L_neg[i, i] += 6.0 * nu_op / (dx ** 2)
                nbrs = [
                    ((x + 1) % Nc, y, z, 0, +1.0),
                    ((x - 1) % Nc, y, z, 0, -1.0),
                    (x, (y + 1) % Nc, z, 1, +1.0),
                    (x, (y - 1) % Nc, z, 1, -1.0),
                    (x, y, (z + 1) % Nc, 2, +1.0),
                    (x, y, (z - 1) % Nc, 2, -1.0),
                ]
                for nx, ny, nz, comp, sgn in nbrs:
                    j = nx * Nc * Nc + ny * Nc + nz
                    if mode == "skew":
                        # 0.5*(u_i + u_j) * sgn / (2*dx) is EXACTLY skew-symmetric!
                        adv = sgn * 0.5 * (u_c[comp, x, y, z] + u_c[comp, nx, ny, nz]) / (2.0 * dx)
                    else:
                        adv = sgn * u_c[comp, x, y, z] / (2.0 * dx)
                    L_pos[i, j] += adv - nu_op / (dx ** 2)
                    L_neg[i, j] += -adv - nu_op / (dx ** 2)
    return L_pos, L_neg


def run_ns_movie(N_fine=24, N_coarse=6, nu_fine=0.015, nu_op=0.08, seed=1101):
    k1d = np.fft.fftfreq(N_fine, d=1.0 / N_fine)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    k2s = np.where(k2 == 0, 1.0, k2)
    deal = (np.abs(kx) < N_fine / 3.0) & (np.abs(ky) < N_fine / 3.0) & (np.abs(kz) < N_fine / 3.0)

    def proj(uh):
        kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * kdu / k2s
        uh[1] -= ky * kdu / k2s
        uh[2] -= kz * kdu / k2s
        uh[:, 0, 0, 0] = 0.0
        return uh

    rng = np.random.default_rng(seed)
    u0 = rng.normal(size=(3, N_fine, N_fine, N_fine))
    uh = np.array([np.fft.fftn(u0[i]) for i in range(3)]) * ((kmag >= 1.0) & (kmag <= 3.5))
    uh = proj(uh)
    ur = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    uh /= np.sqrt(np.mean(np.sum(ur ** 2, axis=0)))

    dt = 0.005
    step_c = N_fine // N_coarse
    snap_steps = [0, 60, 120, 180, 240, 300, 360, 420, 480]
    movie = []
    u_c_peak = None

    def rhs(u_in):
        ud = u_in * deal
        ur_l = np.array([np.fft.ifftn(ud[i]).real for i in range(3)])
        wx = np.fft.ifftn(1j * (ky * ud[2] - kz * ud[1])).real
        wy = np.fft.ifftn(1j * (kz * ud[0] - kx * ud[2])).real
        wz = np.fft.ifftn(1j * (kx * ud[1] - ky * ud[0])).real
        nlh = np.array([np.fft.fftn(ur_l[1]*wz - ur_l[2]*wy),
                        np.fft.fftn(ur_l[2]*wx - ur_l[0]*wz),
                        np.fft.fftn(ur_l[0]*wy - ur_l[1]*wx)]) * deal
        return proj(nlh) - nu_fine * k2 * u_in

    for step in range(max(snap_steps) + 1):
        if step in snap_steps:
            t_cur = step * dt
            wx = np.fft.ifftn(1j * (ky * uh[2] - kz * uh[1])).real
            wy = np.fft.ifftn(1j * (kz * uh[0] - kx * uh[2])).real
            wz = np.fft.ifftn(1j * (kx * uh[1] - ky * uh[0])).real
            ens = float(np.mean(wx**2 + wy**2 + wz**2))
            u_full = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
            u_c = u_full.reshape(3, N_coarse, step_c, N_coarse, step_c, N_coarse, step_c).mean(axis=(2, 4, 6))
            L_p, _ = build_advdiff_operator(u_c, nu_op, mode="skew")
            prof = osv2.sense_general_nonhermitian_profile(L_p)
            trig_ratio = prof["A_max"] / max(prof["T2_pct"], 1e-6)
            movie.append({
                "t": round(t_cur, 2), "Ens": round(ens, 4),
                "T2_pct": round(prof["T2_pct"], 3), "A_max": round(prof["A_max"], 3),
                "A_over_T2": round(trig_ratio, 3), "K_p90": round(prof["K_p90"], 2),
                "N_IPR": round(prof["N_IPR"], 3),
            })
            if step == 240:
                u_c_peak = u_c.copy()
        if step < max(snap_steps):
            k1 = rhs(uh)
            k2r = rhs(uh + 0.5*dt*k1)
            k3 = rhs(uh + 0.5*dt*k2r)
            k4 = rhs(uh + dt*k3)
            uh = proj(uh + (dt/6.0)*(k1 + 2*k2r + 2*k3 + k4))
    return movie, u_c_peak


ns_movie, u_c_mid = run_ns_movie()
print("\n[110.1A] 3D NS Real-Time Causal Movie (Exact Skew-Symmetric 216x216 Operator, nu_op=0.08):")
print(f"  {'t':>4s} | {'<Ens>':>7s} | {'T^2%':>7s} | {'A_max':>7s} | {'A/T^2':>7s} | {'K_p90':>8s} | {'N*IPR':>6s}")
print("  " + "-" * 62)
for r in ns_movie:
    print(f"  {r['t']:4.2f} | {r['Ens']:7.3f} | {r['T2_pct']:6.2f}% | {r['A_max']:7.2f} | {r['A_over_T2']:7.2f} | {r['K_p90']:8.2f} | {r['N_IPR']:6.2f}")

# 110.1B: Viscosity Trigger-Fragility Sweep
print("\n[110.1B] Viscosity Sweep at t=1.20 (Mapping A_max / T^2% Trigger-Fragility Inversion):")
visc_sweep = []
for nu_v in [0.02, 0.05, 0.10, 0.25, 0.60, 1.50]:
    Lp, _ = build_advdiff_operator(u_c_mid, nu_v, mode="skew")
    pr_v = osv2.sense_general_nonhermitian_profile(Lp)
    ratio_v = pr_v["A_max"] / max(pr_v["T2_pct"], 1e-6)
    visc_sweep.append({"nu": nu_v, "T2_pct": round(pr_v["T2_pct"], 3), "A_max": round(pr_v["A_max"], 3),
                       "A_over_T2": round(ratio_v, 2), "K_p90": round(pr_v["K_p90"], 2)})
    print(f"  nu={nu_v:4.2f} | T^2%={pr_v['T2_pct']:6.2f}% | A_max={pr_v['A_max']:7.2f} | A_max/T^2%={ratio_v:8.2f} | K_p90={pr_v['K_p90']:8.2f}")

# 110.1C: Adjoint-Breaking Audit (Non-Conservative vs Exact Skew vs Weakly Compressible)
print("\n[110.1C] Adjoint-Breaking Audit (+u vs -u, nu_op=0.08):")
rng_c = np.random.default_rng(11013)
phi_c = rng_c.normal(size=(6, 6, 6))
grad_phi = np.array([
    (np.roll(phi_c, -1, axis=0) - np.roll(phi_c, 1, axis=0)) / 2.0,
    (np.roll(phi_c, -1, axis=1) - np.roll(phi_c, 1, axis=1)) / 2.0,
    (np.roll(phi_c, -1, axis=2) - np.roll(phi_c, 1, axis=2)) / 2.0,
])
grad_phi *= np.sqrt(np.mean(u_c_mid**2) / max(np.mean(grad_phi**2), 1e-12))

adj_audit = {}
for label, u_use, md in [
    ("NonCons_FD_108.2", u_c_mid, "noncons"),
    ("Exact_Skew_DivFree", u_c_mid, "skew"),
    ("NonCons_Plus_5pct_Comp", u_c_mid + 0.05 * grad_phi, "noncons"),
    ("NonCons_Plus_15pct_Comp", u_c_mid + 0.15 * grad_phi, "noncons"),
]:
    Lp, Ln = build_advdiff_operator(u_use, 0.08, mode=md)
    as_d = osv2.sense_directional_asymmetry(Lp, Ln)
    adj_audit[label] = {k: round(v, 4) for k, v in as_d.items()}
    print(f"  {label:<24s} | asym_K={as_d['asym_K']:6.4f} | asym_T2={as_d['asym_T2']:6.4f} | imag_rms={as_d['imag_rms']:6.4f}")


# =============================================================================
# 110.2 — 4D SU(3) GRADIENT-FLOW / APE-SMEARING TIME MOVIE (tau = 0 -> 16)
# =============================================================================
print("\n" + "=" * 90)
print("110.2 — 4D SU(3) APE-SMEARING FLOW MOVIE (4x6^3, tau=0->16, Confined vs Deconfined)")
print("=" * 90)


def proj_su3(M):
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    det = np.linalg.det(U)
    return U / (det ** (1.0 / 3.0))


def random_su3_near_id(rng, eps=0.25):
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    # Padé/exp approximation via SVD projection
    return proj_su3(np.eye(3, dtype=np.complex128) + eps * A + 0.5 * (eps ** 2) * (A @ A))


def thermalize_su3_4d(Nt, Ns, beta, n_sweeps=14, seed=1102):
    rng = np.random.default_rng(seed)
    U = np.zeros((Nt, Ns, Ns, Ns, 4, 3, 3), dtype=np.complex128)
    for t in range(Nt):
        for x in range(Ns):
            for y in range(Ns):
                for z in range(Ns):
                    for mu in range(4):
                        U[t, x, y, z, mu] = random_su3_near_id(rng, eps=0.4 if beta < 5.7 else 0.15)
    dims = (Nt, Ns, Ns, Ns)
    # Pre-generate update pool
    pool = [random_su3_near_id(rng, eps=0.22) for _ in range(40)]
    pool = pool + [M.conj().T for M in pool]

    def shift(coord, mu, d):
        c = list(coord)
        c[mu] = (c[mu] + d) % dims[mu]
        return tuple(c)

    for _ in range(n_sweeps):
        for t in range(Nt):
            for x in range(Ns):
                for y in range(Ns):
                    for z in range(Ns):
                        pt = (t, x, y, z)
                        for mu in range(4):
                            p_mu = shift(pt, mu, +1)
                            staple = np.zeros((3, 3), dtype=np.complex128)
                            for nu in range(4):
                                if nu == mu:
                                    continue
                                p_nu = shift(pt, nu, +1)
                                p_mn = shift(pt, nu, -1)
                                p_mu_mn = shift(p_mu, nu, -1)
                                staple += U[p_mu + (nu,)] @ U[p_nu + (mu,)].conj().T @ U[pt + (nu,)].conj().T
                                staple += U[p_mu_mn + (nu,)].conj().T @ U[p_mn + (mu,)].conj().T @ U[p_mn + (nu,)]
                            U_old = U[pt + (mu,)]
                            S_old = np.real(np.trace(U_old @ staple))
                            R = pool[rng.integers(0, len(pool))]
                            U_new = R @ U_old
                            S_new = np.real(np.trace(U_new @ staple))
                            dS = (beta / 3.0) * (S_new - S_old)
                            if dS >= 0 or rng.random() < np.exp(dS):
                                U[pt + (mu,)] = U_new
    return U


def ape_smear_step(U, alpha=0.45):
    Nt, Ns = U.shape[0], U.shape[1]
    dims = (Nt, Ns, Ns, Ns)
    U_out = np.empty_like(U)

    def shift(coord, mu, d):
        c = list(coord)
        c[mu] = (c[mu] + d) % dims[mu]
        return tuple(c)

    for t in range(Nt):
        for x in range(Ns):
            for y in range(Ns):
                for z in range(Ns):
                    pt = (t, x, y, z)
                    for mu in range(4):
                        p_mu = shift(pt, mu, +1)
                        staple = np.zeros((3, 3), dtype=np.complex128)
                        for nu in range(4):
                            if nu == mu:
                                continue
                            p_nu = shift(pt, nu, +1)
                            p_mn = shift(pt, nu, -1)
                            p_mu_mn = shift(p_mu, nu, -1)
                            staple += U[p_mu + (nu,)] @ U[p_nu + (mu,)].conj().T @ U[pt + (nu,)].conj().T
                            staple += U[p_mu_mn + (nu,)].conj().T @ U[p_mn + (mu,)].conj().T @ U[p_mn + (nu,)]
                        M = (1.0 - alpha) * U[pt + (mu,)] + (alpha / 6.0) * staple.conj().T
                        U_out[pt + (mu,)] = proj_su3(M)
    return U_out


def measure_su3_cartan_flow(U):
    """Polyakov-gauge Cartan vs Off-Diagonal exact F_log = -i log(P) diagnostics."""
    Nt, Ns = U.shape[0], U.shape[1]
    dims = (Nt, Ns, Ns, Ns)

    def shift(coord, mu, d):
        c = list(coord)
        c[mu] = (c[mu] + d) % dims[mu]
        return tuple(c)

    # Compute Polyakov loop eigenbasis at each spatial site to fix Polyakov gauge locally
    V_poly = np.empty((Ns, Ns, Ns, 3, 3), dtype=np.complex128)
    for x in range(Ns):
        for y in range(Ns):
            for z in range(Ns):
                P_t = np.eye(3, dtype=np.complex128)
                for t in range(Nt):
                    P_t = P_t @ U[t, x, y, z, 0]
                _, evecs = eig(P_t)
                V_poly[x, y, z] = proj_su3(evecs)

    # Sample t=0 slice for speed & clarity (exact across all 216 spatial sites)
    off_fracs, s_cart, s_off, q2_cart, q2_off = [], [], [], [], []
    pairs_E = [(0, 1), (0, 2), (0, 3)]
    pairs_B = [(2, 3), (3, 1), (1, 2)]
    for x in range(Ns):
        for y in range(Ns):
            for z in range(Ns):
                pt = (0, x, y, z)
                V = V_poly[x, y, z]
                Vh = V.conj().T
                Fd_E, Fo_E, Fd_B, Fo_B = [], [], [], []
                for (mu, nu), target in [(p, "E") for p in pairs_E] + [(p, "B") for p in pairs_B]:
                    p_mu = shift(pt, mu, +1)
                    p_nu = shift(pt, nu, +1)
                    P = U[pt + (mu,)] @ U[p_mu + (nu,)] @ U[p_nu + (mu,)].conj().T @ U[pt + (nu,)].conj().T
                    # Rotate into Polyakov eigenbasis and take exact Lie-algebra log
                    Pg = Vh @ P @ V
                    F = -1j * logm(Pg)
                    F = 0.5 * (F + F.conj().T)
                    F -= (np.trace(F) / 3.0) * np.eye(3)
                    Fd = np.diag(np.diag(F))
                    Fo = F - Fd
                    if target == "E":
                        Fd_E.append(Fd); Fo_E.append(Fo)
                    else:
                        Fd_B.append(Fd); Fo_B.append(Fo)
                nd2 = sum(float(np.sum(np.abs(M)**2)) for M in Fd_E + Fd_B)
                no2 = sum(float(np.sum(np.abs(M)**2)) for M in Fo_E + Fo_B)
                off_fracs.append(no2 / max(nd2 + no2, 1e-12))

                eb_d = sum(float(np.real(np.trace(Fd_E[k] @ Fd_B[k]))) for k in range(3))
                eb_o = sum(float(np.real(np.trace(Fo_E[k] @ Fo_B[k]))) for k in range(3))
                e2_d = sum(float(np.sum(np.abs(M)**2)) for M in Fd_E)
                b2_d = sum(float(np.sum(np.abs(M)**2)) for M in Fd_B)
                e2_o = sum(float(np.sum(np.abs(M)**2)) for M in Fo_E)
                b2_o = sum(float(np.sum(np.abs(M)**2)) for M in Fo_B)
                s_cart.append(2.0 * abs(eb_d) / max(e2_d + b2_d, 1e-12))
                s_off.append(2.0 * abs(eb_o) / max(e2_o + b2_o, 1e-12))
                q2_cart.append(eb_d ** 2)
                q2_off.append(eb_o ** 2)

    return {
        "offdiag_pct": round(100.0 * float(np.mean(off_fracs)), 2),
        "S_cartan": round(float(np.mean(s_cart)), 4),
        "S_offdiag": round(float(np.mean(s_off)), 4),
        "S_ratio": round(float(np.mean(s_cart)) / max(float(np.mean(s_off)), 1e-12), 3),
        "q2_cart_share_pct": round(100.0 * float(np.sum(q2_cart)) / max(float(np.sum(q2_cart) + np.sum(q2_off)), 1e-12), 2),
    }


su3_flow_res = {}
for phase_name, beta_v, sd in [("Confined_b5.4", 5.4, 11021), ("Deconfined_b6.0", 6.0, 11022)]:
    U_cur = thermalize_su3_4d(4, 6, beta_v, n_sweeps=14, seed=sd)
    rows = []
    print(f"\n  [{phase_name}]")
    print(f"    {'tau':>3s} | {'OffDiag%':>8s} | {'S_Cartan':>8s} | {'S_OffDiag':>9s} | {'S_C/S_O':>7s} | {'q2_Cart%':>8s}")
    print("    " + "-" * 58)
    for tau in range(13):
        if tau in (0, 1, 2, 4, 8, 12):
            m = measure_su3_cartan_flow(U_cur)
            m["tau"] = tau
            rows.append(m)
            print(f"    {tau:3d} | {m['offdiag_pct']:7.2f}% | {m['S_cartan']:8.4f} | {m['S_offdiag']:9.4f} | {m['S_ratio']:6.2f}x | {m['q2_cart_share_pct']:7.2f}%")
        if tau < 12:
            U_cur = ape_smear_step(U_cur, alpha=0.45)
    su3_flow_res[phase_name] = rows


# =============================================================================
# 110.3 — 3D QUANTUM CHAOS COUPLING RAMP (A_max/T^2% PRECURSOR & F_NA <-> T^2%)
# =============================================================================
print("\n" + "=" * 90)
print("110.3 — 3D QUANTUM CHAOS RAMP (L=5, 125x125): TRIGGER PRECURSOR & BERRY HOLONOMY CONVERSION")
print("=" * 90)


def build_3d_qchaos_H(L, lam_chaos, twist_x=0.0, twist_y=0.0, g_im=0.0, seed=1103):
    """
    3D LxLxL tight-binding Hamiltonian interpolating from:
      lam=0: clean integrable 3D torus + mild diagonal potential
      lam=1: strongly chaotic 3D system with Peierls magnetic flux + random-bond/onsite mixing
    """
    rng = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    onsite = rng.uniform(-1.5, 1.5, size=N)
    # Random Hermitian GOE/GUE perturbation inside local 3D neighborhood
    rand_b = rng.normal(size=(N, 3)) + 1j * rng.normal(size=(N, 3))
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                H[i, i] = (0.3 + 1.2 * lam_chaos) * onsite[i]
                # x-hop with Peierls phase + non-Hermitian twist g_im
                jx = ((x + 1) % L) * L * L + y * L + z
                tx = -1.0 * np.exp(1j * (twist_x / L) + (g_im / L))
                tx_b = -1.0 * np.exp(-1j * (twist_x / L) - (g_im / L))
                c_x = lam_chaos * 0.45 * rand_b[i, 0]
                H[i, jx] += tx + c_x
                H[jx, i] += tx_b + np.conj(c_x)
                # y-hop with magnetic flux + twist_y
                jy = x * L * L + ((y + 1) % L) * L + z
                phi_y = 2.0 * np.pi * lam_chaos * 0.27 * x + twist_y / L
                ty = -1.0 * np.exp(1j * phi_y)
                c_y = lam_chaos * 0.45 * rand_b[i, 1]
                H[i, jy] += ty + c_y
                H[jy, i] += np.conj(ty + c_y)
                # z-hop with magnetic flux
                jz = x * L * L + y * L + ((z + 1) % L)
                phi_z = 2.0 * np.pi * lam_chaos * 0.31 * y
                tz = -1.0 * np.exp(1j * phi_z)
                c_z = lam_chaos * 0.45 * rand_b[i, 2]
                H[i, jz] += tz + c_z
                H[jz, i] += np.conj(tz + c_z)
    return H


def berry_holonomy_loop(L, lam_chaos, sub_k=4, dtheta=0.12, seed=1103):
    """Non-Abelian Wilson loop F_NA around a small (theta_x, theta_y) plaquette for middle sub_k states."""
    N = L ** 3
    mid = N // 2 - sub_k // 2
    pts = [(0.0, 0.0), (dtheta, 0.0), (dtheta, dtheta), (0.0, dtheta)]
    frames = []
    for tx, ty in pts:
        H = build_3d_qchaos_H(L, lam_chaos, twist_x=tx, twist_y=ty, g_im=0.0, seed=seed)
        _, v = np.linalg.eigh(H)
        frames.append(v[:, mid:mid + sub_k])
    W = np.eye(sub_k, dtype=np.complex128)
    for k in range(4):
        M = frames[k].conj().T @ frames[(k + 1) % 4]
        u, _, vh = np.linalg.svd(M)
        W = W @ (u @ vh)
    return float(np.linalg.norm(W - np.eye(sub_k), 'fro') / (dtheta ** 2))


qch_rows = []
print(f"  {'lam':>5s} | {'T^2%':>7s} | {'A_max':>7s} | {'A/T^2':>7s} | {'K_p90':>7s} | {'N*IPR':>6s} | {'F_NA':>8s}")
print("  " + "-" * 66)
for lam in [0.00, 0.05, 0.15, 0.30, 0.50, 0.75, 1.00]:
    Hi_q = build_3d_qchaos_H(5, lam, g_im=1.2, seed=1103)
    pq = osv2.sense_general_nonhermitian_profile(Hi_q)
    fna = berry_holonomy_loop(5, lam, sub_k=4, dtheta=0.12, seed=1103)
    rat = pq["A_max"] / max(pq["T2_pct"], 1e-6)
    row = {
        "lambda": lam, "T2_pct": round(pq["T2_pct"], 4), "A_max": round(pq["A_max"], 3),
        "A_over_T2": round(rat, 2), "K_p90": round(pq["K_p90"], 3),
        "N_IPR": round(pq["N_IPR"], 3), "F_NA": round(fna, 3),
    }
    qch_rows.append(row)
    print(f"  {lam:5.2f} | {pq['T2_pct']:6.3f}% | {pq['A_max']:7.2f} | {rat:7.2f} | {pq['K_p90']:7.2f} | {pq['N_IPR']:6.2f} | {fna:8.2f}")


# =============================================================================
# 110.4 — INTRINSIC NON-HERMITIAN SBM: EXACT HASHIMOTO NON-BACKTRACKING MATRIX B
# =============================================================================
print("\n" + "=" * 90)
print("110.4 — INTRINSIC NON-HERMITIAN SBM: HASHIMOTO NON-BACKTRACKING MATRIX B (ZERO ARTIFICIAL TWIST)")
print("=" * 90)


def build_sbm_hashimoto(N, c_avg, lam_ks, seed=42):
    rng = np.random.default_rng(seed)
    diff = min(2.0 * np.sqrt(max(c_avg * lam_ks, 0.0)), 1.95 * c_avg)
    a = c_avg + 0.5 * diff
    b = c_avg - 0.5 * diff
    p_in = min(a / N, 0.95)
    p_out = min(b / N, 0.95)
    half = N // 2
    comm = np.zeros(N, dtype=int)
    comm[half:] = 1
    same = (comm[:, None] == comm[None, :])
    P = np.where(same, p_in, p_out)
    R_mat = rng.random((N, N))
    edges_u = np.argwhere(np.triu(R_mat < P, k=1))
    # Directed edges (u -> v) and (v -> u)
    dir_edges = []
    for u, v in edges_u:
        dir_edges.append((int(u), int(v)))
        dir_edges.append((int(v), int(u)))
    m2 = len(dir_edges)
    B = np.zeros((m2, m2), dtype=np.float64)
    # Build adjacency list of outgoing edge indices per vertex
    out_by_v = [[] for _ in range(N)]
    for idx, (u, v) in enumerate(dir_edges):
        out_by_v[u].append((idx, v))
    for i_e, (u, v) in enumerate(dir_edges):
        for j_e, x in out_by_v[v]:
            if x != u:
                B[i_e, j_e] = 1.0
    sigma_true = np.where(comm == 0, 1.0, -1.0) / np.sqrt(N)
    return B, dir_edges, sigma_true


hash_res = {}
N_h, c_h, n_ens_h = 120, 4.0, 5
print(f"  (N={N_h}, c={c_h}, bulk circle sqrt(c)={np.sqrt(c_h):.2f}, {n_ens_h}-graph ensemble)")
print(f"  {'KS':>4s} | {'Re(lam2)':>8s} | {'|Im(l2)|':>8s} | {'Mode-2 K_2':>10s} | {'Bulk K_med':>10s} | {'K2/Kmed':>8s} | {'|<sig,v2>|':>10s}")
print("  " + "-" * 76)
for ks in [0.2, 0.6, 1.0, 1.5, 2.5, 5.0]:
    rl2, il2, k2_l, km_l, ov_l = [], [], [], [], []
    for ei in range(n_ens_h):
        B, dir_e, sig = build_sbm_hashimoto(N_h, c_h, ks, seed=110400 + int(ks * 100) + ei)
        w, vl, vr = eig(B, left=True, right=True)
        # Sort by descending Re(w) — index 0 is Perron mode (~c), index 1 is community mode lambda_2!
        order = np.argsort(-np.real(w))
        w = w[order]; vl = vl[:, order]; vr = vr[:, order]
        vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
        vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
        ov_bi = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
        K_all = 1.0 / (ov_bi ** 2)

        rl2.append(float(np.real(w[1])))
        il2.append(float(abs(np.imag(w[1]))))
        k2_l.append(float(K_all[1]))
        km_l.append(float(np.median(K_all)))
        # Project directed edge eigenvector onto vertices by summing incoming edges to v
        v_node = np.zeros(N_h, dtype=np.complex128)
        for idx_e, (_, v_to) in enumerate(dir_e):
            v_node[v_to] += vr_n[idx_e, 1]
        v_node /= max(np.linalg.norm(v_node), 1e-15)
        ov_l.append(float(abs(np.vdot(sig, v_node))))

    m_rl2, m_il2 = float(np.mean(rl2)), float(np.mean(il2))
    m_k2, m_km = float(np.median(k2_l)), float(np.median(km_l))
    m_ov = float(np.mean(ov_l))
    hash_res[f"KS={ks}"] = {
        "Re_lam2": round(m_rl2, 3), "Im_lam2": round(m_il2, 3),
        "K2_med": round(m_k2, 3), "K_bulk_med": round(m_km, 3),
        "K2_over_Kbulk": round(m_k2 / max(m_km, 1e-12), 3),
        "overlap": round(m_ov, 3),
    }
    print(f"  {ks:4.1f} | {m_rl2:8.3f} | {m_il2:8.3f} | {m_k2:10.2f} | {m_km:10.2f} | {m_k2/max(m_km,1e-12):7.2f}x | {m_ov:10.3f}")


# =============================================================================
# 110.5 — DIRICHLET PURE-MULTIPLICATIVITY RG SCALE-FLOW (vs. PERIODIC MOD-q NULL)
# =============================================================================
print("\n" + "=" * 90)
print("110.5 — DIRICHLET PURE-MULTIPLICATIVITY RG FLOW (L=3.0->5.4 vs. NON-MULT PERIODIC MOD-q NULL)")
print("=" * 90)


def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]


def build_weil_from_primes(M_dim, L, primes, chi_fn):
    max_n = int(np.exp(2.0 * L))
    xs, ws = [], []
    for p in primes:
        p_int = int(p)
        c1 = float(chi_fn(p_int))
        if c1 == 0.0:
            continue
        lp = np.log(float(p_int))
        pm, m, cm = p_int, 1, c1
        while pm <= max_n:
            xs.append(m * lp); ws.append(cm * lp / (pm ** 0.5))
            pm *= p_int; m += 1; cm *= c1
    xs = np.array(xs, dtype=np.float64); ws = np.array(ws, dtype=np.float64)
    k_vals = np.arange(0, 2 * M_dim + 1, dtype=np.float64)
    c = np.cos(np.outer(k_vals * (np.pi / (2.0 * L)), xs)) @ ws
    ii, jj = np.meshgrid(np.arange(M_dim), np.arange(M_dim), indexing='ij')
    Q = -(c[np.abs(ii - jj)] + c[ii + jj + 2])
    e0 = np.linalg.eigvalsh(Q)
    return ((Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)).astype(np.complex128)


def build_momentum_shift(M_dim):
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    return J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))


def make_legendre(q):
    def fn(p):
        r = p % q
        if r == 0:
            return 0
        return 1 if pow(r, (q - 1) // 2, q) == 1 else -1
    return fn


M_w = 64
J_w = build_momentum_shift(M_w)
big_qs = [11, 13, 17, 19, 23]
L_grid = [3.0, 3.8, 4.6, 5.4]
mult_rg_rows = []
print(f"  {'L':>4s} | {'#Primes':>7s} | {'Stouffer Z(T^2%) vs Per-q':>25s} | {'Stouffer Z(dPhi) vs Per-q':>25s}")
print("  " + "-" * 72)

for L_v in L_grid:
    pr = sieve_primes(int(np.exp(2.0 * L_v)))
    zt_l, zp_l = [], []
    for qi, q in enumerate(big_qs):
        fn = make_legendre(q)
        Q0 = build_weil_from_primes(M_w, L_v, pr, fn)
        Hi = Q0 + 0.5j * J_w
        t2_0 = osv2.sense_schur_gram_anatomy(Hi)["T2_pct"]
        dp_0 = osv2.sense_petermann_and_angle(Q0, Q0 + 0.5 * J_w, Hi, 0.5)["dphi_deg"]
        true_tbl = [fn(r) for r in range(1, q)]
        base_res = np.array([1] * ((q - 1) // 2) + [-1] * ((q - 1) // 2), dtype=int)
        pt_l, pp_l = [], []
        for k in range(16):
            rs = np.random.default_rng(110500 + int(L_v * 100) + qi * 1000 + k)
            for _ in range(50):
                cand = rs.permutation(base_res)
                if not (np.array_equal(cand, true_tbl) or np.array_equal(cand, -np.array(true_tbl))):
                    break
            tbl = [0] + cand.tolist()
            Qp = build_weil_from_primes(M_w, L_v, pr, lambda p, t=tbl, m=q: t[p % m])
            Hip = Qp + 0.5j * J_w
            pt_l.append(osv2.sense_schur_gram_anatomy(Hip)["T2_pct"])
            pp_l.append(osv2.sense_petermann_and_angle(Qp, Qp + 0.5 * J_w, Hip, 0.5)["dphi_deg"])
        zt_l.append(float((t2_0 - np.mean(pt_l)) / max(np.std(pt_l), 1e-12)))
        zp_l.append(float((dp_0 - np.mean(pp_l)) / max(np.std(pp_l), 1e-12)))
    st_t = float(np.sum(zt_l) / np.sqrt(len(zt_l)))
    st_p = float(np.sum(zp_l) / np.sqrt(len(zp_l)))
    mult_rg_rows.append({"L": L_v, "n_primes": int(len(pr)), "stouffer_Z_T2": round(st_t, 3), "stouffer_Z_dPhi": round(st_p, 3)})
    print(f"  {L_v:4.1f} | {len(pr):7d} | {st_t:+25.2f} | {st_p:+25.2f}")

sf_t = osv2.sense_scale_flow([r["L"] for r in mult_rg_rows], [r["stouffer_Z_T2"] for r in mult_rg_rows])
sf_p = osv2.sense_scale_flow([r["L"] for r in mult_rg_rows], [r["stouffer_Z_dPhi"] for r in mult_rg_rows])
print(f"  RG Trend vs Periodic-Mod-q: T^2% slope={sf_t['slope']:+.3f} (R^2={sf_t['r2']:.3f}, mono={sf_t['monotonic']}) | "
      f"dPhi slope={sf_p['slope']:+.3f} (R^2={sf_p['r2']:.3f}, mono={sf_p['monotonic']})")

elapsed = time.perf_counter() - t0_all
out = {
    "pass": 110, "elapsed_s": round(elapsed, 2),
    "110_1A_ns_movie": ns_movie, "110_1B_visc_sweep": visc_sweep, "110_1C_adjoint_audit": adj_audit,
    "110_2_su3_flow": su3_flow_res,
    "110_3_qchaos_ramp": qch_rows,
    "110_4_sbm_hashimoto": hash_res,
    "110_5_dirichlet_mult_rg": {"rows": mult_rg_rows, "rg_T2": sf_t, "rg_dPhi": sf_p},
}
out_path = os.path.join(SCRIPT_DIR, "pass110_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 110 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
