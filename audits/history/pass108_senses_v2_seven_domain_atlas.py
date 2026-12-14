#!/usr/bin/env python3
"""
Pass 108: Awakening Senses #10–#12 & The Complete Seven-Domain Operator Atlas —
  108.1: Domain #7 (Sparse Random Graphs / SBM across Kesten-Stigum lambda_KS = 0.3..5.0)
         with Sense #10 Scale-Flow (N = 80, 160, 240)
  108.2: Global N x N 3D Navier-Stokes Advection-Diffusion Operator (L_adv = u.grad - nu*lap,
         216x216) vs. Local 3x3 Shear Halo vs. Dirichlet Weil & GUE + Sense #11 Asymmetry
  108.3: Sense #10 Scale-Flow Deepening on 5 Real Primitive Dirichlet Characters
         (chi_3, chi_4, chi_5, chi_7, chi_8) across L = 3.0 -> 5.4 (~5,000 primes)
  108.4: Sense #12 Live SEVEN-DOMAIN Operator Atlas (All 7 Orthogonal Domains on Equal N x N Footing!)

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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v2 as osv2

t0_global = time.perf_counter()

# =============================================================================
# 108.1 — DOMAIN #7: STOCHASTIC BLOCK MODEL (SBM) ACROSS KS TRANSITION + SCALE-FLOW
# =============================================================================
print("=" * 82)
print("108.1 — DOMAIN #7: SBM ACROSS KESTEN-STIGUM TRANSITION + SENSE #10 SCALE-FLOW")
print("=" * 82)

def build_sbm_bethe_hessian(N, c_avg, lam_ks, g=1.0, seed=42):
    """
    2-community Stochastic Block Model with average degree c_avg and KS SNR lam_ks = (a-b)^2 / (2*(a+b)).
    Returns Hermitian Bethe-Hessian H0 = (r^2 - 1)I - r A + D (with r = sqrt(c_avg)) and
    directed non-Hermitian twist Hi applying e^{+g/N} on edges from community 0->1 / i<j and e^{-g/N} reverse.
    """
    r_rng = np.random.default_rng(seed)
    # Solve a + b = 2*c_avg, (a - b)^2 = 4*c_avg*lam_ks => a - b = 2*sqrt(c_avg*lam_ks)
    diff = min(2.0 * np.sqrt(max(c_avg * lam_ks, 0.0)), 1.95 * c_avg)
    a = c_avg + 0.5 * diff
    b = c_avg - 0.5 * diff
    p_in = min(a / N, 0.95)
    p_out = min(b / N, 0.95)
    half = N // 2
    A = np.zeros((N, N), dtype=np.float64)
    # Upper triangle sampling
    R_mat = r_rng.random((N, N))
    comm = np.zeros(N, dtype=int)
    comm[half:] = 1
    same = (comm[:, None] == comm[None, :])
    P = np.where(same, p_in, p_out)
    edges = np.triu(R_mat < P, k=1)
    A = (edges | edges.T).astype(np.float64)
    deg = np.sum(A, axis=1)
    r_bh = np.sqrt(max(c_avg, 1.1))
    H0 = ((r_bh ** 2 - 1.0) * np.eye(N) - r_bh * A + np.diag(deg)).astype(np.complex128)
    # Non-Hermitian asymmetric edge-flow twist along index direction (i < j forward, i > j backward)
    # Scale twist by 1/sqrt(N) so perturbation stays O(1) across N
    twist_scale = g / np.sqrt(N)
    A_dir = np.triu(A, 1) * np.exp(twist_scale) + np.tril(A, -1) * np.exp(-twist_scale)
    Hi = ((r_bh ** 2 - 1.0) * np.eye(N) - r_bh * A_dir + np.diag(deg)).astype(np.complex128)
    return H0, Hi

sbm_res = {}
for lam_ks in [0.3, 1.0, 2.5, 5.0]:
    N_list = [80, 140, 200]
    t2_list, k_list, nipr_list = [], [], []
    for N_g in N_list:
        H0, Hi = build_sbm_bethe_hessian(N_g, c_avg=6.0, lam_ks=lam_ks, g=1.5, seed=1080 + N_g)
        prof = osv2.sense_general_nonhermitian_profile(Hi)
        t2_list.append(prof["T2_pct"]); k_list.append(prof["K_p90"]); nipr_list.append(prof["N_IPR"])
    sf_k = osv2.sense_scale_flow(N_list, k_list)
    sf_t = osv2.sense_scale_flow(N_list, t2_list)
    sbm_res[f"KS={lam_ks}"] = {
        "N200_profile": {"T2_pct": t2_list[-1], "K_p90": k_list[-1], "N_IPR": nipr_list[-1]},
        "scale_flow_K": sf_k, "scale_flow_T2": sf_t
    }
    print(f"  SBM KS={lam_ks:3.1f}: N=80->200 K_p90={[round(x,2) for x in k_list]} (slope={sf_k['slope']:+.4f}) | "
          f"T^2%={[round(x,2) for x in t2_list]} | N*IPR(200)={nipr_list[-1]:.2f}")

# =============================================================================
# 108.2 — GLOBAL N x N 3D NS ADVECTION-DIFFUSION OPERATOR (216 x 216) + SENSE #11
# =============================================================================
print("\n" + "=" * 82)
print("108.2 — GLOBAL 216x216 3D NS ADVECTION-DIFFUSION OPERATOR vs. WEIL & GUE")
print("=" * 82)

# Evolve isotropic 24^3 3D NS to peak turbulence, coarse-grain velocity u onto 6^3 (216 sites),
# and build exact 216x216 non-Hermitian advection-diffusion operator L_adv = u . grad - nu * Laplacian!
def build_global_ns_advection_op(N_fine=24, N_coarse=6, nu_fine=0.015, nu_op=0.08, seed=1082):
    k1d = np.fft.fftfreq(N_fine, d=1.0 / N_fine)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    k2s = np.where(k2 == 0, 1.0, k2)
    deal = (np.abs(kx) < N_fine / 3.0) & (np.abs(ky) < N_fine / 3.0) & (np.abs(kz) < N_fine / 3.0)

    def proj(uh):
        kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * kdu / k2s; uh[1] -= ky * kdu / k2s; uh[2] -= kz * kdu / k2s
        uh[:, 0, 0, 0] = 0.0
        return uh

    r_ns = np.random.default_rng(seed)
    u0 = r_ns.normal(size=(3, N_fine, N_fine, N_fine))
    uh = np.array([np.fft.fftn(u0[i]) for i in range(3)]) * ((kmag >= 1.0) & (kmag <= 3.5))
    uh = proj(uh)
    ur = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    uh /= np.sqrt(np.mean(np.sum(ur ** 2, axis=0)))
    dt = 0.005
    for _ in range(200):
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
        k1 = rhs(uh); k2r = rhs(uh + 0.5*dt*k1); k3 = rhs(uh + 0.5*dt*k2r); k4 = rhs(uh + dt*k3)
        uh = proj(uh + (dt/6.0)*(k1 + 2*k2r + 2*k3 + k4))

    # Coarse-grain velocity onto N_coarse^3 by block-averaging
    u_full = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    step = N_fine // N_coarse
    u_c = u_full.reshape(3, N_coarse, step, N_coarse, step, N_coarse, step).mean(axis=(2, 4, 6))

    # Build 216x216 finite-difference Advection-Diffusion operator L_adv = u . grad - nu_op * Lap
    N_tot = N_coarse ** 3
    dx = 2.0 * np.pi / N_coarse
    L_pos = np.zeros((N_tot, N_tot), dtype=np.complex128)
    L_neg = np.zeros((N_tot, N_tot), dtype=np.complex128)
    for x in range(N_coarse):
        for y in range(N_coarse):
            for z in range(N_coarse):
                i = x * N_coarse * N_coarse + y * N_coarse + z
                L_pos[i, i] += 6.0 * nu_op / (dx ** 2)
                L_neg[i, i] += 6.0 * nu_op / (dx ** 2)
                ux, uy, uz = u_c[0, x, y, z], u_c[1, x, y, z], u_c[2, x, y, z]
                nbrs = [
                    (((x + 1) % N_coarse) * N_coarse**2 + y * N_coarse + z, +ux),
                    (((x - 1) % N_coarse) * N_coarse**2 + y * N_coarse + z, -ux),
                    (x * N_coarse**2 + ((y + 1) % N_coarse) * N_coarse + z, +uy),
                    (x * N_coarse**2 + ((y - 1) % N_coarse) * N_coarse + z, -uy),
                    (x * N_coarse**2 + y * N_coarse + ((z + 1) % N_coarse), +uz),
                    (x * N_coarse**2 + y * N_coarse + ((z - 1) % N_coarse), -uz),
                ]
                for j, u_dir in nbrs:
                    # Centered advection u/(2dx) - diffusion nu/dx^2
                    L_pos[i, j] += u_dir / (2.0 * dx) - nu_op / (dx ** 2)
                    L_neg[i, j] += -u_dir / (2.0 * dx) - nu_op / (dx ** 2)
    return L_pos, L_neg

L_ns_turb_p, L_ns_turb_n = build_global_ns_advection_op(nu_op=0.08, seed=1082)
L_ns_visc_p, L_ns_visc_n = build_global_ns_advection_op(nu_op=0.60, seed=1082)
prof_ns_global_turb = osv2.sense_general_nonhermitian_profile(L_ns_turb_p)
prof_ns_global_visc = osv2.sense_general_nonhermitian_profile(L_ns_visc_p)
asym_ns_global = osv2.sense_directional_asymmetry(L_ns_turb_p, L_ns_turb_n)
print(f"  Global 216x216 3D NS Adv-Diff (High-Re nu=0.08): T^2={prof_ns_global_turb['T2_pct']:.2f}% | "
      f"Cross/G={prof_ns_global_turb['Cross_G']:.3f} | K_p90={prof_ns_global_turb['K_p90']:.2f} | "
      f"A_max={prof_ns_global_turb['A_max']:.2f} | N*IPR={prof_ns_global_turb['N_IPR']:.2f}")
print(f"  Global 216x216 3D NS Adv-Diff (Viscous nu=0.60): T^2={prof_ns_global_visc['T2_pct']:.2f}% | "
      f"Cross/G={prof_ns_global_visc['Cross_G']:.3f} | K_p90={prof_ns_global_visc['K_p90']:.2f} | "
      f"A_max={prof_ns_global_visc['A_max']:.2f} | N*IPR={prof_ns_global_visc['N_IPR']:.2f}")
print(f"  Sense #11 Directional Asymmetry (+u vs -u): asym_K={asym_ns_global['asym_K']:.3f}, "
      f"asym_T2={asym_ns_global['asym_T2']:.3f}, imag_rms={asym_ns_global['imag_rms']:.3f}")

# =============================================================================
# 108.3 — SENSE #10 SCALE-FLOW ON 5 REAL PRIMITIVE DIRICHLET CHARACTERS (L=3.0 -> 5.4)
# =============================================================================
print("\n" + "=" * 82)
print("108.3 — SENSE #10 SCALE-FLOW ON 5 DIRICHLET CHARACTERS (chi_3,4,5,7,8; L=3.0->5.4)")
print("=" * 82)

def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]

def build_weil_from_primes(M_dim, L, primes, chi_fn=None):
    max_n = int(np.exp(2.0 * L))
    xs, ws = [], []
    for p in primes:
        p_int = int(p)
        lp = np.log(float(p_int))
        c1 = 1.0 if chi_fn is None else float(chi_fn(p_int))
        if c1 == 0.0:
            continue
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

# 5 real primitive quadratic Dirichlet characters (Kronecker/Legendre symbols)
def chi3(p): return 0 if p % 3 == 0 else (1 if p % 3 == 1 else -1)
def chi4(p): return 0 if p % 2 == 0 else (1 if p % 4 == 1 else -1)
def chi5(p): return 0 if p % 5 == 0 else (1 if p % 5 in (1, 4) else -1)
def chi7(p): return 0 if p % 7 == 0 else (1 if p % 7 in (1, 2, 4) else -1)
def chi8(p): return 0 if p % 2 == 0 else (1 if p % 8 in (1, 7) else -1)

chars5 = [("chi3", chi3), ("chi4", chi4), ("chi5", chi5), ("chi7", chi7), ("chi8", chi8)]
M_w = 64
J_w = build_momentum_shift(M_w)
L_vals = [3.0, 3.8, 4.6, 5.4]
dir5_rows = []

print(f"  {'L':>4s} | {'#Primes':>7s} | {'5-Char mean z(T^2%)':>19s} | {'5-Char mean z(dPhi)':>19s} | {'Combined Stouffer Z(dPhi)':>25s}")
print("  " + "-" * 84)
for L_v in L_vals:
    pr = sieve_primes(int(np.exp(2.0 * L_v)))
    zt_all, zp_all = [], []
    for cname, fn in chars5:
        Q0 = build_weil_from_primes(M_w, L_v, pr, chi_fn=fn)
        Hi = Q0 + 0.5j * J_w
        s_c = osv2.sense_petermann_and_angle(Q0, Q0 + 0.5 * J_w, Hi, 0.5)
        sc_c = osv2.sense_schur_gram_anatomy(Hi)
        signs = np.array([fn(int(p)) for p in pr])
        nz = np.nonzero(signs != 0)[0]
        sh_t, sh_p = [], []
        for i in range(16):
            rs = np.random.default_rng(108500 + int(L_v * 100) + i + hash(cname) % 500)
            perm = signs.copy(); perm[nz] = rs.permutation(signs[nz])
            sm = {int(p): int(s) for p, s in zip(pr, perm)}
            Qs = build_weil_from_primes(M_w, L_v, pr, chi_fn=lambda p, m=sm: m[p])
            His = Qs + 0.5j * J_w
            sh_t.append(osv2.sense_schur_gram_anatomy(His)["T2_pct"])
            sh_p.append(osv2.sense_petermann_and_angle(Qs, Qs + 0.5 * J_w, His, 0.5)["dphi_deg"])
        zt_all.append((sc_c["T2_pct"] - np.mean(sh_t)) / max(np.std(sh_t), 1e-12))
        zp_all.append((s_c["dphi_deg"] - np.mean(sh_p)) / max(np.std(sh_p), 1e-12))
    stouffer_p = float(np.sum(zp_all) / np.sqrt(len(zp_all)))
    stouffer_t = float(np.sum(zt_all) / np.sqrt(len(zt_all)))
    dir5_rows.append({
        "L": L_v, "n_primes": int(len(pr)),
        "mean_z_T2": float(np.mean(zt_all)), "mean_z_dPhi": float(np.mean(zp_all)),
        "stouffer_Z_T2": stouffer_t, "stouffer_Z_dPhi": stouffer_p
    })
    print(f"  {L_v:4.1f} | {len(pr):7d} | {np.mean(zt_all):+18.2f}s | {np.mean(zp_all):+18.2f}s | {stouffer_p:+24.2f}s")

sf_dir_dphi = osv2.sense_scale_flow(L_vals, [r["mean_z_dPhi"] for r in dir5_rows])
sf_dir_t2 = osv2.sense_scale_flow(L_vals, [r["mean_z_T2"] for r in dir5_rows])
print(f"  Sense #10 RG Scale-Flow: d(z_dPhi)/dL = {sf_dir_dphi['slope']:+.3f} (R^2={sf_dir_dphi['r2']:.3f}, mono={sf_dir_dphi['monotonic']}) | "
      f"d(z_T2)/dL = {sf_dir_t2['slope']:+.3f} (R^2={sf_dir_t2['r2']:.3f})")

# =============================================================================
# 108.4 — SENSE #12 LIVE SEVEN-DOMAIN OPERATOR ATLAS (ALL GLOBAL N x N OPERATORS!)
# =============================================================================
print("\n" + "=" * 82)
print("108.4 — SENSE #12 LIVE SEVEN-DOMAIN OPERATOR ATLAS (ALL GLOBAL N x N OPERATORS)")
print("=" * 82)

# Build quick global N x N representatives for all 7 domains!
def build_and3d(L, W, g=1.5):
    r = np.random.default_rng(1081); N = L**3; H = np.zeros((N, N), dtype=np.complex128)
    np.fill_diagonal(H, r.uniform(-W/2, W/2, size=N))
    fx, bx = np.exp(g/L), np.exp(-g/L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x*L*L + y*L + z
                H[i, ((x+1)%L)*L*L + y*L + z] -= fx; H[((x+1)%L)*L*L + y*L + z, i] -= bx
                H[i, x*L*L + ((y+1)%L)*L + z] -= 1.0; H[x*L*L + ((y+1)%L)*L + z, i] -= 1.0
                H[i, x*L*L + y*L + ((z+1)%L)] -= 1.0; H[x*L*L + y*L + ((z+1)%L), i] -= 1.0
    return H

def build_sg2d(L, p_af, g=1.5):
    r = np.random.default_rng(1082); N = L*L; H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g/L), np.exp(-g/L)
    sx = np.where(r.random((L, L)) < p_af, -1.0, 1.0); sy = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    for x in range(L):
        for y in range(L):
            i = x*L + y; jx = ((x+1)%L)*L + y; jy = x*L + ((y+1)%L)
            H[i, jx] -= sx[x,y]*fx; H[jx, i] -= sx[x,y]*bx
            H[i, jy] -= sy[x,y]; H[jy, i] -= sy[x,y]
            H[i,i] += 2.0; H[jx,jx] += 1.0; H[jy,jy] += 1.0
    return H

def build_qc3d(L, lam, g=1.5):
    r = np.random.default_rng(1083); N = L**3; H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g/L), np.exp(-g/L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x*L*L + y*L + z; ux, uy, uz = 2*np.pi*x/L, 2*np.pi*y/L, 2*np.pi*z/L
                H[i,i] = lam*(3*np.cos(ux)*np.cos(uy)*np.cos(uz) + 2.5*np.sin(2*ux+uy-uz) + 2*r.uniform(-1,1))
                H[i, ((x+1)%L)*L*L + y*L + z] -= fx; H[((x+1)%L)*L*L + y*L + z, i] -= bx
                H[i, x*L*L + ((y+1)%L)*L + z] -= 1.0; H[x*L*L + ((y+1)%L)*L + z, i] -= 1.0
                H[i, x*L*L + y*L + ((z+1)%L)] -= 1.0; H[x*L*L + y*L + ((z+1)%L), i] -= 1.0
    return H

# Quick 4D SU(3) 4x6^3 slice
def su3_slice_quick(beta, hot, sd, g=1.5):
    r = np.random.default_rng(sd)
    Nt, Ns = 4, 6
    U = np.zeros((Nt, Ns, Ns, Ns, 4, 3, 3), dtype=np.complex128)
    U[..., 0, 0] = U[..., 1, 1] = U[..., 2, 2] = 1.0
    def rsu3(eps):
        X = (r.normal(size=(3,3)) + 1j*r.normal(size=(3,3))) * eps
        A = 0.5*(X - X.conj().T); A -= np.trace(A)/3*np.eye(3)
        u, _, vh = np.linalg.svd(np.eye(3)+A+0.5*A@A); M = u@vh
        return M / (np.linalg.det(M)**(1/3))
    if hot:
        for idx in np.ndindex(Nt, Ns, Ns, Ns, 4): U[idx] = rsu3(1.2)
    pool = np.array([rsu3(0.25 if beta > 5.8 else 0.40) for _ in range(128)])
    t, x, y, z = np.indices((Nt, Ns, Ns, Ns))
    for _ in range(25):
        for mu in range(4):
            for par in (0, 1):
                st = np.zeros((Nt, Ns, Ns, Ns, 3, 3), dtype=np.complex128)
                for nu in range(4):
                    if nu == mu: continue
                    Un_pm = np.roll(U[:,:,:,:,nu], -1, axis=mu)
                    Um_pn = np.roll(U[:,:,:,:,mu], -1, axis=nu)
                    Un_0 = U[:,:,:,:,nu]
                    st += np.einsum('...ij,...kj,...lk->...il', Un_pm, Um_pn.conj(), Un_0.conj())
                    st += np.einsum('...ji,...kj,...kl->...il', np.roll(Un_pm,1,axis=nu).conj(), np.roll(U[:,:,:,:,mu],1,axis=nu).conj(), np.roll(Un_0,1,axis=nu))
                mk = ((t+x+y+z)%2 == par)
                Uo = U[:,:,:,:,mu][mk]; Sl = st[mk]
                Un = np.einsum('nij,njk->nik', pool[r.integers(0, len(pool), size=Uo.shape[0])], Uo)
                dS = -(beta/3.0)*np.real(np.einsum('nij,nji->n', Un-Uo, Sl))
                acc = (dS <= 0) | (r.random(size=dS.shape) < np.exp(-np.clip(dS, 0, 50)))
                Uo[acc] = Un[acc]; U[:,:,:,:,mu][mk] = Uo
    N = 3*Nt*Ns; H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g/Nt), np.exp(-g/Nt)
    for i in range(Nt):
        for j in range(Ns):
            a = 3*(i*Ns+j); b1 = 3*(((i+1)%Nt)*Ns+j); b2 = 3*(i*Ns+((j+1)%Ns))
            U1, U2 = U[i,j,0,0,0], U[i,j,0,0,1]
            H[a:a+3,a:a+3] += 4*np.eye(3)
            H[a:a+3,b1:b1+3] -= fx*U1; H[b1:b1+3,a:a+3] -= bx*U1.conj().T
            H[a:a+3,b2:b2+3] -= U2; H[b2:b2+3,a:a+3] -= U2.conj().T
    return H

pr46 = sieve_primes(int(np.exp(9.2)))
Qz46 = build_weil_from_primes(64, 4.6, pr46)
Qc46 = build_weil_from_primes(64, 4.6, pr46, chi_fn=chi3)
r_g = np.random.default_rng(1089)
Ag = r_g.normal(size=(64,64)) + 1j*r_g.normal(size=(64,64))
Hg = 0.5*(Ag + Ag.conj().T); eg = np.linalg.eigvalsh(Hg); Hg = (Hg - eg.mean()*np.eye(64))/eg.std()

_, Hi_sbm_sub = build_sbm_bethe_hessian(160, 6.0, 0.3, g=1.5, seed=1088)
_, Hi_sbm_sup = build_sbm_bethe_hessian(160, 6.0, 5.0, g=1.5, seed=1089)

entries7 = [
    {"name": "1_NS3D_GlobalTurb",  **prof_ns_global_turb},
    {"name": "1_NS3D_GlobalVisc",  **prof_ns_global_visc},
    {"name": "2_SU3_Confined",     **osv2.sense_general_nonhermitian_profile(su3_slice_quick(5.2, True, 1084))},
    {"name": "2_SU3_Deconfined",   **osv2.sense_general_nonhermitian_profile(su3_slice_quick(6.2, False, 1085))},
    {"name": "3_And3D_Metal",      **osv2.sense_general_nonhermitian_profile(build_and3d(6, 4.0))},
    {"name": "3_And3D_Insulator",  **osv2.sense_general_nonhermitian_profile(build_and3d(6, 30.0))},
    {"name": "4_SG2D_Nishimori",   **osv2.sense_general_nonhermitian_profile(build_sg2d(12, 0.109))},
    {"name": "5_QCh3D_Integrable", **osv2.sense_general_nonhermitian_profile(build_qc3d(6, 0.05))},
    {"name": "5_QCh3D_Chaotic",    **osv2.sense_general_nonhermitian_profile(build_qc3d(6, 0.35))},
    {"name": "6_Weil_Riemann",     **osv2.sense_general_nonhermitian_profile(Qz46 + 0.5j * J_w)},
    {"name": "6_Weil_Dirichlet",   **osv2.sense_general_nonhermitian_profile(Qc46 + 0.5j * J_w)},
    {"name": "6_RMT_GUE",          **osv2.sense_general_nonhermitian_profile(Hg + 0.5j * J_w)},
    {"name": "7_SBM_SubKS",        **osv2.sense_general_nonhermitian_profile(Hi_sbm_sub)},
    {"name": "7_SBM_SuperKS",      **osv2.sense_general_nonhermitian_profile(Hi_sbm_sup)},
]

atlas7 = osv2.sense_metric_atlas(entries7)
print(f"  {'State (All Global N x N)':24s} | {'T^2%':>6s} | {'Cross/G':>7s} | {'K_p90':>6s} | {'A_max':>6s} | {'N*IPR':>6s} | {'Nearest Cross-Domain Twin'}")
print("  " + "-" * 100)
for e in entries7:
    nb = atlas7["nearest_cross_domain"][e["name"]]
    print(f"  {e['name']:24s} | {e['T2_pct']:5.2f}% | {e['Cross_G']:7.3f} | {e['K_p90']:6.2f} | "
          f"{e['A_max']:6.2f} | {e['N_IPR']:6.2f} | {nb['neighbor']} (d={nb['dist']:.2f})")

print(f"\n  Unified 7-Domain Global Atlas SVD: Var = {', '.join(f'{100*v:.1f}%' for v in atlas7['explained_variance'])} | "
      f"Effective Dim = {atlas7['effective_dim']:.2f} / 5")

out = {
    "meta": {"pass": 108, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_108_1_sbm_domain7": sbm_res,
    "exp_108_2_global_ns_advdiff": {"turb": prof_ns_global_turb, "visc": prof_ns_global_visc, "asym": asym_ns_global},
    "exp_108_3_dirichlet_5char_rg": {"rows": dir5_rows, "rg_dPhi": sf_dir_dphi, "rg_T2": sf_dir_t2},
    "exp_108_4_seven_domain_global_atlas": {"entries": entries7, "atlas": atlas7}
}
out_path = os.path.join(SCRIPT_DIR, "pass108_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 108 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
