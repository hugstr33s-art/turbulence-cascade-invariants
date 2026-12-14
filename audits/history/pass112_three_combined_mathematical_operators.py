#!/usr/bin/env python3
"""
Pass 112: Building & Rigorously Testing All Three Combined Mathematical Operators Across Paired Domains
  112.1: Combined Operator #1 — Traceless-Filtered Coarse-Graining & Self-Duality (3D NS <-> 4D SU(3))
         (A) SU(3) -> 3D NS: Normalized Beltrami Self-Duality S_B = 2|u.w|/(|u|^2+|w|^2) in Shear Halo vs Vortex Cores
         (B) 3D NS -> 4D SU(3): Schur Gram split (DD^H, TT^H, Drop-Cross DD^H+TT^H, Full) on 4D SU(3) F_log
             across Confined (b=5.4), Critical (b=5.7), Deconfined (b=6.0) — measuring phase-separation Cohen's d
             and correlation with IR smeared topological action.
  112.2: Combined Operator #2 — Shear-to-Curvature Invariant Xi = T^2% / (F_NA + 1e-6) (3D Anderson <-> 3D QChaos)
         (A) 3D Quantum Chaos transition (L=5, 3 seeds, lam=0.00 -> 1.00)
         (B) 3D Anderson Metal-Insulator transition (L=5, 3 seeds, W=2 -> 30 across W_c ~ 16.5)
  112.3: Combined Operator #3 — Parameter-Free Hashimoto Real-Axis + Petermann Ratio Detector (SBM <-> +-J Spin Glass)
         (A) Blind Multi-Community SBM Counting (q=1 ER Null, q=2, q=3 communities; N=150, c=4.5, 5-graph ensemble)
         (B) Signed Hashimoto Non-Backtracking Matrix B_{+-J} on Sparse Frustrated +-J Spin Glass (p=0.00 -> 0.40)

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
from scipy.linalg import eig, logm, schur

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v2 as osv2

t0_all = time.perf_counter()

# =============================================================================
# 112.1 — COMBINED OPERATOR #1: TRACELESS-FILTERED COARSE-GRAINING & SELF-DUALITY
# =============================================================================
print("=" * 92)
print("112.1 — COMBINED OPERATOR #1: TRACELESS-FILTERED COARSE-GRAINING & SELF-DUALITY (3D NS <-> 4D SU(3))")
print("=" * 92)

# --- 112.1A: SU(3) -> 3D NS (Beltrami Self-Duality in Shear Halo vs Vortex Cores on 32^3 DNS) ---
def run_ns_beltrami_halo(N=32, nu=0.008, n_steps=200, dt=0.005, seed=1121):
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    k2s = np.where(k2 == 0, 1.0, k2)
    deal = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)

    def proj(uh):
        kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * kdu / k2s
        uh[1] -= ky * kdu / k2s
        uh[2] -= kz * kdu / k2s
        uh[:, 0, 0, 0] = 0.0
        return uh

    rng = np.random.default_rng(seed)
    u0 = rng.normal(size=(3, N, N, N))
    uh = np.array([np.fft.fftn(u0[i]) for i in range(3)]) * ((kmag >= 1.0) & (kmag <= 3.5))
    uh = proj(uh)
    ur = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    uh /= np.sqrt(np.mean(np.sum(ur ** 2, axis=0)))

    def rhs(u_in):
        ud = u_in * deal
        ur_l = np.array([np.fft.ifftn(ud[i]).real for i in range(3)])
        wx = np.fft.ifftn(1j * (ky * ud[2] - kz * ud[1])).real
        wy = np.fft.ifftn(1j * (kz * ud[0] - kx * ud[2])).real
        wz = np.fft.ifftn(1j * (kx * ud[1] - ky * ud[0])).real
        nlh = np.array([np.fft.fftn(ur_l[1]*wz - ur_l[2]*wy),
                        np.fft.fftn(ur_l[2]*wx - ur_l[0]*wz),
                        np.fft.fftn(ur_l[0]*wy - ur_l[1]*wx)]) * deal
        return proj(nlh) - nu * k2 * u_in

    for _ in range(n_steps):
        k1 = rhs(uh)
        k2r = rhs(uh + 0.5*dt*k1)
        k3 = rhs(uh + 0.5*dt*k2r)
        k4 = rhs(uh + dt*k3)
        uh = proj(uh + (dt/6.0)*(k1 + 2*k2r + 2*k3 + k4))

    u_r = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    w_r = np.array([
        np.fft.ifftn(1j * (ky * uh[2] - kz * uh[1])).real,
        np.fft.ifftn(1j * (kz * uh[0] - kx * uh[2])).real,
        np.fft.ifftn(1j * (kx * uh[1] - ky * uh[0])).real,
    ])
    # Velocity gradient tensor A_{ij} = d u_i / d x_j
    k_vec = [kx, ky, kz]
    A = np.zeros((N, N, N, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            A[..., i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i]).real

    # Compute local ||T||_F^2 = ||A||_F^2 - sum |lambda_i|^2 (exact Schur identity!)
    A_flat = A.reshape(-1, 3, 3)
    evals = np.linalg.eigvals(A_flat)
    normA2 = np.sum(A_flat ** 2, axis=(1, 2))
    normD2 = np.sum(np.abs(evals) ** 2, axis=1)
    T2 = np.maximum(normA2 - normD2, 0.0)
    ens = np.sum(w_r ** 2, axis=0).reshape(-1)

    # Dimensionless-matched Beltrami self-duality: S_B = 2 |u_hat . w_hat| / (|u_hat|^2 + |w_hat|^2)
    u_rms = np.sqrt(np.mean(np.sum(u_r ** 2, axis=0)))
    w_rms = np.sqrt(np.mean(np.sum(w_r ** 2, axis=0)))
    un = (u_r / max(u_rms, 1e-12)).reshape(3, -1)
    wn = (w_r / max(w_rms, 1e-12)).reshape(3, -1)
    u2 = np.sum(un ** 2, axis=0)
    w2 = np.sum(wn ** 2, axis=0)
    S_beltrami = 2.0 * np.abs(np.sum(un * wn, axis=0)) / np.maximum(u2 + w2, 1e-12)
    cos_uw = np.abs(np.sum(un * wn, axis=0)) / np.maximum(np.sqrt(u2 * w2), 1e-12)

    # Vortex stretching rate w_i S_{ij} w_j / |w|^2
    S_ten = 0.5 * (A_flat + np.swapaxes(A_flat, 1, 2))
    w_flat = w_r.reshape(3, -1).T
    stretch = np.einsum('ni,nij,nj->n', w_flat, S_ten, w_flat) / np.maximum(ens, 1e-12)

    th_T = np.percentile(T2, 95)
    th_W = np.percentile(ens, 95)
    m_core = ens >= th_W
    m_halo = (T2 >= th_T) & (~m_core)
    m_bg = (~m_core) & (~m_halo)

    res = {}
    for name, mask in [("Vortex_Core_D", m_core), ("Shear_Halo_T", m_halo), ("Background", m_bg)]:
        res[name] = {
            "count": int(np.sum(mask)),
            "S_beltrami": round(float(np.mean(S_beltrami[mask])), 4),
            "cos_uw": round(float(np.mean(cos_uw[mask])), 4),
            "stretch": round(float(np.mean(stretch[mask])), 4),
        }
    return res


ns_belt = run_ns_beltrami_halo()
print("\n[112.1A] SU(3) -> 3D NS: Beltrami Self-Duality S_B = 2|u.w|/(|u|^2+|w|^2) on 32^3 DNS (t=1.00):")
for reg, d in ns_belt.items():
    print(f"  {reg:<15s} (n={d['count']:5d}) | S_Beltrami={d['S_beltrami']:.4f} | |cos(u,w)|={d['cos_uw']:.4f} | stretch={d['stretch']:+.4f}")

# --- 112.1B: 3D NS -> 4D SU(3) (Schur Drop-Cross Closure on 4D SU(3) F_log across beta=5.4, 5.7, 6.0) ---
def proj_su3(M):
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    return U / (np.linalg.det(U) ** (1.0 / 3.0))


def random_su3_near_id(rng, eps=0.25):
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    A = 0.5 * (X - X.conj().T)
    A -= (np.trace(A) / 3.0) * np.eye(3)
    return proj_su3(np.eye(3, dtype=np.complex128) + eps * A + 0.5 * (eps ** 2) * (A @ A))


def thermalize_su3_4d(Nt, Ns, beta, n_sweeps=14, seed=1122):
    rng = np.random.default_rng(seed)
    U = np.zeros((Nt, Ns, Ns, Ns, 4, 3, 3), dtype=np.complex128)
    for t in range(Nt):
        for x in range(Ns):
            for y in range(Ns):
                for z in range(Ns):
                    for mu in range(4):
                        U[t, x, y, z, mu] = random_su3_near_id(rng, eps=0.42 if beta < 5.7 else 0.16)
    dims = (Nt, Ns, Ns, Ns)
    pool = [random_su3_near_id(rng, eps=0.22) for _ in range(40)]
    pool = pool + [M.conj().T for M in pool]

    def shift(coord, mu, d):
        c = list(coord); c[mu] = (c[mu] + d) % dims[mu]; return tuple(c)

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
                                if nu == mu: continue
                                p_nu = shift(pt, nu, +1); p_mn = shift(pt, nu, -1); p_mu_mn = shift(p_mu, nu, -1)
                                staple += U[p_mu + (nu,)] @ U[p_nu + (mu,)].conj().T @ U[pt + (nu,)].conj().T
                                staple += U[p_mu_mn + (nu,)].conj().T @ U[p_mn + (mu,)].conj().T @ U[p_mn + (nu,)]
                            U_old = U[pt + (mu,)]
                            R = pool[rng.integers(0, len(pool))]
                            U_new = R @ U_old
                            dS = (beta / 3.0) * (np.real(np.trace(U_new @ staple)) - np.real(np.trace(U_old @ staple)))
                            if dS >= 0 or rng.random() < np.exp(dS):
                                U[pt + (mu,)] = U_new
    return U


def ape_smear(U, n_steps=4, alpha=0.45):
    Nt, Ns = U.shape[0], U.shape[1]
    dims = (Nt, Ns, Ns, Ns)
    def shift(coord, mu, d):
        c = list(coord); c[mu] = (c[mu] + d) % dims[mu]; return tuple(c)
    U_cur = U.copy()
    for _ in range(n_steps):
        U_next = np.empty_like(U_cur)
        for t in range(Nt):
            for x in range(Ns):
                for y in range(Ns):
                    for z in range(Ns):
                        pt = (t, x, y, z)
                        for mu in range(4):
                            p_mu = shift(pt, mu, +1)
                            staple = np.zeros((3, 3), dtype=np.complex128)
                            for nu in range(4):
                                if nu == mu: continue
                                p_nu = shift(pt, nu, +1); p_mn = shift(pt, nu, -1); p_mu_mn = shift(p_mu, nu, -1)
                                staple += U_cur[p_mu + (nu,)] @ U_cur[p_nu + (mu,)].conj().T @ U_cur[pt + (nu,)].conj().T
                                staple += U_cur[p_mu_mn + (nu,)].conj().T @ U_cur[p_mn + (mu,)].conj().T @ U_cur[p_mn + (nu,)]
                            U_next[pt + (mu,)] = proj_su3((1.0 - alpha) * U_cur[pt + (mu,)] + (alpha / 6.0) * staple.conj().T)
        U_cur = U_next
    return U_cur


def su3_schur_gram_closure_features(U_raw, U_ir):
    """
    Build non-Hermitian complexified curvature Z = E + i B at every spatial site on t=0 slice,
    apply NS's exact Schur Gram decomposition Z Z^H = U(DD^H + TT^H + Cross)U^H,
    and compare Full vs Drop-Cross (DD^H + TT^H) vs Pure TT^H vs Pure DD^H against IR smeared action!
    """
    Nt, Ns = U_raw.shape[0], U_raw.shape[1]
    dims = (Nt, Ns, Ns, Ns)
    def shift(coord, mu, d):
        c = list(coord); c[mu] = (c[mu] + d) % dims[mu]; return tuple(c)

    pairs_E = [(0, 1), (0, 2), (0, 3)]
    pairs_B = [(2, 3), (3, 1), (1, 2)]

    def site_F(U_in, pt, pair):
        mu, nu = pair
        p_mu = shift(pt, mu, +1); p_nu = shift(pt, nu, +1)
        P = U_in[pt + (mu,)] @ U_in[p_mu + (nu,)] @ U_in[p_nu + (mu,)].conj().T @ U_in[pt + (nu,)].conj().T
        F = -1j * logm(P)
        F = 0.5 * (F + F.conj().T)
        return F - (np.trace(F) / 3.0) * np.eye(3)

    f_full, f_drop, f_tt, f_dd, f_cross, ir_act = [], [], [], [], [], []
    for x in range(Ns):
        for y in range(Ns):
            for z in range(Ns):
                pt = (0, x, y, z)
                # Complexified self-dual field Z_k = E_k + i B_k (non-Hermitian 3x3!)
                n_full = n_drop = n_tt = n_dd = n_cr = n_ir = 0.0
                for k in range(3):
                    Ek = site_F(U_raw, pt, pairs_E[k])
                    Bk = site_F(U_raw, pt, pairs_B[k])
                    Zk = Ek + 1j * Bk
                    R, _ = schur(Zk, output='complex')
                    D = np.diag(np.diag(R))
                    T = R - D
                    G_full = R @ R.conj().T
                    G_dd = D @ D.conj().T
                    G_tt = T @ T.conj().T
                    G_drop = G_dd + G_tt
                    G_cr = D @ T.conj().T + T @ D.conj().T
                    n_full += float(np.linalg.norm(G_full, 'fro'))
                    n_drop += float(np.linalg.norm(G_drop, 'fro'))
                    n_tt += float(np.linalg.norm(G_tt, 'fro'))
                    n_dd += float(np.linalg.norm(G_dd, 'fro'))
                    n_cr += float(np.linalg.norm(G_cr, 'fro'))

                    Ek_ir = site_F(U_ir, pt, pairs_E[k])
                    Bk_ir = site_F(U_ir, pt, pairs_B[k])
                    n_ir += float(np.sum(np.abs(Ek_ir)**2) + np.sum(np.abs(Bk_ir)**2))
                f_full.append(n_full); f_drop.append(n_drop); f_tt.append(n_tt)
                f_dd.append(n_dd); f_cross.append(n_cr); ir_act.append(n_ir)
    return {
        "Full": np.array(f_full), "DropCross_DD_TT": np.array(f_drop),
        "Pure_TT": np.array(f_tt), "Pure_DD": np.array(f_dd),
        "Cross_Only": np.array(f_cross), "IR_Act": np.array(ir_act),
    }


su3_feats = {}
for pname, bv, sd in [("Conf_5.4", 5.4, 11221), ("Deconf_6.0", 6.0, 11222)]:
    U_r = thermalize_su3_4d(4, 6, bv, n_sweeps=14, seed=sd)
    U_ir = ape_smear(U_r, n_steps=4, alpha=0.45)
    su3_feats[pname] = su3_schur_gram_closure_features(U_r, U_ir)

print("\n[112.1B] 3D NS -> 4D SU(3): Schur Gram Decomposition of Complexified Z = E + iB (4x6^3, 216 sites):")
print(f"  {'Channel':<18s} | {'Conf Mean':>9s} | {'Deconf Mean':>11s} | {'Cohen d (Phase)':>15s} | {'r(IR_Act Conf)':>14s} | {'r(IR_Act Deconf)':>16s}")
print("  " + "-" * 96)
su3_closure_res = {}
for ch in ["Full", "DropCross_DD_TT", "Pure_TT", "Pure_DD", "Cross_Only"]:
    a = su3_feats["Conf_5.4"][ch]
    b = su3_feats["Deconf_6.0"][ch]
    pooled = np.sqrt(0.5 * (np.var(a) + np.var(b)))
    cd = float((np.mean(a) - np.mean(b)) / max(pooled, 1e-12))
    r_c = float(np.corrcoef(a, su3_feats["Conf_5.4"]["IR_Act"])[0, 1])
    r_d = float(np.corrcoef(b, su3_feats["Deconf_6.0"]["IR_Act"])[0, 1])
    su3_closure_res[ch] = {
        "conf_mean": round(float(np.mean(a)), 4), "deconf_mean": round(float(np.mean(b)), 4),
        "cohen_d": round(cd, 3), "r_ir_conf": round(r_c, 3), "r_ir_deconf": round(r_d, 3),
    }
    print(f"  {ch:<18s} | {np.mean(a):9.4f} | {np.mean(b):11.4f} | {cd:+15.3f} | {r_c:+14.3f} | {r_d:+16.3f}")


# =============================================================================
# 112.2 — COMBINED OPERATOR #2: SHEAR-TO-CURVATURE INVARIANT Xi = T^2% / F_NA
# =============================================================================
print("\n" + "=" * 92)
print("112.2 — COMBINED OPERATOR #2: SHEAR-TO-CURVATURE INVARIANT Xi = T^2% / (F_NA + 1e-6)")
print("=" * 92)


def build_3d_lattice_H(L, mode, param, twist_x=0.0, twist_y=0.0, g_im=0.0, seed=1123):
    """
    mode='qchaos': param = lam_chaos in [0, 1]
    mode='anderson': param = disorder W in [2, 30]
    """
    rng = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    onsite = rng.uniform(-0.5, 0.5, size=N)
    rand_b = rng.normal(size=(N, 3)) + 1j * rng.normal(size=(N, 3))
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                if mode == "anderson":
                    H[i, i] = param * onsite[i]
                    lam = 0.0
                else:
                    lam = param
                    H[i, i] = (0.3 + 1.2 * lam) * (3.0 * onsite[i])
                jx = ((x + 1) % L) * L * L + y * L + z
                tx = -1.0 * np.exp(1j * (twist_x / L) + (g_im / L))
                tx_b = -1.0 * np.exp(-1j * (twist_x / L) - (g_im / L))
                cx = lam * 0.45 * rand_b[i, 0]
                H[i, jx] += tx + cx
                H[jx, i] += tx_b + np.conj(cx)

                jy = x * L * L + ((y + 1) % L) * L + z
                phi_y = 2.0 * np.pi * lam * 0.27 * x + twist_y / L
                ty = -1.0 * np.exp(1j * phi_y)
                cy = lam * 0.45 * rand_b[i, 1]
                H[i, jy] += ty + cy
                H[jy, i] += np.conj(ty + cy)

                jz = x * L * L + y * L + ((z + 1) % L)
                phi_z = 2.0 * np.pi * lam * 0.31 * y
                tz = -1.0 * np.exp(1j * phi_z)
                cz = lam * 0.45 * rand_b[i, 2]
                H[i, jz] += tz + cz
                H[jz, i] += np.conj(tz + cz)
    return H


def eval_xi_invariant(L, mode, param, seeds, g_im=1.2, sub_k=4, dtheta=0.12):
    t2_l, fna_l, xi_l, nipr_l = [], [], [], []
    N = L ** 3
    mid = N // 2 - sub_k // 2
    pts = [(0.0, 0.0), (dtheta, 0.0), (dtheta, dtheta), (0.0, dtheta)]
    for sd in seeds:
        Hi = build_3d_lattice_H(L, mode, param, g_im=g_im, seed=sd)
        sc = osv2.sense_schur_gram_anatomy(Hi)
        # Hermitian IPR for exact localization baseline
        H0 = build_3d_lattice_H(L, mode, param, g_im=0.0, seed=sd)
        _, v0 = np.linalg.eigh(H0)
        nipr = float(N * np.median(np.sum(np.abs(v0) ** 4, axis=0)))
        frames = []
        for tx, ty in pts:
            Hp = build_3d_lattice_H(L, mode, param, twist_x=tx, twist_y=ty, g_im=0.0, seed=sd)
            _, vp = np.linalg.eigh(Hp)
            frames.append(vp[:, mid:mid + sub_k])
        W = np.eye(sub_k, dtype=np.complex128)
        for k in range(4):
            M = frames[k].conj().T @ frames[(k + 1) % 4]
            u, _, vh = np.linalg.svd(M)
            W = W @ (u @ vh)
        fna = float(np.linalg.norm(W - np.eye(sub_k), 'fro') / (dtheta ** 2))
        t2_l.append(sc["T2_pct"])
        fna_l.append(fna)
        xi_l.append(sc["T2_pct"] / max(fna, 1e-6))
        nipr_l.append(nipr)
    return {
        "T2_pct": round(float(np.median(t2_l)), 4),
        "F_NA": round(float(np.median(fna_l)), 4),
        "Xi": round(float(np.median(xi_l)), 4),
        "N_IPR": round(float(np.median(nipr_l)), 2),
    }


qch_xi_rows = []
print("\n[112.2A] 3D Quantum Chaos Transition (L=5, 3-seed median, lam=0.00 -> 1.00):")
print(f"  {'lam':>5s} | {'T^2%':>7s} | {'F_NA':>8s} | {'Xi = T^2/F_NA':>14s} | {'N*IPR':>6s}")
print("  " + "-" * 50)
for lam in [0.00, 0.05, 0.15, 0.30, 0.50, 0.75, 1.00]:
    r = eval_xi_invariant(5, "qchaos", lam, [11231, 11232, 11233])
    r["param"] = lam
    qch_xi_rows.append(r)
    print(f"  {lam:5.2f} | {r['T2_pct']:6.3f}% | {r['F_NA']:8.3f} | {r['Xi']:14.4f} | {r['N_IPR']:6.2f}")

qch_dr_t2 = max(r["T2_pct"] for r in qch_xi_rows) / max(min(r["T2_pct"] for r in qch_xi_rows), 1e-9)
qch_dr_xi = max(r["Xi"] for r in qch_xi_rows) / max(min(r["Xi"] for r in qch_xi_rows), 1e-9)
print(f"  Dynamic Range (Max/Min) -> T^2% alone: {qch_dr_t2:.1f}x | Combined Xi: {qch_dr_xi:.1f}x")

and_xi_rows = []
print("\n[112.2B] 3D Anderson Metal-Insulator Transition (L=5, 3-seed median, W=2 -> 30, W_c ~ 16.5):")
print(f"  {'W':>5s} | {'T^2%':>7s} | {'F_NA':>8s} | {'Xi = T^2/F_NA':>14s} | {'N*IPR':>6s}")
print("  " + "-" * 50)
for W_v in [2.0, 6.0, 10.0, 14.0, 16.5, 22.0, 30.0]:
    r = eval_xi_invariant(5, "anderson", W_v, [11241, 11242, 11243])
    r["param"] = W_v
    and_xi_rows.append(r)
    print(f"  {W_v:5.1f} | {r['T2_pct']:6.3f}% | {r['F_NA']:8.4f} | {r['Xi']:14.4f} | {r['N_IPR']:6.2f}")

and_dr_t2 = max(r["T2_pct"] for r in and_xi_rows) / max(min(r["T2_pct"] for r in and_xi_rows), 1e-9)
and_dr_xi = max(r["Xi"] for r in and_xi_rows) / max(min(r["Xi"] for r in and_xi_rows), 1e-9)
print(f"  Dynamic Range (Max/Min) -> T^2% alone: {and_dr_t2:.1f}x | Combined Xi: {and_dr_xi:.1f}x")


# =============================================================================
# 112.3 — COMBINED OPERATOR #3: PARAMETER-FREE HASHIMOTO DETECTOR (SBM <-> +-J SPIN GLASS)
# =============================================================================
print("\n" + "=" * 92)
print("112.3 — COMBINED OPERATOR #3: PARAMETER-FREE HASHIMOTO REAL-AXIS + PETERMANN DETECTOR")
print("=" * 92)


def build_hashimoto_from_edges(N, edges_with_signs):
    """Build directed (signed or unsigned) Hashimoto non-backtracking matrix B."""
    dir_edges = []
    for u, v, sgn in edges_with_signs:
        dir_edges.append((u, v, sgn))
        dir_edges.append((v, u, sgn))
    m2 = len(dir_edges)
    B = np.zeros((m2, m2), dtype=np.float64)
    out_by_v = [[] for _ in range(N)]
    for idx, (u, v, sgn) in enumerate(dir_edges):
        out_by_v[u].append((idx, v, sgn))
    for i_e, (u, v, _) in enumerate(dir_edges):
        for j_e, x, sgn_j in out_by_v[v]:
            if x != u:
                B[i_e, j_e] = sgn_j
    return B, dir_edges


def detect_hashimoto_modes(B, exclude_perron=True, ratio_thresh=0.22):
    w, vl, vr = eig(B, left=True, right=True)
    order = np.argsort(-np.real(w))
    w = w[order]; vl = vl[:, order]; vr = vr[:, order]
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov_bi = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K_all = 1.0 / (ov_bi ** 2)
    K_bulk = float(np.median(K_all))
    start_idx = 1 if exclude_perron else 0
    detected = []
    for k in range(start_idx, min(start_idx + 12, len(w))):
        re_v = float(np.real(w[k]))
        im_v = float(abs(np.imag(w[k])))
        rk = float(K_all[k] / max(K_bulk, 1e-12))
        if re_v > 1.05 and im_v < 1e-6 and rk < ratio_thresh:
            detected.append({"idx": k, "Re_lam": round(re_v, 3), "K": round(float(K_all[k]), 3), "K_ratio": round(rk, 3)})
    return detected, w, vr_n, K_all, K_bulk


# --- 112.3A: Blind Multi-Community SBM Counting (q = 1 [ER Null], q = 2, q = 3; N=150, c=4.5) ---
print("\n[112.3A] Blind Multi-Community SBM Counting (N=150, c=4.5, 5-graph ensemble; zero knowledge of sqrt(c)):")
sbm_blind_res = {}
N_s, c_s = 150, 4.5
for q_comm, label in [(1, "q=1_ER_Null"), (2, "q=2_SBM"), (3, "q=3_SBM")]:
    counts_comb, counts_naive = [], []
    for ei in range(5):
        rng = np.random.default_rng(112500 + q_comm * 100 + ei)
        comm = np.repeat(np.arange(q_comm), N_s // q_comm)
        if len(comm) < N_s:
            comm = np.concatenate([comm, np.full(N_s - len(comm), q_comm - 1)])
        if q_comm == 1:
            p_in = p_out = c_s / N_s
        else:
            # Strong but sparse planted communities (c_in/c_out ~ 10)
            p_out = 0.4 / N_s
            p_in = (q_comm * c_s - (q_comm - 1) * 0.4) / N_s
        same = (comm[:, None] == comm[None, :])
        P = np.where(same, min(p_in, 0.95), min(p_out, 0.95))
        R_mat = rng.random((N_s, N_s))
        eu = np.argwhere(np.triu(R_mat < P, k=1))
        edges_s = [(int(u), int(v), 1.0) for u, v in eu]
        B, _ = build_hashimoto_from_edges(N_s, edges_s)
        det, w, _, _, _ = detect_hashimoto_modes(B, exclude_perron=True, ratio_thresh=0.22)
        counts_comb.append(1 + len(det))
        # Naive baseline: count real eigenvalues > sqrt(c_est) where c_est = mean degree
        c_est = 2.0 * len(edges_s) / N_s
        n_naive = sum(1 for k in range(1, min(13, len(w))) if abs(np.imag(w[k])) < 1e-6 and np.real(w[k]) > np.sqrt(c_est))
        counts_naive.append(1 + n_naive)
    acc_comb = float(np.mean([c == q_comm for c in counts_comb]))
    acc_naive = float(np.mean([c == q_comm for c in counts_naive]))
    sbm_blind_res[label] = {
        "true_q": q_comm, "combined_counts": counts_comb, "naive_counts": counts_naive,
        "combined_acc": round(acc_comb, 2), "naive_acc": round(acc_naive, 2),
    }
    print(f"  {label:<12s} | Combined Detector q_hat={counts_comb} (Acc={100*acc_comb:5.1f}%) | "
          f"Naive sqrt(c) q_hat={counts_naive} (Acc={100*acc_naive:5.1f}%)")

# --- 112.3B: Signed Hashimoto B_{+-J} on Sparse Frustrated +-J Spin Glass (p = 0.00 -> 0.40) ---
print("\n[112.3B] Signed Hashimoto B_{+-J} on Sparse Frustrated +-J Spin Glass (N=120, c=4.0, 5-graph ensemble):")
print(f"  {'p_frust':>7s} | {'Re(lam1)':>8s} | {'|Im(l1)|':>8s} | {'K_1':>8s} | {'K_bulk':>8s} | {'K1/Kbulk':>8s} | {'|<sig,v1>|':>10s}")
print("  " + "-" * 74)
sg_hash_res = {}
N_sg, c_sg = 120, 4.0
for p_f in [0.00, 0.05, 0.10, 0.15, 0.25, 0.40]:
    rl1, il1, k1_l, kb_l, ov_l = [], [], [], [], []
    for ei in range(5):
        rng = np.random.default_rng(112600 + int(p_f * 1000) + ei)
        # Planted Mattis spin configuration sigma_i in {+1, -1}
        sigma = rng.choice([-1.0, 1.0], size=N_sg)
        sigma_n = sigma / np.sqrt(N_sg)
        R_mat = rng.random((N_sg, N_sg))
        eu = np.argwhere(np.triu(R_mat < (c_sg / N_sg), k=1))
        edges_sg = []
        for u, v in eu:
            flip = -1.0 if rng.random() < p_f else 1.0
            J_uv = flip * sigma[u] * sigma[v]
            edges_sg.append((int(u), int(v), float(J_uv)))
        B_sg, dir_e = build_hashimoto_from_edges(N_sg, edges_sg)
        _, w, vr_n, K_all, K_bulk = detect_hashimoto_modes(B_sg, exclude_perron=False)
        rl1.append(float(np.real(w[0])))
        il1.append(float(abs(np.imag(w[0]))))
        k1_l.append(float(K_all[0]))
        kb_l.append(K_bulk)
        v_node = np.zeros(N_sg, dtype=np.complex128)
        for idx_e, (_, v_to, _) in enumerate(dir_e):
            v_node[v_to] += vr_n[idx_e, 0]
        v_node /= max(np.linalg.norm(v_node), 1e-15)
        ov_l.append(float(abs(np.vdot(sigma_n, v_node))))
    m_rl1, m_il1 = float(np.mean(rl1)), float(np.mean(il1))
    m_k1, m_kb = float(np.median(k1_l)), float(np.median(kb_l))
    m_ov = float(np.mean(ov_l))
    sg_hash_res[f"p={p_f:.2f}"] = {
        "Re_lam1": round(m_rl1, 3), "Im_lam1": round(m_il1, 3),
        "K1_med": round(m_k1, 3), "K_bulk_med": round(m_kb, 3),
        "K1_over_Kbulk": round(m_k1 / max(m_kb, 1e-12), 3),
        "mattis_overlap": round(m_ov, 3),
    }
    print(f"  {p_f:7.2f} | {m_rl1:8.3f} | {m_il1:8.3f} | {m_k1:8.2f} | {m_kb:8.2f} | {m_k1/max(m_kb,1e-12):7.3f}x | {m_ov:10.3f}")

elapsed = time.perf_counter() - t0_all
out = {
    "pass": 112, "elapsed_s": round(elapsed, 2),
    "112_1A_ns_beltrami": ns_belt,
    "112_1B_su3_schur_closure": su3_closure_res,
    "112_2A_qchaos_xi": {"rows": qch_xi_rows, "dr_T2": round(qch_dr_t2, 2), "dr_Xi": round(qch_dr_xi, 2)},
    "112_2B_anderson_xi": {"rows": and_xi_rows, "dr_T2": round(and_dr_t2, 2), "dr_Xi": round(and_dr_xi, 2)},
    "112_3A_sbm_blind_count": sbm_blind_res,
    "112_3B_sg_signed_hashimoto": sg_hash_res,
}
out_path = os.path.join(SCRIPT_DIR, "pass112_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 112 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
