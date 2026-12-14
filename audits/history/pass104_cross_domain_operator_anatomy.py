#!/usr/bin/env python3
"""
Pass 104: Wide-Angle Cross-Domain Operator Anatomy (Normal vs. Non-Normal vs. Cross-Term)
  104.1: Live A Posteriori 16^3 LES vs. Filtered 32^3 DNS (No-Model, Smagorinsky,
         Classic Clark, Schur-Filtered Clark [DD^H + TT^H], Pure-Shear Clark [TT^H])
  104.2: 4D SU(3) (4x8^3, Exact F_log = -i log P in Local Polyakov-Loop Eigenbasis):
         Cartan (Abelian/Diagonal) vs. Root-Space (Off-Diagonal) Action & |q_top| Split
  104.3: Non-Hermitian Operator Schur Anatomy (H H^H = D D^H + T T^H + Cross) across
         3D Anderson (Class I) and 2D Spin Glass (Class II-B)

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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
t0_global = time.perf_counter()

# =============================================================================
# 104.1 — LIVE A POSTERIORI 16^3 LES vs. FILTERED 32^3 DNS
# =============================================================================
print("=" * 78)
print("104.1 — LIVE A POSTERIORI 16^3 LES vs. FILTERED 32^3 DNS (SCHUR-FILTERED CLARK)")
print("=" * 78)

def make_grid(N):
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
    return kx, ky, kz, k2, k2_safe, dealias

def project_grid(uh, kx, ky, kz, k2_safe):
    kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
    uh[0] -= kx * kdu / k2_safe
    uh[1] -= ky * kdu / k2_safe
    uh[2] -= kz * kdu / k2_safe
    uh[:, 0, 0, 0] = 0.0
    return uh

def spectral_energy_shell(uh, k2, kmax):
    N = uh.shape[1]
    km = np.sqrt(k2)
    E_k = np.zeros(kmax)
    e3d = 0.5 * np.sum(np.abs(uh) ** 2, axis=0) / (N ** 6)
    for k in range(1, kmax + 1):
        mask = (km >= k - 0.5) & (km < k + 0.5)
        E_k[k - 1] = float(np.sum(e3d[mask]))
    return E_k

def restrict_32_to_16(uh32):
    """Exact spectral restriction of 32^3 Fourier modes to 16^3 (preserving real-space amplitude)."""
    uh16 = np.zeros((3, 16, 16, 16), dtype=np.complex128)
    idx = list(range(0, 8)) + list(range(24, 32))
    ix = np.ix_(idx, idx, idx)
    for c in range(3):
        uh16[c] = uh32[c][ix] / 8.0  # (16/32)^3 = 1/8 FFT scaling
    return uh16

# Initialize 32^3 isotropic random turbulence
N_dns = 32
nu = 0.008
dt = 0.005
kx32, ky32, kz32, k2_32, k2s_32, deal32 = make_grid(N_dns)
r_dns = np.random.default_rng(10401)
u0 = r_dns.normal(size=(3, N_dns, N_dns, N_dns))
uh32_0 = np.array([np.fft.fftn(u0[i]) for i in range(3)])
km32 = np.sqrt(k2_32)
uh32_0 *= ((km32 >= 1.0) & (km32 <= 3.5))
uh32_0 = project_grid(uh32_0, kx32, ky32, kz32, k2s_32)
ur0 = np.array([np.fft.ifftn(uh32_0[i]).real for i in range(3)])
uh32_0 /= np.sqrt(np.mean(np.sum(ur0 ** 2, axis=0)))

def rhs_ns(uh, kx, ky, kz, k2, k2_safe, dealias, nu_val, sgs_mode=None, Delta=None):
    uh_d = uh * dealias
    ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(3)])
    wx = np.fft.ifftn(1j * (ky * uh_d[2] - kz * uh_d[1])).real
    wy = np.fft.ifftn(1j * (kz * uh_d[0] - kx * uh_d[2])).real
    wz = np.fft.ifftn(1j * (kx * uh_d[1] - ky * uh_d[0])).real
    nlh = np.array([
        np.fft.fftn(ur[1] * wz - ur[2] * wy),
        np.fft.fftn(ur[2] * wx - ur[0] * wz),
        np.fft.fftn(ur[0] * wy - ur[1] * wx)
    ]) * dealias

    if sgs_mode is not None:
        N_loc = uh.shape[1]
        K_loc = [kx, ky, kz]
        A = np.zeros((3, 3, N_loc, N_loc, N_loc))
        for i in range(3):
            for j in range(3):
                A[i, j] = np.fft.ifftn(1j * K_loc[j] * uh_d[i]).real
        pts = N_loc ** 3
        Af = A.reshape(3, 3, pts).transpose(2, 0, 1)
        Sf = 0.5 * (Af + np.swapaxes(Af, 1, 2))
        C_clark = (Delta ** 2) / 12.0

        if sgs_mode == "Smagorinsky":
            Cs = 0.16
            S_mag = np.sqrt(2.0 * np.sum(Sf ** 2, axis=(1, 2)))
            nut = (Cs * Delta) ** 2 * S_mag
            tau = -2.0 * nut[:, None, None] * Sf
        elif sgs_mode == "Clark_Full":
            tau = C_clark * np.matmul(Af, np.swapaxes(Af, 1, 2))
        elif sgs_mode in ("Clark_Schur_DD_TT", "Clark_Schur_TT_only"):
            tau = np.zeros_like(Af)
            for p_i in range(pts):
                R_sc, U_sc = schur(Af[p_i], output='complex')
                D_sc = np.diag(np.diag(R_sc))
                T_sc = R_sc - D_sc
                if sgs_mode == "Clark_Schur_DD_TT":
                    M_loc = (U_sc @ (D_sc @ D_sc.conj().T + T_sc @ T_sc.conj().T) @ U_sc.conj().T).real
                else:
                    M_loc = (U_sc @ (T_sc @ T_sc.conj().T) @ U_sc.conj().T).real
                tau[p_i] = C_clark * M_loc
        else:
            raise ValueError(sgs_mode)

        # Divergence of tau: -d_j tau_{ij}
        tau_g = tau.transpose(1, 2, 0).reshape(3, 3, N_loc, N_loc, N_loc)
        div_tau_h = np.zeros_like(uh)
        for i in range(3):
            for j in range(3):
                div_tau_h[i] += 1j * K_loc[j] * np.fft.fftn(tau_g[i, j])
        nlh -= div_tau_h * dealias

    return project_grid(nlh, kx, ky, kz, k2_safe) - nu_val * k2 * uh

# Evolve 32^3 DNS to t = 2.00 (400 steps)
n_steps_les = 400
uh32 = uh32_0.copy()
dns_KE_hist = []
for st in range(1, n_steps_les + 1):
    k1 = rhs_ns(uh32, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
    k2r = rhs_ns(uh32 + 0.5 * dt * k1, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
    k3 = rhs_ns(uh32 + 0.5 * dt * k2r, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
    k4 = rhs_ns(uh32 + dt * k3, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
    uh32 = project_grid(uh32 + (dt / 6.0) * (k1 + 2 * k2r + 2 * k3 + k4), kx32, ky32, kz32, k2s_32)
    if st % 100 == 0:
        uh16_ref = restrict_32_to_16(uh32)
        dns_KE_hist.append(float(0.5 * np.sum(np.abs(uh16_ref) ** 2) / (16 ** 6)))

kx16, ky16, kz16, k2_16, k2s_16, deal16 = make_grid(16)
uh16_ref_final = restrict_32_to_16(uh32)
E_ref_final = spectral_energy_shell(uh16_ref_final, k2_16, kmax=5)
KE_ref_final = float(np.sum(E_ref_final))

Delta_les = 2.0 * np.pi / 16.0  # grid spacing of 16^3 LES
les_modes = [None, "Smagorinsky", "Clark_Full", "Clark_Schur_DD_TT", "Clark_Schur_TT_only"]
les_res = {}

print(f"  Filtered 32^3 DNS Reference at t=2.00: KE_res={KE_ref_final:.5f} | E(k=1..5)={[round(x, 5) for x in E_ref_final]}")
print(f"  {'LES Model':22s} | {'Stable':>6s} | {'KE_err%':>8s} | {'Spec_L2%':>8s} | {'E(k=5)/Ref':>10s}")
print("  " + "-" * 68)

for mode in les_modes:
    mname = mode or "No_Model_ILES"
    uh16 = restrict_32_to_16(uh32_0).copy()
    stable = True
    for st in range(1, n_steps_les + 1):
        # Use RK2 midpoint for speed on 16^3 Schur (4096 pts * 2 evals * 400 steps is too slow if Python loop -> use dt=0.01, 200 steps RK2!)
        pass
    # Actually run dt_les = 0.01 (200 steps RK2) -> 400 RHS evals! Even faster: for Schur models, only 4096 pts takes ~0.12s/eval -> 400 evals = 48s.
    # Let's check speed: 120 steps with dt=0.015 (t=1.80) or RK2 with dt=0.02 (100 steps = 200 evals -> ~18s total across both Schur models!)
    dt_les = 0.02
    n_les = 100  # t = 2.00
    uh16 = restrict_32_to_16(uh32_0).copy()
    for st in range(1, n_les + 1):
        k1 = rhs_ns(uh16, kx16, ky16, kz16, k2_16, k2s_16, deal16, nu, sgs_mode=mode, Delta=Delta_les)
        k2r = rhs_ns(uh16 + 0.5 * dt_les * k1, kx16, ky16, kz16, k2_16, k2s_16, deal16, nu, sgs_mode=mode, Delta=Delta_les)
        uh16 = project_grid(uh16 + dt_les * k2r, kx16, ky16, kz16, k2s_16)
        if not np.all(np.isfinite(uh16)) or np.max(np.abs(uh16)) > 1e8:
            stable = False
            break
    if stable:
        E_mod = spectral_energy_shell(uh16, k2_16, kmax=5)
        KE_mod = float(np.sum(E_mod))
        ke_err = 100.0 * (KE_mod - KE_ref_final) / KE_ref_final
        spec_l2 = 100.0 * float(np.linalg.norm(E_mod - E_ref_final) / np.linalg.norm(E_ref_final))
        k5_rat = float(E_mod[4] / max(E_ref_final[4], 1e-12))
        les_res[mname] = {"stable": True, "KE_err_pct": ke_err, "spec_L2_pct": spec_l2, "E_k5_ratio": k5_rat, "E_k": E_mod.tolist()}
        print(f"  {mname:22s} | {'YES':>6s} | {ke_err:+7.2f}% | {spec_l2:7.2f}% | {k5_rat:10.3f}x")
    else:
        les_res[mname] = {"stable": False}
        print(f"  {mname:22s} | {'BLOWUP':>6s} |      N/A |      N/A |        N/A")

# =============================================================================
# 104.2 — 4D SU(3) (4x8^3): POLYAKOV-GAUGE CARTAN (DIAGONAL) vs. ROOT-SPACE (OFF-DIAG)
# =============================================================================
print("\n" + "=" * 78)
print("104.2 — 4D SU(3) (4x8^3) CARTAN (ABELIAN) vs. OFF-DIAGONAL (NON-ABELIAN) SPLIT")
print("=" * 78)

def su3_project_batch(M):
    u, _, vh = np.linalg.svd(M)
    U = np.matmul(u, vh)
    return U / (np.linalg.det(U)[..., None, None] ** (1.0 / 3.0))

def random_su3(eps, r):
    X = (r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3))) * eps
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    M = np.eye(3, dtype=np.complex128) + A + 0.5 * (A @ A)
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    return U / (np.linalg.det(U) ** (1.0 / 3.0))

def generate_su3(Nt, Ns, beta, n_sweeps=35, hot=False, seed=42):
    r = np.random.default_rng(seed)
    U = np.zeros((Nt, Ns, Ns, Ns, 4, 3, 3), dtype=np.complex128)
    U[..., 0, 0] = U[..., 1, 1] = U[..., 2, 2] = 1.0
    if hot:
        for idx in np.ndindex(Nt, Ns, Ns, Ns, 4):
            U[idx] = random_su3(1.2, r)
    eps = 0.25 if beta > 5.8 else 0.40
    pool = np.array([random_su3(eps, r) for _ in range(128)])
    t, x, y, z = np.indices((Nt, Ns, Ns, Ns))
    for _ in range(n_sweeps):
        for mu in range(4):
            for parity in (0, 1):
                staple = np.zeros((Nt, Ns, Ns, Ns, 3, 3), dtype=np.complex128)
                for nu in range(4):
                    if nu == mu:
                        continue
                    U_nu_pm = np.roll(U[:, :, :, :, nu], -1, axis=mu)
                    U_mu_pn = np.roll(U[:, :, :, :, mu], -1, axis=nu)
                    U_nu_0 = U[:, :, :, :, nu]
                    staple += np.einsum('...ij,...kj,...lk->...il', U_nu_pm, U_mu_pn.conj(), U_nu_0.conj())
                    staple += np.einsum('...ji,...kj,...kl->...il',
                                        np.roll(U_nu_pm, 1, axis=nu).conj(),
                                        np.roll(U[:, :, :, :, mu], 1, axis=nu).conj(),
                                        np.roll(U_nu_0, 1, axis=nu))
                mask = ((t + x + y + z) % 2 == parity)
                U_old = U[:, :, :, :, mu][mask]
                S_loc = staple[mask]
                U_new = np.einsum('nij,njk->nik', pool[r.integers(0, len(pool), size=U_old.shape[0])], U_old)
                dS = -(beta / 3.0) * np.real(np.einsum('nij,nji->n', U_new - U_old, S_loc))
                acc = (dS <= 0.0) | (r.random(size=dS.shape) < np.exp(-np.clip(dS, 0, 50)))
                U_old[acc] = U_new[acc]
                U[:, :, :, :, mu][mask] = U_old
    return U

def ape_smear(U, alpha=0.45, n_steps=4):
    U_cur = U.copy()
    for _ in range(n_steps):
        U_next = np.zeros_like(U_cur)
        for mu in range(4):
            staple = np.zeros(U_cur.shape[:4] + (3, 3), dtype=np.complex128)
            for nu in range(4):
                if nu == mu:
                    continue
                U_nu_pm = np.roll(U_cur[:, :, :, :, nu], -1, axis=mu)
                U_mu_pn = np.roll(U_cur[:, :, :, :, mu], -1, axis=nu)
                U_nu_0 = U_cur[:, :, :, :, nu]
                staple += np.einsum('...ij,...kj,...lk->...il', U_nu_pm, U_mu_pn.conj(), U_nu_0.conj())
                staple += np.einsum('...ji,...kj,...kl->...il',
                                    np.roll(U_nu_pm, 1, axis=nu).conj(),
                                    np.roll(U_cur[:, :, :, :, mu], 1, axis=nu).conj(),
                                    np.roll(U_nu_0, 1, axis=nu))
            U_next[:, :, :, :, mu] = su3_project_batch((1.0 - alpha) * U_cur[:, :, :, :, mu] + (alpha / 6.0) * staple)
        U_cur = U_next
    return U_cur

def su3_exact_log_batch(P):
    w, V = np.linalg.eig(P)
    ang = np.angle(w)
    ang = ang - np.mean(ang, axis=-1, keepdims=True)
    F = np.einsum('...ij,...j,...kj->...ik', V, ang, V.conj())
    return 0.5 * (F + np.swapaxes(F.conj(), -1, -2))

def polyakov_cartan_anatomy(U_sm):
    """
    Rotate all 6 exact field strengths F_log(x) into the local Polyakov-loop eigenbasis V_P(x):
      F_rot = V_P^dag F_log V_P = F_diag (Cartan/Abelian) + F_off (Root-space/Non-Abelian).
    Measure exact Cartan vs Off-Diagonal shares of Field Energy ||F||_F^2 and Topological Charge q_top!
    """
    Nt, Ns = U_sm.shape[0], U_sm.shape[1]
    # Polyakov loop at every (x, y, z) starting from t -> propagate along t
    # Compute Polyakov loop starting at each (t, x, y, z) so basis is gauge-covariant at every site!
    P_loop = np.broadcast_to(np.eye(3, dtype=np.complex128), (Nt, Ns, Ns, Ns, 3, 3)).copy()
    for step_t in range(Nt):
        U_t = np.roll(U_sm[:, :, :, :, 0], -step_t, axis=0)
        P_loop = np.matmul(P_loop, U_t)
    _, V_P = np.linalg.eig(P_loop)  # unitary basis diagonalizing local Polyakov loop

    planes = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    Fd_list, Fo_list = [], []
    E_diag = 0.0
    E_off = 0.0
    for mu, nu in planes:
        U_mu = U_sm[:, :, :, :, mu]
        U_nu_pm = np.roll(U_sm[:, :, :, :, nu], -1, axis=mu)
        U_mu_pn = np.roll(U_sm[:, :, :, :, mu], -1, axis=nu)
        U_nu = U_sm[:, :, :, :, nu]
        P = np.einsum('...ij,...jk,...lk,...ml->...im', U_mu, U_nu_pm, U_mu_pn.conj(), U_nu.conj())
        F = su3_exact_log_batch(P)
        # Rotate into local Polyakov eigenbasis
        F_rot = np.einsum('...ji,...jk,...kl->...il', V_P.conj(), F, V_P)
        # Split into diagonal (Cartan) and off-diagonal (Root-space)
        F_d = np.zeros_like(F_rot)
        for c in range(3):
            F_d[..., c, c] = F_rot[..., c, c]
        F_o = F_rot - F_d
        Fd_list.append(F_d)
        Fo_list.append(F_o)
        E_diag += float(np.sum(np.abs(F_d) ** 2))
        E_off += float(np.sum(np.abs(F_o) ** 2))

    # Exact topological charge decomposition: Tr(F_a F_b) = Tr(F_d,a F_d,b) + Tr(F_o,a F_o,b) (Cross trace is IDENTICALLY ZERO!)
    def q_from_list(L):
        return np.real(
            np.trace(np.matmul(L[0], L[5]), axis1=-2, axis2=-1)
            - np.trace(np.matmul(L[1], L[4]), axis1=-2, axis2=-1)
            + np.trace(np.matmul(L[2], L[3]), axis1=-2, axis2=-1)
        )
    q_d = q_from_list(Fd_list)
    q_o = q_from_list(Fo_list)
    q_tot = q_d + q_o
    # Note: Cartan has 2 DOF out of 8 su(3) generators (isotropic Haar baseline = 2/8 = 25.0%!)
    return {
        "cartan_energy_pct": 100.0 * E_diag / (E_diag + E_off),
        "offdiag_energy_pct": 100.0 * E_off / (E_diag + E_off),
        "cartan_q2_share_pct": 100.0 * float(np.sum(q_d ** 2)) / max(float(np.sum(q_d ** 2) + np.sum(q_o ** 2)), 1e-12),
        "offdiag_q2_share_pct": 100.0 * float(np.sum(q_o ** 2)) / max(float(np.sum(q_d ** 2) + np.sum(q_o ** 2)), 1e-12),
        "q_rms_total": float(np.sqrt(np.mean(q_tot ** 2))),
    }

su3_cartan = {}
print("  (Isotropic SU(3) Haar baseline: Cartan = 2/8 = 25.0%, Off-Diag = 6/8 = 75.0%)")
for lbl, beta, hot, sd in [("b5.2_conf", 5.2, True, 501), ("b5.7_hot", 5.7, True, 502),
                           ("b5.7_cold", 5.7, False, 503), ("b6.2_decf", 6.2, False, 504)]:
    U_sm = ape_smear(generate_su3(4, 8, beta, n_sweeps=35, hot=hot, seed=sd), alpha=0.45, n_steps=4)
    res_c = polyakov_cartan_anatomy(U_sm)
    su3_cartan[lbl] = res_c
    print(f"  {lbl:10s}: Field Energy (Cartan={res_c['cartan_energy_pct']:5.2f}% vs OffDiag={res_c['offdiag_energy_pct']:5.2f}%) | "
          f"q_top^2 Share (Cartan={res_c['cartan_q2_share_pct']:5.2f}% vs OffDiag={res_c['offdiag_q2_share_pct']:5.2f}%)")

# =============================================================================
# 104.3 — SCHUR ANATOMY (H H^H = D D^H + T T^H + CROSS) IN ANDERSON & SPIN GLASS
# =============================================================================
print("\n" + "=" * 78)
print("104.3 — SCHUR OPERATOR ANATOMY (D D^H vs T T^H vs CROSS) IN QUANTUM DOMAINS")
print("=" * 78)

def build_3d_anderson(L, W, g=1.5, seed=42):
    r = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    np.fill_diagonal(H, r.uniform(-W / 2.0, W / 2.0, size=N))
    fx, bx = np.exp(g / L), np.exp(-g / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] -= fx; H[jx, i] -= bx
                H[i, jy] -= 1.0; H[jy, i] -= 1.0
                H[i, jz] -= 1.0; H[jz, i] -= 1.0
    return H

def build_2d_spin_glass(L, p_af, g=1.5, seed=42):
    r = np.random.default_rng(seed)
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g / L), np.exp(-g / L)
    sx = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    sy = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            jx = ((x + 1) % L) * L + y
            jy = x * L + ((y + 1) % L)
            H[i, jx] -= sx[x, y] * fx; H[jx, i] -= sx[x, y] * bx
            H[i, jy] -= sy[x, y]; H[jy, i] -= sy[x, y]
            H[i, i] += 2.0; H[jx, jx] += 1.0; H[jy, jy] += 1.0
    return H

def schur_gram_anatomy(H):
    """Exact Schur decomposition of H H^H = U (D D^H + T T^H + D T^H + T D^H) U^H."""
    R_sc, _ = schur(H, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    G_tot = R_sc @ R_sc.conj().T
    G_DD = D_sc @ D_sc.conj().T
    G_TT = T_sc @ T_sc.conj().T
    G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
    # Frobenius shares and trace shares (Note: Tr(G_CR) == 0 IDENTICALLY — exact zero-trace cross-term!)
    nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
    dd_f = float(np.linalg.norm(G_DD, 'fro'))
    tt_f = float(np.linalg.norm(G_TT, 'fro'))
    cr_f = float(np.linalg.norm(G_CR, 'fro'))
    tot_f = float(np.linalg.norm(G_tot, 'fro'))
    tr_cr = float(np.abs(np.trace(G_CR)))
    return {
        "T_frob2_pct": nn_pct,
        "DD_over_tot": dd_f / tot_f,
        "TT_over_tot": tt_f / tot_f,
        "Cross_over_tot": cr_f / tot_f,
        "Cross_trace_exact": tr_cr,
    }

q_anatomy = {}
for lbl, H_mat in [
    ("And3D_W=4.0", build_3d_anderson(6, 4.0, g=1.5, seed=601)),
    ("And3D_W=16.5", build_3d_anderson(6, 16.5, g=1.5, seed=601)),
    ("And3D_W=30.0", build_3d_anderson(6, 30.0, g=1.5, seed=601)),
    ("SG2D_p=0.02", build_2d_spin_glass(12, 0.02, g=1.5, seed=602)),
    ("SG2D_p=0.109", build_2d_spin_glass(12, 0.109, g=1.5, seed=602)),
    ("SG2D_p=0.50", build_2d_spin_glass(12, 0.50, g=1.5, seed=602)),
]:
    an = schur_gram_anatomy(H_mat)
    q_anatomy[lbl] = an
    print(f"  {lbl:14s}: ||T||^2/||H||^2={an['T_frob2_pct']:5.2f}% | "
          f"||DD^H||/G={an['DD_over_tot']:.3f} | ||TT^H||/G={an['TT_over_tot']:.3f} | "
          f"||Cross||/G={an['Cross_over_tot']:.3f} (|Tr(Cross)|={an['Cross_trace_exact']:.1e})")

out = {
    "meta": {"pass": 104, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_104_1_les_aposteriori": {"ref_KE": KE_ref_final, "ref_Ek": E_ref_final.tolist(), "models": les_res},
    "exp_104_2_su3_cartan_anatomy": su3_cartan,
    "exp_104_3_quantum_schur_anatomy": q_anatomy
}
out_path = os.path.join(SCRIPT_DIR, "pass104_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 104 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
