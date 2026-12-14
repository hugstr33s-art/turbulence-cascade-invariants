#!/usr/bin/env python3
"""
Pass 101: The Halo-Core Duality —
  101.1: 3D Navier-Stokes (32^3) Dynamic Shear-Halo vs. Tube-Core & Betti-1 Loop Nucleation
  101.2: 4D Navier-Stokes (12^4) Extension of the Non-Normal Shear-Halo Stretching Engine
  101.3: 4D SU(3) (4x8^3, APE-Smeared) Action Cores vs. Non-Abelian Commutator Halos & chi_4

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
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v1 as osv1

t0_global = time.perf_counter()
rng = np.random.default_rng(101001)

def phase_randomized_null(field, r):
    F = np.fft.rfftn(field)
    mag = np.abs(F)
    phases = r.uniform(0, 2 * np.pi, size=F.shape)
    F_rand = mag * np.exp(1j * phases)
    F_rand.flat[0] = F.flat[0]
    return np.fft.irfftn(F_rand, s=field.shape, axes=tuple(range(field.ndim)))

# =============================================================================
# 101.1 — 3D NAVIER-STOKES (32^3) SHEAR-HALO STRETCHING & BETTI-1 NUCLEATION
# =============================================================================
print("=" * 76)
print("101.1 — 3D NS (32^3) DYNAMIC SHEAR-HALO STRETCHING & BETTI-1 LOOP NUCLEATION")
print("=" * 76)

N = 32
nu = 0.010
dt = 0.005
k1d = np.fft.fftfreq(N, d=1.0 / N)
kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
k2 = kx**2 + ky**2 + kz**2
k2_safe = np.where(k2 == 0, 1.0, k2)
dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
K_vec = [kx, ky, kz]

x = np.linspace(0, 2 * np.pi, N, endpoint=False)
Xg, Yg, Zg = np.meshgrid(x, x, x, indexing='ij')
u = np.zeros((3, N, N, N))
u[0] = np.sin(Xg) * np.cos(Yg) * np.cos(Zg) + 0.15 * np.sin(2 * Yg) * np.cos(Zg)
u[1] = -np.cos(Xg) * np.sin(Yg) * np.cos(Zg) + 0.15 * np.sin(2 * Zg) * np.cos(Xg)
u[2] = 0.15 * np.sin(2 * Xg) * np.cos(Yg)
uh = np.array([np.fft.fftn(u[i]) for i in range(3)])

def project3(uh_in):
    kdu = kx * uh_in[0] + ky * uh_in[1] + kz * uh_in[2]
    uh_in[0] -= kx * kdu / k2_safe
    uh_in[1] -= ky * kdu / k2_safe
    uh_in[2] -= kz * kdu / k2_safe
    uh_in[:, 0, 0, 0] = 0.0
    return uh_in

uh = project3(uh)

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

ns3d_timeline = []
n_steps_3d = 480  # t = 0 to 2.40
sample_every = 60  # every 0.30

for step in range(1, n_steps_3d + 1):
    k1 = rhs3(uh)
    k2_r = rhs3(uh + 0.5 * dt * k1)
    k3 = rhs3(uh + 0.5 * dt * k2_r)
    k4 = rhs3(uh + dt * k3)
    uh = project3(uh + (dt / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))

    if step % sample_every == 0:
        t_now = round(step * dt, 2)
        A = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j in range(3):
                A[i, j] = np.fft.ifftn(1j * K_vec[j] * uh[i]).real
        pts = N ** 3
        Af = A.reshape(3, 3, pts).transpose(2, 0, 1)
        wx = A[2, 1] - A[1, 2]; wy = A[0, 2] - A[2, 0]; wz = A[1, 0] - A[0, 1]
        wf = np.stack([wx, wy, wz], axis=-1).reshape(pts, 3)
        ens = np.sum(wf ** 2, axis=1)
        S = 0.5 * (Af + np.swapaxes(Af, 1, 2))
        stretch = np.einsum('ni,nij,nj->n', wf, S, wf) / np.maximum(ens, 1e-12)
        ev = np.linalg.eigvals(Af)
        Af2 = np.sum(Af ** 2, axis=(1, 2))
        Tf2 = np.maximum(Af2 - np.sum(np.abs(ev) ** 2, axis=1), 0.0)
        nn = Tf2 / np.maximum(Af2, 1e-12)

        m_core = ens >= np.quantile(ens, 0.95)
        m_halo = (Tf2 >= np.quantile(Tf2, 0.95)) & (~m_core)

        # Betti-1 loop nucleation at volume-matched top-6% of |w| vs ||T||^2 vs null
        w_grid = np.sqrt(ens).reshape(N, N, N)
        T_grid = np.sqrt(Tf2).reshape(N, N, N)
        b0_w, b1_w, _, _ = osv1.exact_3d_betti_periodic(w_grid >= np.quantile(w_grid, 0.94))
        b0_T, b1_T, _, _ = osv1.exact_3d_betti_periodic(T_grid >= np.quantile(T_grid, 0.94))
        # Null comparison for |w| and ||T||
        wn = phase_randomized_null(w_grid, rng)
        Tn = phase_randomized_null(T_grid, rng)
        _, b1_wn, _, _ = osv1.exact_3d_betti_periodic(wn >= np.quantile(wn, 0.94))
        _, b1_Tn, _, _ = osv1.exact_3d_betti_periodic(Tn >= np.quantile(Tn, 0.94))

        row = {
            "t": t_now,
            "mean_ens": float(np.mean(ens)),
            "core_stretch": float(np.median(stretch[m_core])),
            "halo_stretch": float(np.median(stretch[m_halo])),
            "core_NN": float(np.median(nn[m_core])),
            "halo_NN": float(np.median(nn[m_halo])),
            "b1_core_mask": int(b1_w), "b1_core_null": int(b1_wn),
            "b1_halo_mask": int(b1_T), "b1_halo_null": int(b1_Tn),
        }
        ns3d_timeline.append(row)
        print(f"  t={t_now:4.2f} | <Ens>={row['mean_ens']:.3f} | "
              f"Stretch(Core={row['core_stretch']:+.3f} vs Halo={row['halo_stretch']:+.3f}) | "
              f"b1(Core={b1_w:2d} [null {b1_wn:2d}] vs Halo={b1_T:2d} [null {b1_Tn:2d}])")

# =============================================================================
# 101.2 — 4D NAVIER-STOKES (12^4) SHEAR-HALO vs. CORE STRETCHING ENGINE
# =============================================================================
print("\n" + "=" * 76)
print("101.2 — 4D NS (12^4) NON-NORMAL SHEAR-HALO vs. 4D VORTICITY-CORE ENGINE")
print("=" * 76)

N4 = 12
nu4 = 0.03
dt4 = 0.005
k1d4 = np.fft.fftfreq(N4, d=1.0 / N4)
K4 = np.meshgrid(k1d4, k1d4, k1d4, k1d4, indexing='ij')
k2_4 = sum(ki**2 for ki in K4)
k2_4_safe = np.where(k2_4 == 0, 1.0, k2_4)
dealias4 = np.ones((N4, N4, N4, N4), dtype=bool)
for ki in K4:
    dealias4 &= (np.abs(ki) < N4 / 3.0)

x4 = np.linspace(0, 2 * np.pi, N4, endpoint=False)
X4 = np.meshgrid(x4, x4, x4, x4, indexing='ij')
u4 = np.zeros((4, N4, N4, N4, N4))
u4[0] = np.sin(X4[0]) * np.cos(X4[1]) * np.cos(X4[2]) * np.cos(X4[3])
u4[1] = -np.cos(X4[0]) * np.sin(X4[1]) * np.cos(X4[2]) * np.cos(X4[3])
u4[2] = 0.6 * np.sin(X4[2]) * np.cos(X4[3]) * np.cos(X4[0]) + 0.2 * np.sin(2 * X4[1])
u4[3] = -0.6 * np.cos(X4[2]) * np.sin(X4[3]) * np.cos(X4[0]) + 0.2 * np.sin(2 * X4[0])
uh4 = np.array([np.fft.fftn(u4[i]) for i in range(4)])

def project4(uh_in):
    kdu = sum(K4[i] * uh_in[i] for i in range(4))
    for i in range(4):
        uh_in[i] -= K4[i] * kdu / k2_4_safe
    uh_in[:, 0, 0, 0, 0] = 0.0
    return uh_in

uh4 = project4(uh4)

def rhs4(uh_in):
    uh_d = uh_in * dealias4
    ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(4)])
    nlh = np.zeros_like(uh_in)
    for i in range(4):
        adv = np.zeros((N4, N4, N4, N4))
        for j in range(4):
            adv += ur[j] * np.fft.ifftn(1j * K4[j] * uh_d[i]).real
        nlh[i] = -np.fft.fftn(adv) * dealias4
    return project4(nlh) - nu4 * k2_4 * uh_in

ns4d_timeline = []
n_steps_4d = 240  # t = 0 to 1.20
sample4 = 40      # every 0.20

for step in range(1, n_steps_4d + 1):
    k1 = rhs4(uh4)
    k2_r = rhs4(uh4 + 0.5 * dt4 * k1)
    k3 = rhs4(uh4 + 0.5 * dt4 * k2_r)
    k4 = rhs4(uh4 + dt4 * k3)
    uh4 = project4(uh4 + (dt4 / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))

    if step % sample4 == 0:
        t_now = round(step * dt4, 2)
        A4 = np.zeros((4, 4, N4, N4, N4, N4))
        for i in range(4):
            for j in range(4):
                A4[i, j] = np.fft.ifftn(1j * K4[j] * uh4[i]).real
        pts4 = N4 ** 4
        Af4 = A4.reshape(4, 4, pts4).transpose(2, 0, 1)  # (pts4, 4, 4)
        S4 = 0.5 * (Af4 + np.swapaxes(Af4, 1, 2))
        Om4 = 0.5 * (Af4 - np.swapaxes(Af4, 1, 2))
        ens4 = np.sum(Om4 ** 2, axis=(1, 2))
        # Exact 4D enstrophy production rate: -Tr(Om4 @ Om4 @ S4) / ens4 = sum_{i,j,k} Om_{ij} S_{jk} Om_{ik} / ens4
        # Note: in 3D, sum_{i,j,k} Om_{ij} S_{jk} Om_{ik} = -1/4 (w^T S w) + 1/4 |w|^2 Tr(S) = -1/4 (w^T S w).
        # Let's use exact enstrophy production sign: d/dt (1/2 ||Om||_F^2) has nonlinear term -2 Tr(Om^T S Om) = +2 Tr(Om S Om)
        # Wait: for skew-symmetric Om (Om^T = -Om), d_t Om = -(Om S + S Om) -> 1/2 d_t Tr(Om^T Om) = -Tr(Om^T (Om S + S Om)) = -2 Tr(Om^T Om S) = +2 Tr(Om^2 S)!
        # Let's check sign in 3D: Om_{ij} = -1/2 eps_{ijk} w_k => (Om^2)_{ik} = 1/4 (w_i w_k - |w|^2 delta_{ik}) => Tr(Om^2 S) = +1/4 (w^T S w) (since Tr(S)=0)!
        # So +4 * Tr(Om4 @ Om4 @ S4) / ens4 matches (w^T S w)/|w|^2 with exact positive stretching sign!
        om2 = np.matmul(Om4, Om4)
        stretch4 = 4.0 * np.einsum('nij,nji->n', om2, S4) / np.maximum(ens4, 1e-12)

        ev4 = np.linalg.eigvals(Af4)
        Af4_2 = np.sum(Af4 ** 2, axis=(1, 2))
        Tf4_2 = np.maximum(Af4_2 - np.sum(np.abs(ev4) ** 2, axis=1), 0.0)
        nn4 = Tf4_2 / np.maximum(Af4_2, 1e-12)

        m_core4 = ens4 >= np.quantile(ens4, 0.95)
        m_halo4 = (Tf4_2 >= np.quantile(Tf4_2, 0.95)) & (~m_core4)
        row4 = {
            "t": t_now,
            "mean_ens4": float(np.mean(ens4)),
            "core_stretch4": float(np.median(stretch4[m_core4])),
            "halo_stretch4": float(np.median(stretch4[m_halo4])),
            "core_NN4": float(np.median(nn4[m_core4])),
            "halo_NN4": float(np.median(nn4[m_halo4])),
        }
        ns4d_timeline.append(row4)
        print(f"  t={t_now:4.2f} | <Ens4>={row4['mean_ens4']:.3f} | "
              f"Stretch4(Core={row4['core_stretch4']:+.3f} vs Halo={row4['halo_stretch4']:+.3f}) | "
              f"NN4(Core={row4['core_NN4']:.3f} vs Halo={row4['halo_NN4']:.3f})")

# =============================================================================
# 101.3 — 4D SU(3) (4x8^3, APE-SMEARED) ACTION CORES vs. NON-ABELIAN COMMUTATOR HALOS
# =============================================================================
print("\n" + "=" * 76)
print("101.3 — 4D SU(3) (4x8^3, APE-SMEARED) ACTION CORES vs. NON-ABELIAN HALOS")
print("=" * 76)

def su3_project_batch(M):
    u, _, vh = np.linalg.svd(M)
    U = np.matmul(u, vh)
    det = np.linalg.det(U)
    return U / (det[..., None, None] ** (1.0 / 3.0))

def random_su3(eps, r):
    X = (r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3))) * eps
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    M = np.eye(3, dtype=np.complex128) + A + 0.5 * (A @ A)
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    return U / (np.linalg.det(U) ** (1.0 / 3.0))

def generate_su3(Nt, Ns, beta, n_sweeps=30, hot=False, seed=42):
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
            V = (1.0 - alpha) * U_cur[:, :, :, :, mu] + (alpha / 6.0) * staple
            U_next[:, :, :, :, mu] = su3_project_batch(V)
        U_cur = U_next
    return U_cur

def su3_field_strength_and_halos(U_sm):
    """Compute local 4D action density, non-Abelian commutator ||[F_ab, F_cd]||_F, and |q_top|."""
    Nt, Ns = U_sm.shape[0], U_sm.shape[1]
    # 6 oriented planes (mu < nu)
    planes = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    F_list = []
    act = np.zeros((Nt, Ns, Ns, Ns))
    for mu, nu in planes:
        U_mu = U_sm[:, :, :, :, mu]
        U_nu_pm = np.roll(U_sm[:, :, :, :, nu], -1, axis=mu)
        U_mu_pn = np.roll(U_sm[:, :, :, :, mu], -1, axis=nu)
        U_nu = U_sm[:, :, :, :, nu]
        P = np.einsum('...ij,...jk,...lk,...ml->...im', U_mu, U_nu_pm, U_mu_pn.conj(), U_nu.conj())
        act += 1.0 - np.real(np.trace(P, axis1=-2, axis2=-1)) / 3.0
        # Traceless anti-Hermitian field strength F_{mu nu} = (P - P^dag) / (2i) - trace
        F = (P - np.swapaxes(P.conj(), -1, -2)) / 2.0j
        tr = np.trace(F, axis1=-2, axis2=-1)[..., None, None] / 3.0
        F = F - tr * np.eye(3)
        F_list.append(F)

    # Non-Abelian commutator strength across all pairs of distinct planes
    comm_tot = np.zeros((Nt, Ns, Ns, Ns))
    for a in range(6):
        for b in range(a + 1, 6):
            C_ab = np.matmul(F_list[a], F_list[b]) - np.matmul(F_list[b], F_list[a])
            comm_tot += np.linalg.norm(C_ab, axis=(-2, -1))
    # Dimensionless non-Abelian ratio: comm_tot / (act + eps)
    na_ratio = comm_tot / np.maximum(act, 1e-6)
    # Topological charge density |q_top| ~ |Tr(F01 F23 - F02 F13 + F03 F12)|
    q_top = np.abs(np.real(
        np.trace(np.matmul(F_list[0], F_list[5]), axis1=-2, axis2=-1)
        - np.trace(np.matmul(F_list[1], F_list[4]), axis1=-2, axis2=-1)
        + np.trace(np.matmul(F_list[2], F_list[3]), axis1=-2, axis2=-1)
    ))
    return act, comm_tot, na_ratio, q_top

su3_res = {}
for lbl, beta, hot, sd in [("confined_b5.2", 5.2, True, 1011), ("deconfined_b6.2", 6.2, False, 1012)]:
    U_raw = generate_su3(4, 8, beta, n_sweeps=30, hot=hot, seed=sd)
    U_sm = ape_smear(U_raw, alpha=0.45, n_steps=4)
    act, comm, na_rat, q_top = su3_field_strength_and_halos(U_sm)

    a_f, c_f, r_f, q_f = act.ravel(), comm.ravel(), na_rat.ravel(), q_top.ravel()
    r_act_comm = float(spearmanr(a_f, c_f).statistic)
    r_act_narat = float(spearmanr(a_f, r_f).statistic)
    r_comm_qtop = float(spearmanr(c_f, q_f).statistic)

    m_core = a_f >= np.quantile(a_f, 0.95)
    m_halo = (r_f >= np.quantile(r_f, 0.95)) & (~m_core)
    m_bg = a_f <= np.quantile(a_f, 0.50)

    # 4D hypercubical Euler chi_4 at top-10% for Action Core vs Non-Abelian Ratio Halo vs exact-PSD null
    chi4_act = osv1.exact_4d_euler_periodic(act >= np.quantile(act, 0.90))
    chi4_act_n = osv1.exact_4d_euler_periodic(phase_randomized_null(act, rng) >= np.quantile(phase_randomized_null(act, rng), 0.90))
    chi4_comm = osv1.exact_4d_euler_periodic(comm >= np.quantile(comm, 0.90))
    chi4_comm_n = osv1.exact_4d_euler_periodic(phase_randomized_null(comm, rng) >= np.quantile(phase_randomized_null(comm, rng), 0.90))

    su3_res[lbl] = {
        "spearman_act_vs_comm": r_act_comm,
        "spearman_act_vs_na_ratio": r_act_narat,
        "spearman_comm_vs_qtop": r_comm_qtop,
        "core_na_ratio_med": float(np.median(r_f[m_core])),
        "halo_na_ratio_med": float(np.median(r_f[m_halo])),
        "bg_na_ratio_med": float(np.median(r_f[m_bg])),
        "core_qtop_med": float(np.median(q_f[m_core])),
        "halo_qtop_med": float(np.median(q_f[m_halo])),
        "chi4_act_top10": int(chi4_act), "chi4_act_null": int(chi4_act_n),
        "chi4_comm_top10": int(chi4_comm), "chi4_comm_null": int(chi4_comm_n),
    }
    print(f"  4D SU(3) {lbl:15s}: r(Act,Comm)={r_act_comm:+.3f} | r(Act,NA_ratio)={r_act_narat:+.3f} | r(Comm,|q_top|)={r_comm_qtop:+.3f}")
    print(f"    NA_ratio med: Core={su3_res[lbl]['core_na_ratio_med']:.2f} vs Halo={su3_res[lbl]['halo_na_ratio_med']:.2f} vs BG={su3_res[lbl]['bg_na_ratio_med']:.2f} | "
          f"|q_top| med: Core={su3_res[lbl]['core_qtop_med']:.4f} vs Halo={su3_res[lbl]['halo_qtop_med']:.4f}")
    print(f"    chi_4(top-10%): Act={chi4_act:+d} (null {chi4_act_n:+d}) | Comm={chi4_comm:+d} (null {chi4_comm_n:+d})")

out = {
    "meta": {"pass": 101, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_101_1_ns3d_32_halo_betti": ns3d_timeline,
    "exp_101_2_ns4d_12_halo_engine": ns4d_timeline,
    "exp_101_3_su3_4x8_action_vs_comm_halo": su3_res
}
out_path = os.path.join(SCRIPT_DIR, "pass101_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 101 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
