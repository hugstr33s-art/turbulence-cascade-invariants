#!/usr/bin/env python3
"""
Pass 102: Ruthless Adversarial Audit of Pass 101 —
  102.1: Exact Lie-Algebra Log F_log = -i log(P) vs. F_sin = (P - P^dag)/(2i)
         + Scale-Free Non-Abelianity eta_NA across 4D SU(3) (4x8^3, beta=5.2, 5.7h, 5.7c, 6.2)
  102.2: Isotropic Random-Phase 3D Navier-Stokes (32^3, 2 seeds, ZERO Taylor-Green symmetry)
         Shear-Halo Stretching & Betti-1 Loop Nucleation Stress Test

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
rng = np.random.default_rng(102001)

def phase_randomized_null(field, r):
    F = np.fft.rfftn(field)
    mag = np.abs(F)
    phases = r.uniform(0, 2 * np.pi, size=F.shape)
    F_rand = mag * np.exp(1j * phases)
    F_rand.flat[0] = F.flat[0]
    return np.fft.irfftn(F_rand, s=field.shape, axes=tuple(range(field.ndim)))

# =============================================================================
# 102.1 — EXACT LIE-ALGEBRA LOGARITHM AUDIT ON 4D SU(3) (4x8^3)
# =============================================================================
print("=" * 78)
print("102.1 — EXACT LIE-ALGEBRA LOG F_log = -i log(P) vs F_sin AUDIT ON 4D SU(3)")
print("=" * 78)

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
            V = (1.0 - alpha) * U_cur[:, :, :, :, mu] + (alpha / 6.0) * staple
            U_next[:, :, :, :, mu] = su3_project_batch(V)
        U_cur = U_next
    return U_cur

def su3_exact_log_batch(P):
    """Exact Hermitian Lie-algebra generator F_log = -i log(P) for batch of SU(3) matrices."""
    # P is (..., 3, 3) unitary -> np.linalg.eig gives unitary eigenvectors
    w, V = np.linalg.eig(P)
    # Eigenangles in (-pi, pi]
    angles = np.angle(w)
    # Enforce tracelessness (sum of angles = 0 mod 2pi -> subtract mean)
    angles = angles - np.mean(angles, axis=-1, keepdims=True)
    # Reconstruct F = V @ diag(angles) @ V^dag (Hermitian!)
    F = np.einsum('...ij,...j,...kj->...ik', V, angles, V.conj())
    # Symmetrize Hermitian numerically
    return 0.5 * (F + np.swapaxes(F.conj(), -1, -2))

def analyze_su3_config(U_sm):
    Nt, Ns = U_sm.shape[0], U_sm.shape[1]
    planes = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    F_sin_list, F_log_list = [], []
    act = np.zeros((Nt, Ns, Ns, Ns))
    for mu, nu in planes:
        U_mu = U_sm[:, :, :, :, mu]
        U_nu_pm = np.roll(U_sm[:, :, :, :, nu], -1, axis=mu)
        U_mu_pn = np.roll(U_sm[:, :, :, :, mu], -1, axis=nu)
        U_nu = U_sm[:, :, :, :, nu]
        P = np.einsum('...ij,...jk,...lk,...ml->...im', U_mu, U_nu_pm, U_mu_pn.conj(), U_nu.conj())
        act += 1.0 - np.real(np.trace(P, axis1=-2, axis2=-1)) / 3.0
        # Sine proxy
        Fs = (P - np.swapaxes(P.conj(), -1, -2)) / 2.0j
        Fs = Fs - (np.trace(Fs, axis1=-2, axis2=-1)[..., None, None] / 3.0) * np.eye(3)
        F_sin_list.append(Fs)
        # Exact log
        F_log_list.append(su3_exact_log_batch(P))

    def comm_metrics(F_list):
        comm = np.zeros((Nt, Ns, Ns, Ns))
        denom = np.zeros((Nt, Ns, Ns, Ns))
        norms = [np.linalg.norm(F, axis=(-2, -1)) for F in F_list]
        for a in range(6):
            for b in range(a + 1, 6):
                C = np.matmul(F_list[a], F_list[b]) - np.matmul(F_list[b], F_list[a])
                comm += np.linalg.norm(C, axis=(-2, -1))
                denom += norms[a] * norms[b]
        eta_na = comm / np.maximum(denom, 1e-12)
        q_top = np.abs(np.real(
            np.trace(np.matmul(F_list[0], F_list[5]), axis1=-2, axis2=-1)
            - np.trace(np.matmul(F_list[1], F_list[4]), axis1=-2, axis2=-1)
            + np.trace(np.matmul(F_list[2], F_list[3]), axis1=-2, axis2=-1)
        ))
        return comm, eta_na, q_top

    c_sin, eta_sin, _ = comm_metrics(F_sin_list)
    c_log, eta_log, q_log = comm_metrics(F_log_list)

    a_f = act.ravel()
    cl_f = c_log.ravel()
    el_f = eta_log.ravel()
    ql_f = q_log.ravel()

    m_core = a_f >= np.quantile(a_f, 0.95)
    m_halo = (el_f >= np.quantile(el_f, 0.95)) & (~m_core)
    m_bg = a_f <= np.quantile(a_f, 0.50)

    return {
        "mean_act": float(np.mean(act)),
        "r_act_csin": float(spearmanr(a_f, c_sin.ravel()).statistic),
        "r_act_clog": float(spearmanr(a_f, cl_f).statistic),
        "r_act_etalog": float(spearmanr(a_f, el_f).statistic),
        "r_clog_qlog": float(spearmanr(cl_f, ql_f).statistic),
        "eta_core": float(np.median(el_f[m_core])),
        "eta_halo": float(np.median(el_f[m_halo])),
        "eta_bg": float(np.median(el_f[m_bg])),
        "qtop_core": float(np.median(ql_f[m_core])),
        "qtop_halo": float(np.median(ql_f[m_halo])),
    }

su3_audit = {}
phases = [
    ("b5.2_conf", 5.2, True, [201, 202]),
    ("b5.7_hot",  5.7, True, [203, 204]),
    ("b5.7_cold", 5.7, False, [205, 206]),
    ("b6.2_decf", 6.2, False, [207, 208]),
]
for lbl, beta, hot, seeds in phases:
    runs = []
    for sd in seeds:
        U_raw = generate_su3(4, 8, beta, n_sweeps=35, hot=hot, seed=sd)
        U_sm = ape_smear(U_raw, alpha=0.45, n_steps=4)
        runs.append(analyze_su3_config(U_sm))
    avg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    su3_audit[lbl] = {"mean": avg, "runs": runs}
    print(f"  {lbl:10s} (<Act>={avg['mean_act']:.3f}): "
          f"r(Act,C_sin)={avg['r_act_csin']:+.3f} vs r(Act,C_log)={avg['r_act_clog']:+.3f} | "
          f"r(Act,eta_log)={avg['r_act_etalog']:+.3f} | "
          f"eta(Core={avg['eta_core']:.3f}, Halo={avg['eta_halo']:.3f}, BG={avg['eta_bg']:.3f})")

# =============================================================================
# 102.2 — ISOTROPIC RANDOM-PHASE 3D NS (32^3, ZERO TAYLOR-GREEN SYMMETRY)
# =============================================================================
print("\n" + "=" * 78)
print("102.2 — ISOTROPIC RANDOM-PHASE 3D NS (32^3, 2 SEEDS) SHEAR-HALO & BETTI-1")
print("=" * 78)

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

def init_isotropic_random_3d(seed):
    r = np.random.default_rng(seed)
    # Random Gaussian real fields filtered to isotropic shell 1 <= |k| <= 3.5
    u0 = r.normal(size=(3, N, N, N))
    uh0 = np.array([np.fft.fftn(u0[i]) for i in range(3)])
    band = (kmag >= 1.0) & (kmag <= 3.5)
    uh0 *= band
    uh0 = project3(uh0)
    # Normalize RMS velocity to 1.0
    ur = np.array([np.fft.ifftn(uh0[i]).real for i in range(3)])
    rms = np.sqrt(np.mean(np.sum(ur ** 2, axis=0)))
    uh0 /= max(rms, 1e-12)
    return uh0

iso_results = {}
for sd in [701, 702]:
    uh = init_isotropic_random_3d(sd)
    tl = []
    print(f"\n  --- Isotropic Random-Phase 3D NS (32^3, seed={sd}) ---")
    for step in range(1, 361):  # t = 0 to 1.80
        k1 = rhs3(uh)
        k2_r = rhs3(uh + 0.5 * dt * k1)
        k3 = rhs3(uh + 0.5 * dt * k2_r)
        k4 = rhs3(uh + dt * k3)
        uh = project3(uh + (dt / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))

        if step % 60 == 0:  # every 0.30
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

            w_grid = np.sqrt(ens).reshape(N, N, N)
            T_grid = np.sqrt(Tf2).reshape(N, N, N)
            _, b1_w, _, _ = osv1.exact_3d_betti_periodic(w_grid >= np.quantile(w_grid, 0.94))
            _, b1_T, _, _ = osv1.exact_3d_betti_periodic(T_grid >= np.quantile(T_grid, 0.94))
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
                "b1_core": int(b1_w), "b1_core_null": int(b1_wn),
                "b1_halo": int(b1_T), "b1_halo_null": int(b1_Tn),
            }
            tl.append(row)
            print(f"    t={t_now:4.2f} | <Ens>={row['mean_ens']:.2f} | "
                  f"Stretch(Core={row['core_stretch']:+.3f} vs Halo={row['halo_stretch']:+.3f}) | "
                  f"NN(Core={row['core_NN']:.2f} vs Halo={row['halo_NN']:.2f}) | "
                  f"b1(Core={b1_w:2d}[n={b1_wn:2d}] vs Halo={b1_T:2d}[n={b1_Tn:2d}])")
    iso_results[f"seed_{sd}"] = tl

out = {
    "meta": {"pass": 102, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_102_1_su3_exact_log_audit": su3_audit,
    "exp_102_2_isotropic_ns3d_32_halo": iso_results
}
out_path = os.path.join(SCRIPT_DIR, "pass102_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 102 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
