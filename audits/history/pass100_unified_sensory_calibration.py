#!/usr/bin/env python3
"""
Pass 100: Sensory Development & Refinement II — Unified Cross-Domain Orthogonality
Audit (Effective Sensory Dimension across 4 Operator Domains) & Dynamic 3D NS
Shear-Halo vs. Tube-Core Causal Evolution.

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v1 as osv1

t0_global = time.perf_counter()

# =============================================================================
# DOMAIN BUILDERS (With 2-parameter (theta_x, theta_y) + imaginary twist g)
# =============================================================================

def build_3d_anderson(L, W, tx=0.0, ty=0.0, gx=0.0, seed=42):
    r = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    np.fill_diagonal(H, r.uniform(-W / 2.0, W / 2.0, size=N))
    fx = np.exp((1j * tx + gx) / L)
    bx = np.exp((-1j * tx - gx) / L)
    fy = np.exp(1j * ty / L)
    by = np.exp(-1j * ty / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] -= fx; H[jx, i] -= bx
                H[i, jy] -= fy; H[jy, i] -= by
                H[i, jz] -= 1.0; H[jz, i] -= 1.0
    return H

def build_2d_spin_glass(L, p_af, tx=0.0, ty=0.0, gx=0.0, seed=42):
    r = np.random.default_rng(seed)
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    fx = np.exp((1j * tx + gx) / L)
    bx = np.exp((-1j * tx - gx) / L)
    fy = np.exp(1j * ty / L)
    by = np.exp(-1j * ty / L)
    sx = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    sy = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            jx = ((x + 1) % L) * L + y
            jy = x * L + ((y + 1) % L)
            H[i, jx] -= sx[x, y] * fx; H[jx, i] -= sx[x, y] * bx
            H[i, jy] -= sy[x, y] * fy; H[jy, i] -= sy[x, y] * by
            H[i, i] += 2.0; H[jx, jx] += 1.0; H[jy, jy] += 1.0
    return H

def build_2d_qchaos(L, lam, tx=0.0, ty=0.0, gx=0.0, seed=42):
    """2D kicked/coupled chaotic lattice Hamiltonian: integrable at lam=0, chaotic at lam=0.35, localized at lam=3.0."""
    r = np.random.default_rng(seed)
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    fx = np.exp((1j * tx + gx) / L)
    bx = np.exp((-1j * tx - gx) / L)
    fy = np.exp(1j * ty / L)
    by = np.exp(-1j * ty / L)
    # Deterministic harmonic + chaotic anharmonic potential
    pot = np.zeros(N)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            ux = 2 * np.pi * x / L
            uy = 2 * np.pi * y / L
            pot[i] = lam * (3.0 * np.cos(ux) * np.cos(uy) + 2.5 * np.sin(2 * ux + uy) + 2.0 * r.uniform(-1, 1))
    np.fill_diagonal(H, pot)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            jx = ((x + 1) % L) * L + y
            jy = x * L + ((y + 1) % L)
            H[i, jx] -= fx; H[jx, i] -= bx
            H[i, jy] -= fy; H[jy, i] -= by
    return H

# Fast SU(3) generator & 2D slice covariant Laplacian
def su3_project(M):
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    return U / (np.linalg.det(U) ** (1.0 / 3.0))

def random_su3(eps, r):
    X = (r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3))) * eps
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    return su3_project(np.eye(3, dtype=np.complex128) + A + 0.5 * (A @ A))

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

def build_su3_slice(U, tx=0.0, ty=0.0, gx=0.0):
    """Temporal-spatial (t, x) slice of 4D SU(3) lattice."""
    Nt, Ns = U.shape[0], U.shape[1]
    N = 3 * Nt * Ns
    H = np.zeros((N, N), dtype=np.complex128)
    fx = np.exp((1j * tx + gx) / Nt)
    bx = np.exp((-1j * tx - gx) / Nt)
    fy = np.exp(1j * ty / Ns)
    by = np.exp(-1j * ty / Ns)
    for i in range(Nt):
        for j in range(Ns):
            a = 3 * (i * Ns + j)
            b1 = 3 * (((i + 1) % Nt) * Ns + j)
            b2 = 3 * (i * Ns + ((j + 1) % Ns))
            U1 = U[i, j, 0, 0, 0]
            U2 = U[i, j, 0, 0, 1]
            H[a:a+3, a:a+3] += 4.0 * np.eye(3)
            H[a:a+3, b1:b1+3] -= fx * U1
            H[b1:b1+3, a:a+3] -= bx * U1.conj().T
            H[a:a+3, b2:b2+3] -= fy * U2
            H[b2:b2+3, a:a+3] -= by * U2.conj().T
    return H

# =============================================================================
# 100.1 — UNIFIED 7-SENSE BENCHMARK & EFFECTIVE SENSORY DIMENSION ACROSS 18 STATES
# =============================================================================
print("=" * 74)
print("100.1 — UNIFIED CROSS-DOMAIN SENSORY BENCHMARK & EFFECTIVE DIMENSION")
print("=" * 74)

def eval_state(name, builder_fn):
    g_inf = 0.05
    g_fin = 1.50
    dth = 0.15
    H0 = builder_fn(0.0, 0.0, 0.0)
    # Infinitesimal
    Hr_inf = builder_fn(g_inf, 0.0, 0.0)
    Hi_inf = builder_fn(0.0, 0.0, g_inf)
    s_inf = osv1.sense_petermann_and_angle(H0, Hr_inf, Hi_inf, g_inf)
    # Finite
    Hr_fin = builder_fn(g_fin, 0.0, 0.0)
    Hi_fin = builder_fn(0.0, 0.0, g_fin)
    s_fin = osv1.sense_petermann_and_angle(H0, Hr_fin, Hi_fin, g_fin)
    # Pseudospectra
    ps = osv1.sense_pseudospectra(Hi_fin, eps_frac=0.05, n_sample=14)
    # Heat kernel
    deff = osv1.sense_heat_kernel_deff(H0, t_val=2.0)
    # Non-Abelian Berry holonomy
    f_na = osv1.sense_nonabelian_berry(
        H0,
        builder_fn(dth, 0.0, 0.0),
        builder_fn(dth, dth, 0.0),
        builder_fn(0.0, dth, 0.0),
        n_sub=4
    )
    return {
        "name": name,
        "dPhi_fin": s_fin["dphi_deg"],
        "chi_K_inf": s_inf["chi_K_p90"],
        "K_p90_fin": s_fin["K_p90"],
        "A_ps_max": ps["A_max"],
        "d_eff": deff,
        "F_NA": f_na,
        "N_IPR": s_fin["N_IPR"],
    }

states = []
for W in [4.0, 10.0, 16.5, 22.0, 30.0]:
    states.append(eval_state(f"And3D_W={W}", lambda tx, ty, gx, W=W: build_3d_anderson(6, W, tx, ty, gx, seed=100)))
for p in [0.02, 0.06, 0.109, 0.25, 0.50]:
    states.append(eval_state(f"SG2D_p={p}", lambda tx, ty, gx, p=p: build_2d_spin_glass(12, p, tx, ty, gx, seed=200)))
for lam in [0.05, 0.35, 1.2, 3.5]:
    states.append(eval_state(f"QCh2D_L={lam}", lambda tx, ty, gx, lam=lam: build_2d_qchaos(12, lam, tx, ty, gx, seed=300)))
for b_lbl, beta, hot, sd in [("SU3_b5.2", 5.2, True, 401), ("SU3_b5.7h", 5.7, True, 402),
                              ("SU3_b5.7c", 5.7, False, 403), ("SU3_b6.2", 6.2, False, 404)]:
    U_cfg = generate_su3(4, 6, beta, n_sweeps=35, hot=hot, seed=sd)
    states.append(eval_state(b_lbl, lambda tx, ty, gx, U=U_cfg: build_su3_slice(U, tx, ty, gx)))

sense_keys = ["dPhi_fin", "chi_K_inf", "K_p90_fin", "A_ps_max", "d_eff", "F_NA", "N_IPR"]
print(f"  {'State':14s} | {'dPhi':>6s} | {'chi_K':>7s} | {'K_p90':>6s} | {'A_max':>5s} | {'d_eff':>5s} | {'F_NA':>5s} | {'N*IPR':>6s}")
print("  " + "-" * 72)
for s in states:
    print(f"  {s['name']:14s} | {s['dPhi_fin']:+6.1f} | {s['chi_K_inf']:7.2f} | {s['K_p90_fin']:6.2f} | "
          f"{s['A_ps_max']:5.2f} | {s['d_eff']:5.2f} | {s['F_NA']:5.3f} | {s['N_IPR']:6.2f}")

# Compute log-standardized SVD to measure Effective Sensory Dimension (Participation Ratio of eigenvalues)
X = np.zeros((len(states), len(sense_keys)))
for i, s in enumerate(states):
    for j, k in enumerate(sense_keys):
        val = s[k]
        # Log-compress positive heavy-tailed ratios; keep dPhi linear
        X[i, j] = val if k == "dPhi_fin" else np.log1p(max(val, 0.0))

X_std = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
sv = np.linalg.svd(X_std, compute_uv=False)
var_exp = (sv ** 2) / np.sum(sv ** 2)
eff_dim = float((np.sum(var_exp) ** 2) / np.sum(var_exp ** 2))
cum_var = np.cumsum(var_exp)

print("\n  Cross-Domain Sensory SVD (18 States x 7 Senses):")
print("    Explained variance per axis:", ", ".join(f"{100*v:.1f}%" for v in var_exp))
print(f"    Cumulative variance (top 3 / top 4 / top 5): {100*cum_var[2]:.1f}% / {100*cum_var[3]:.1f}% / {100*cum_var[4]:.1f}%")
print(f"    Effective Sensory Dimension (Participation Ratio): {eff_dim:.2f} / {len(sense_keys)}")

# Cross-domain Spearman matrix across the 7 senses
cmat = np.zeros((len(sense_keys), len(sense_keys)))
for i in range(len(sense_keys)):
    for j in range(len(sense_keys)):
        cmat[i, j] = float(spearmanr(X[:, i], X[:, j]).statistic)

# =============================================================================
# 100.2 — DYNAMIC TIME-EVOLUTION OF 3D NS SHEAR HALO vs. TUBE CORE (24^3)
# =============================================================================
print("\n" + "=" * 74)
print("100.2 — DYNAMIC 3D NS (24^3) SHEAR-HALO vs. TUBE-CORE CAUSAL EVOLUTION")
print("=" * 74)

N = 24
nu = 0.02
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

timeline = []
n_total = 480  # t = 0 to 2.40
sample_every = 40  # every dt_s = 0.20

for step in range(1, n_total + 1):
    k1 = rhs3(uh)
    k2_r = rhs3(uh + 0.5 * dt * k1)
    k3 = rhs3(uh + 0.5 * dt * k2_r)
    k4 = rhs3(uh + dt * k3)
    uh = project3(uh + (dt / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))

    if step % sample_every == 0:
        t_now = step * dt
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
        nn_ratio = Tf2 / np.maximum(Af2, 1e-12)

        m_core = ens >= np.quantile(ens, 0.95)
        m_halo = (Tf2 >= np.quantile(Tf2, 0.95)) & (~m_core)
        row = {
            "t": round(t_now, 2),
            "mean_ens": float(np.mean(ens)),
            "mean_T2": float(np.mean(Tf2)),
            "core_stretch": float(np.median(stretch[m_core])),
            "halo_stretch": float(np.median(stretch[m_halo])) if np.any(m_halo) else 0.0,
            "core_NN": float(np.median(nn_ratio[m_core])),
            "halo_NN": float(np.median(nn_ratio[m_halo])) if np.any(m_halo) else 0.0,
        }
        timeline.append(row)
        print(f"  t={row['t']:4.2f} | <Ens>={row['mean_ens']:.3f} | <T^2>={row['mean_T2']:.3f} | "
              f"Stretch(Core={row['core_stretch']:+.3f} vs Halo={row['halo_stretch']:+.3f}) | "
              f"NN(Core={row['core_NN']:.3f} vs Halo={row['halo_NN']:.3f})")

t_peak_ens = max(timeline, key=lambda r: r["mean_ens"])["t"]
t_peak_halo_stretch = max(timeline, key=lambda r: r["halo_stretch"])["t"]
t_peak_T2 = max(timeline, key=lambda r: r["mean_T2"])["t"]
print(f"\n  Causal Peak Timing: Halo Stretch peaks at t={t_peak_halo_stretch:.2f} | "
      f"<Ens> peaks at t={t_peak_ens:.2f} | <T^2> peaks at t={t_peak_T2:.2f}")

out = {
    "meta": {"pass": 100, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_100_1_cross_domain_benchmark": {
        "sense_keys": sense_keys,
        "states": states,
        "explained_variance": var_exp.tolist(),
        "effective_sensory_dimension": eff_dim,
        "spearman_matrix": cmat.tolist()
    },
    "exp_100_2_dynamic_halo_vs_core": {
        "timeline": timeline,
        "t_peak_halo_stretch": t_peak_halo_stretch,
        "t_peak_ens": t_peak_ens,
        "t_peak_T2": t_peak_T2
    }
}
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass100_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 100 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
