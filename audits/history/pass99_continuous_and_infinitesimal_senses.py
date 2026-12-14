#!/usr/bin/env python3
"""
Pass 99: Sensory Development & Refinement I — Infinitesimal Susceptibility,
Continuous Persistent Filtration Curves, and 3D Turbulence Sensory Fusion.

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
from scipy.linalg import eig, schur, svdvals
from scipy.ndimage import label as nd_label
from scipy.stats import spearmanr

t0_global = time.perf_counter()
rng = np.random.default_rng(99001)

# =============================================================================
# SHARED HELPERS
# =============================================================================

def biorthogonal_petermann(M):
    """Compute biorthogonal Petermann factors K_n = 1 / |<L_n|R_n>|^2 for general matrix M."""
    w, vl, vr = eig(M, left=True, right=True)
    # Normalize columns
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    overlaps = np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0))
    overlaps = np.clip(overlaps, 1e-12, 1.0)
    K = 1.0 / (overlaps ** 2)
    return w, K

def complex_mobility_angle(evals_real_twist, evals_imag_twist, evals_0):
    """Compute Complex Mobility Angle Phi = arctan(RMS(|dE_im|) / RMS(|dE_re|)) in degrees."""
    # Sort by real part for matching
    e0 = np.sort(np.real(evals_0))
    er = np.sort(np.real(evals_real_twist))
    # For complex eigenvalues under imaginary twist, sort by real part
    idx_i = np.argsort(np.real(evals_imag_twist))
    ei = evals_imag_twist[idx_i]
    d_re = np.sqrt(np.mean(np.abs(er - e0) ** 2))
    d_im = np.sqrt(np.mean(np.abs(ei - e0) ** 2))
    phi_deg = float(np.degrees(np.arctan2(d_im, max(d_re, 1e-15))))
    return phi_deg, float(d_re), float(d_im)

def build_3d_anderson(L, W, theta_x=0.0, g_x=0.0, seed=42):
    """3D Anderson tight-binding model on L^3 with Peierls twist theta_x + i*g_x along x."""
    r = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    diag = r.uniform(-W / 2.0, W / 2.0, size=N)
    np.fill_diagonal(H, diag)
    # Twist per bond
    fwd_x = np.exp((1j * theta_x + g_x) / L)
    bwd_x = np.exp((-1j * theta_x - g_x) / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] += -fwd_x
                H[jx, i] += -bwd_x
                H[i, jy] += -1.0
                H[jy, i] += -1.0
                H[i, jz] += -1.0
                H[jz, i] += -1.0
    return H

def build_2d_spin_glass(L, p_af, theta_x=0.0, g_x=0.0, seed=42):
    """2D +/-J spin-glass signed graph Laplacian with twist theta_x + i*g_x along x."""
    r = np.random.default_rng(seed)
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    fwd_x = np.exp((1j * theta_x + g_x) / L)
    bwd_x = np.exp((-1j * theta_x - g_x) / L)
    # Fixed bond signs per seed
    signs_x = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    signs_y = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            jx = ((x + 1) % L) * L + y
            jy = x * L + ((y + 1) % L)
            sx = signs_x[x, y]
            sy = signs_y[x, y]
            H[i, jx] += -sx * fwd_x
            H[jx, i] += -sx * bwd_x
            H[i, jy] += -sy
            H[jy, i] += -sy
            H[i, i] += 2.0
            H[jx, jx] += 1.0
            H[jy, jy] += 1.0
    return H

# Minimal fast SU(3) heatbath/Metropolis for 4 x 6^3
def su3_project(M):
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    det = np.linalg.det(U)
    U = U / (det ** (1.0 / 3.0))
    return U

def random_su3_near_id(eps, r):
    X = (r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3))) * eps
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    # 2nd order exp + project
    M = np.eye(3, dtype=np.complex128) + A + 0.5 * (A @ A)
    return su3_project(M)

def generate_su3_config(Nt, Ns, beta, n_sweeps=35, hot=False, seed=42):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns, 4, 3, 3)
    U = np.zeros(shape, dtype=np.complex128)
    U[..., 0, 0] = 1.0
    U[..., 1, 1] = 1.0
    U[..., 2, 2] = 1.0
    if hot:
        for idx in np.ndindex(Nt, Ns, Ns, Ns, 4):
            U[idx] = random_su3_near_id(1.2, r)
    dims = (Nt, Ns, Ns, Ns)
    eps = 0.25 if beta > 5.8 else 0.40
    # Precompute small pool of SU(3) updates for speed
    pool = np.array([random_su3_near_id(eps, r) for _ in range(128)])
    for sw in range(n_sweeps):
        for mu in range(4):
            # Vectorized staple computation per (mu, parity)
            for parity in (0, 1):
                # Compute staples for all sites
                staple = np.zeros((Nt, Ns, Ns, Ns, 3, 3), dtype=np.complex128)
                for nu in range(4):
                    if nu == mu:
                        continue
                    U_nu_xpmu = np.roll(U[:, :, :, :, nu], -1, axis=mu)
                    U_mu_xpnu = np.roll(U[:, :, :, :, mu], -1, axis=nu)
                    U_nu_x = U[:, :, :, :, nu]
                    # Forward staple: U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
                    staple += np.einsum('...ij,...kj,...lk->...il', U_nu_xpmu, U_mu_xpnu.conj(), U_nu_x.conj())
                    # Backward staple: U_nu^dag(x+mu-nu) U_mu^dag(x-nu) U_nu(x-nu)
                    U_nu_xpmu_mnu = np.roll(U_nu_xpmu, 1, axis=nu)
                    U_mu_xmnu = np.roll(U[:, :, :, :, mu], 1, axis=nu)
                    U_nu_xmnu = np.roll(U_nu_x, 1, axis=nu)
                    staple += np.einsum('...ji,...kj,...kl->...il', U_nu_xpmu_mnu.conj(), U_mu_xmnu.conj(), U_nu_xmnu)
                # Checkerboard mask
                t, x, y, z = np.indices(dims)
                mask = ((t + x + y + z) % 2 == parity)
                U_old = U[:, :, :, :, mu][mask]
                S_loc = staple[mask]
                idx_p = r.integers(0, len(pool), size=U_old.shape[0])
                U_new = np.einsum('nij,njk->nik', pool[idx_p], U_old)
                # dS = -(beta/3) Re Tr((U_new - U_old) @ staple)
                dU = U_new - U_old
                dReTr = np.real(np.einsum('nij,nji->n', dU, S_loc))
                dS = -(beta / 3.0) * dReTr
                acc = (dS <= 0.0) | (r.random(size=dS.shape) < np.exp(-np.clip(dS, 0, 50)))
                U_old[acc] = U_new[acc]
                U[:, :, :, :, mu][mask] = U_old
    return U

def build_su3_2d_slice_laplacian(U, plane='sp', theta=0.0, g=0.0):
    """
    Build covariant gauge Laplacian on a 2D slice of 4D SU(3) lattice (3*N_sites x 3*N_sites).
    plane='sp': (x, y) slice at t=0, z=0 -> Ns x Ns (6x6 -> 108x108)
    plane='tm': (t, x) slice at y=0, z=0 -> Nt x Ns (4x6 -> 72x72)
    Twist theta + i*g applied along first axis of the slice.
    """
    Nt, Ns = U.shape[0], U.shape[1]
    if plane == 'sp':
        L1, L2 = Ns, Ns
        N = 3 * L1 * L2
        H = np.zeros((N, N), dtype=np.complex128)
        fwd = np.exp((1j * theta + g) / L1)
        bwd = np.exp((-1j * theta - g) / L1)
        for i in range(L1):
            for j in range(L2):
                a = 3 * (i * L2 + j)
                b1 = 3 * (((i + 1) % L1) * L2 + j)
                b2 = 3 * (i * L2 + ((j + 1) % L2))
                U1 = U[0, i, j, 0, 1]
                U2 = U[0, i, j, 0, 2]
                H[a:a+3, a:a+3] += 4.0 * np.eye(3)
                H[a:a+3, b1:b1+3] -= fwd * U1
                H[b1:b1+3, a:a+3] -= bwd * U1.conj().T
                H[a:a+3, b2:b2+3] -= U2
                H[b2:b2+3, a:a+3] -= U2.conj().T
    else:
        L1, L2 = Nt, Ns
        N = 3 * L1 * L2
        H = np.zeros((N, N), dtype=np.complex128)
        fwd = np.exp((1j * theta + g) / L1)
        bwd = np.exp((-1j * theta - g) / L1)
        for i in range(L1):
            for j in range(L2):
                a = 3 * (i * L2 + j)
                b1 = 3 * (((i + 1) % L1) * L2 + j)
                b2 = 3 * (i * L2 + ((j + 1) % L2))
                U1 = U[i, j, 0, 0, 0]
                U2 = U[i, j, 0, 0, 1]
                H[a:a+3, a:a+3] += 4.0 * np.eye(3)
                H[a:a+3, b1:b1+3] -= fwd * U1
                H[b1:b1+3, a:a+3] -= bwd * U1.conj().T
                H[a:a+3, b2:b2+3] -= U2
                H[b2:b2+3, a:a+3] -= U2.conj().T
    return H

# =============================================================================
# 99.1 — INFINITESIMAL COMPLEX SUSCEPTIBILITY chi_K(g -> 0+)
# =============================================================================
print("=" * 72)
print("99.1 — INFINITESIMAL COMPLEX SUSCEPTIBILITY chi_K(g -> 0+)")
print("=" * 72)

g_grid = [0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50]
res_99_1 = {"g_grid": g_grid, "anderson_3d": {}, "spin_glass_2d": {}, "su3_4d": {}}

# A. 3D Anderson (L=6, N=216)
for W in [4.0, 16.5, 30.0]:
    H0 = build_3d_anderson(6, W, 0.0, 0.0, seed=101)
    e0 = np.linalg.eigvalsh(H0)
    rows = []
    for g in g_grid:
        Hr = build_3d_anderson(6, W, g, 0.0, seed=101)
        er = np.linalg.eigvalsh(Hr)
        Hi = build_3d_anderson(6, W, 0.0, g, seed=101)
        ei, K = biorthogonal_petermann(Hi)
        phi, dre, dim = complex_mobility_angle(er, ei, e0)
        chi_med = float(np.median(K - 1.0) / (g ** 2))
        chi_p90 = float(np.percentile(K - 1.0, 90) / (g ** 2))
        rows.append({
            "g": g, "K_med": float(np.median(K)), "K_p90": float(np.percentile(K, 90)),
            "chi_K_med": chi_med, "chi_K_p90": chi_p90, "phi_deg": phi
        })
    res_99_1["anderson_3d"][f"W={W}"] = rows
    print(f"  3D Anderson W={W:4.1f}: g=0.02 chi_p90={rows[0]['chi_K_p90']:8.3f} (Phi={rows[0]['phi_deg']:5.2f}°) | "
          f"g=0.10 chi_p90={rows[2]['chi_K_p90']:8.3f} | g=1.50 K_p90={rows[-1]['K_p90']:7.2f}")

# B. 2D Spin Glass (L=14, N=196)
for p_af in [0.02, 0.109, 0.50]:
    H0 = build_2d_spin_glass(14, p_af, 0.0, 0.0, seed=202)
    e0 = np.linalg.eigvalsh(H0)
    rows = []
    for g in g_grid:
        Hr = build_2d_spin_glass(14, p_af, g, 0.0, seed=202)
        er = np.linalg.eigvalsh(Hr)
        Hi = build_2d_spin_glass(14, p_af, 0.0, g, seed=202)
        ei, K = biorthogonal_petermann(Hi)
        phi, dre, dim = complex_mobility_angle(er, ei, e0)
        chi_med = float(np.median(K - 1.0) / (g ** 2))
        chi_p90 = float(np.percentile(K - 1.0, 90) / (g ** 2))
        rows.append({
            "g": g, "K_med": float(np.median(K)), "K_p90": float(np.percentile(K, 90)),
            "chi_K_med": chi_med, "chi_K_p90": chi_p90, "phi_deg": phi
        })
    res_99_1["spin_glass_2d"][f"p={p_af}"] = rows
    print(f"  2D SpinGlass p={p_af:5.3f}: g=0.02 chi_p90={rows[0]['chi_K_p90']:8.3f} (Phi={rows[0]['phi_deg']:5.2f}°) | "
          f"g=0.10 chi_p90={rows[2]['chi_K_p90']:8.3f} | g=1.50 K_p90={rows[-1]['K_p90']:7.2f}")

# C. 4D SU(3) (4x6^3, beta=5.2 confined vs beta=6.2 deconfined, temporal slice)
U_conf = generate_su3_config(4, 6, beta=5.2, n_sweeps=35, hot=True, seed=303)
U_decf = generate_su3_config(4, 6, beta=6.2, n_sweeps=35, hot=False, seed=304)
for label_u, U_cfg in [("beta=5.2_conf", U_conf), ("beta=6.2_decf", U_decf)]:
    H0 = build_su3_2d_slice_laplacian(U_cfg, plane='tm', theta=0.0, g=0.0)
    e0 = np.linalg.eigvalsh(H0)
    rows = []
    for g in g_grid:
        Hr = build_su3_2d_slice_laplacian(U_cfg, plane='tm', theta=g, g=0.0)
        er = np.linalg.eigvalsh(Hr)
        Hi = build_su3_2d_slice_laplacian(U_cfg, plane='tm', theta=0.0, g=g)
        ei, K = biorthogonal_petermann(Hi)
        phi, dre, dim = complex_mobility_angle(er, ei, e0)
        chi_med = float(np.median(K - 1.0) / (g ** 2))
        chi_p90 = float(np.percentile(K - 1.0, 90) / (g ** 2))
        rows.append({
            "g": g, "K_med": float(np.median(K)), "K_p90": float(np.percentile(K, 90)),
            "chi_K_med": chi_med, "chi_K_p90": chi_p90, "phi_deg": phi
        })
    res_99_1["su3_4d"][label_u] = rows
    print(f"  4D SU(3) {label_u:13s}: g=0.02 chi_p90={rows[0]['chi_K_p90']:8.3f} (Phi={rows[0]['phi_deg']:5.2f}°) | "
          f"g=0.10 chi_p90={rows[2]['chi_K_p90']:8.3f} | g=1.50 K_p90={rows[-1]['K_p90']:7.2f}")

# =============================================================================
# 99.2 — CONTINUOUS VOLUME-MATCHED PERSISTENT FILTRATION CURVES beta_k(q)
# =============================================================================
print("\n" + "=" * 72)
print("99.2 — CONTINUOUS VOLUME-MATCHED FILTRATION CURVES beta_k(q) & chi_4(q)")
print("=" * 72)

def exact_3d_betti_periodic(mask):
    """Exact 3D cubical Betti numbers (b0, b1, b2, chi) on a periodic 3D boolean grid."""
    m = mask.astype(np.uint8)
    V = int(m.sum())
    if V == 0:
        return 0, 0, 0, 0
    # 1-cells (edges along x, y, z)
    Ex = int((m & np.roll(m, -1, axis=0)).sum())
    Ey = int((m & np.roll(m, -1, axis=1)).sum())
    Ez = int((m & np.roll(m, -1, axis=2)).sum())
    E = Ex + Ey + Ez
    # 2-cells (faces in xy, yz, zx)
    Fxy = int((m & np.roll(m, -1, axis=0) & np.roll(m, -1, axis=1) & np.roll(np.roll(m, -1, axis=0), -1, axis=1)).sum())
    Fyz = int((m & np.roll(m, -1, axis=1) & np.roll(m, -1, axis=2) & np.roll(np.roll(m, -1, axis=1), -1, axis=2)).sum())
    Fzx = int((m & np.roll(m, -1, axis=2) & np.roll(m, -1, axis=0) & np.roll(np.roll(m, -1, axis=2), -1, axis=0)).sum())
    F = Fxy + Fyz + Fzx
    # 3-cells (cubes)
    m_x = m & np.roll(m, -1, axis=0)
    m_xy = m_x & np.roll(m_x, -1, axis=1)
    C = int((m_xy & np.roll(m_xy, -1, axis=2)).sum())
    chi = V - E + F - C
    # b0 via 6-connectivity with periodic union-find wrap
    struct6 = np.zeros((3, 3, 3), dtype=int)
    struct6[1, 1, 1] = 1
    struct6[0, 1, 1] = struct6[2, 1, 1] = 1
    struct6[1, 0, 1] = struct6[1, 2, 1] = 1
    struct6[1, 1, 0] = struct6[1, 1, 2] = 1
    def count_periodic_cc(bm):
        lbl, n_cc = nd_label(bm, structure=struct6)
        if n_cc <= 1:
            return int(n_cc)
        parent = list(range(n_cc + 1))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        # Periodic seams
        for a_sl, b_sl in [(lbl[0, :, :], lbl[-1, :, :]),
                           (lbl[:, 0, :], lbl[:, -1, :]),
                           (lbl[:, :, 0], lbl[:, :, -1])]:
            both = (a_sl > 0) & (b_sl > 0)
            if np.any(both):
                for u, v in zip(a_sl[both], b_sl[both]):
                    union(int(u), int(v))
        roots = {find(i) for i in range(1, n_cc + 1)}
        return len(roots)
    b0 = count_periodic_cc(m)
    # b2 = enclosed voids (components of complement minus 1, using 26-connectivity for Alexander duality)
    # Using 6-connectivity on foreground => 26-connectivity on complement
    comp = 1 - m
    if int(comp.sum()) == 0:
        b2 = 1
    else:
        lbl_c, n_c = nd_label(comp, structure=np.ones((3, 3, 3), dtype=int))
        parent = list(range(n_c + 1))
        def find_c(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        def union_c(a, b):
            ra, rb = find_c(a), find_c(b)
            if ra != rb:
                parent[ra] = rb
        for axis in range(3):
            sl0 = np.take(lbl_c, 0, axis=axis)
            sl1 = np.take(lbl_c, -1, axis=axis)
            both = (sl0 > 0) & (sl1 > 0)
            if np.any(both):
                for u, v in zip(sl0[both], sl1[both]):
                    union_c(int(u), int(v))
        n_comp = len({find_c(i) for i in range(1, n_c + 1)})
        b2 = max(0, n_comp - 1)
    b1 = max(0, b0 + b2 - chi)
    return int(b0), int(b1), int(b2), int(chi)

def exact_4d_euler_periodic(mask):
    """Exact 4D hypercubical Euler characteristic chi_4 = V - E + F - C + H on periodic 4D grid."""
    m = mask.astype(np.uint8)
    V = int(m.sum())
    if V == 0:
        return 0
    # 1-cells (4 axes)
    e_axes = [m & np.roll(m, -1, axis=a) for a in range(4)]
    E = sum(int(x.sum()) for x in e_axes)
    # 2-cells (6 pairs)
    f_pairs = {}
    F = 0
    for a in range(4):
        for b in range(a + 1, 4):
            fab = e_axes[a] & np.roll(e_axes[a], -1, axis=b)
            f_pairs[(a, b)] = fab
            F += int(fab.sum())
    # 3-cells (4 triples)
    c_triples = {}
    C = 0
    for a in range(4):
        for b in range(a + 1, 4):
            for c in range(b + 1, 4):
                cabc = f_pairs[(a, b)] & np.roll(f_pairs[(a, b)], -1, axis=c)
                c_triples[(a, b, c)] = cabc
                C += int(cabc.sum())
    # 4-cells (1 hypercube)
    H = int((c_triples[(0, 1, 2)] & np.roll(c_triples[(0, 1, 2)], -1, axis=3)).sum())
    return int(V - E + F - C + H)

def phase_randomized_null_nd(field, r):
    """Exact power-spectrum-matched phase-randomized Gaussian null field in N-D."""
    F = np.fft.rfftn(field)
    mag = np.abs(F)
    phases = r.uniform(0, 2 * np.pi, size=F.shape)
    F_rand = mag * np.exp(1j * phases)
    F_rand.flat[0] = F.flat[0]
    return np.fft.irfftn(F_rand, s=field.shape, axes=tuple(range(field.ndim)))

# Evolve 3D Navier-Stokes (24^3) with Taylor-Green + small perturbation
def evolve_3d_ns(N=24, nu=0.02, dt=0.005, n_steps=300):
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = np.zeros((3, N, N, N))
    u[0] = np.sin(X) * np.cos(Y) * np.cos(Z) + 0.15 * np.sin(2 * Y) * np.cos(Z)
    u[1] = -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.15 * np.sin(2 * Z) * np.cos(X)
    u[2] = 0.15 * np.sin(2 * X) * np.cos(Y)
    u_hat = np.array([np.fft.fftn(u[i]) for i in range(3)])

    def project(uh):
        kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * kdu / k2_safe
        uh[1] -= ky * kdu / k2_safe
        uh[2] -= kz * kdu / k2_safe
        uh[:, 0, 0, 0] = 0.0
        return uh

    u_hat = project(u_hat)

    def rhs(uh):
        uh_d = uh * dealias
        ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(3)])
        wx = np.fft.ifftn(1j * (ky * uh_d[2] - kz * uh_d[1])).real
        wy = np.fft.ifftn(1j * (kz * uh_d[0] - kx * uh_d[2])).real
        wz = np.fft.ifftn(1j * (kx * uh_d[1] - ky * uh_d[0])).real
        # u x w
        nl0 = ur[1] * wz - ur[2] * wy
        nl1 = ur[2] * wx - ur[0] * wz
        nl2 = ur[0] * wy - ur[1] * wx
        nlh = np.array([np.fft.fftn(nl0), np.fft.fftn(nl1), np.fft.fftn(nl2)]) * dealias
        nlh = project(nlh)
        return nlh - nu * k2 * uh

    for _ in range(n_steps):
        k1 = rhs(u_hat)
        k2_rk = rhs(u_hat + 0.5 * dt * k1)
        k3 = rhs(u_hat + 0.5 * dt * k2_rk)
        k4 = rhs(u_hat + dt * k3)
        u_hat = project(u_hat + (dt / 6.0) * (k1 + 2 * k2_rk + 2 * k3 + k4))

    # Return u_hat, velocity gradient A_{ij} = d u_i / d x_j, and |omega|
    K = [kx, ky, kz]
    A = np.zeros((3, 3, N, N, N))
    for i in range(3):
        for j in range(3):
            A[i, j] = np.fft.ifftn(1j * K[j] * u_hat[i]).real
    wx = A[2, 1] - A[1, 2]
    wy = A[0, 2] - A[2, 0]
    wz = A[1, 0] - A[0, 1]
    w_mag = np.sqrt(wx**2 + wy**2 + wz**2)
    return u_hat, A, np.array([wx, wy, wz]), w_mag, k2, K

u_hat_3d, A_3d, omega_3d, w_mag_3d, k2_3d, K_3d = evolve_3d_ns(N=24, nu=0.02, dt=0.005, n_steps=300)

q_grid = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35]
nulls_3d = [phase_randomized_null_nd(w_mag_3d, rng) for _ in range(3)]
ns3d_curve = []
for q in q_grid:
    th = np.quantile(w_mag_3d, 1.0 - q)
    b0, b1, b2, chi = exact_3d_betti_periodic(w_mag_3d >= th)
    nb0, nb1, nchi = [], [], []
    for nf in nulls_3d:
        nth = np.quantile(nf, 1.0 - q)
        b0n, b1n, b2n, chin = exact_3d_betti_periodic(nf >= nth)
        nb0.append(b0n); nb1.append(b1n); nchi.append(chin)
    ns3d_curve.append({
        "q": q, "b0": b0, "b1": b1, "b2": b2, "chi": chi,
        "null_b0": float(np.mean(nb0)), "null_b1": float(np.mean(nb1)), "null_chi": float(np.mean(nchi)),
        "b1_ratio": float(b1 / max(np.mean(nb1), 0.1))
    })

I1_phys = float(np.trapezoid([r["b1"] for r in ns3d_curve], q_grid))
I1_null = float(np.trapezoid([r["null_b1"] for r in ns3d_curve], q_grid))
peak_row = max(ns3d_curve, key=lambda r: r["b1_ratio"])
print(f"  3D NS (24^3) continuous b1(q): Integrated I1_phys={I1_phys:.3f} vs I1_null={I1_null:.3f} "
      f"(ratio={I1_phys/max(I1_null,1e-9):.2f}x) | Peak excess at q={peak_row['q']:.2f}: "
      f"b1={peak_row['b1']} vs {peak_row['null_b1']:.1f} ({peak_row['b1_ratio']:.1f}x)")

# Evolve 4D Navier-Stokes (12^4)
def evolve_4d_ns(N=12, nu=0.04, dt=0.005, n_steps=140):
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    K = np.meshgrid(k1d, k1d, k1d, k1d, indexing='ij')
    k2 = sum(ki**2 for ki in K)
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = np.ones((N, N, N, N), dtype=bool)
    for ki in K:
        dealias &= (np.abs(ki) < N / 3.0)
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X = np.meshgrid(x, x, x, x, indexing='ij')
    u = np.zeros((4, N, N, N, N))
    u[0] = np.sin(X[0]) * np.cos(X[1]) * np.cos(X[2]) * np.cos(X[3])
    u[1] = -np.cos(X[0]) * np.sin(X[1]) * np.cos(X[2]) * np.cos(X[3])
    u[2] = 0.5 * np.sin(X[2]) * np.cos(X[3]) * np.cos(X[0])
    u[3] = -0.5 * np.cos(X[2]) * np.sin(X[3]) * np.cos(X[0])
    uh = np.array([np.fft.fftn(u[i]) for i in range(4)])

    def project(uh_in):
        kdu = sum(K[i] * uh_in[i] for i in range(4))
        for i in range(4):
            uh_in[i] -= K[i] * kdu / k2_safe
        uh_in[:, 0, 0, 0, 0] = 0.0
        return uh_in

    uh = project(uh)

    def rhs(uh_in):
        uh_d = uh_in * dealias
        ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(4)])
        # Advection -(u . grad) u
        nlh = np.zeros_like(uh_in)
        for i in range(4):
            adv = np.zeros((N, N, N, N))
            for j in range(4):
                du_ij = np.fft.ifftn(1j * K[j] * uh_d[i]).real
                adv += ur[j] * du_ij
            nlh[i] = -np.fft.fftn(adv) * dealias
        nlh = project(nlh)
        return nlh - nu * k2 * uh_in

    for _ in range(n_steps):
        k1 = rhs(uh)
        k2_rk = rhs(uh + 0.5 * dt * k1)
        k3 = rhs(uh + 0.5 * dt * k2_rk)
        k4 = rhs(uh + dt * k3)
        uh = project(uh + (dt / 6.0) * (k1 + 2 * k2_rk + 2 * k3 + k4))

    # 4D vorticity Frobenius norm sqrt(sum_{i<j} (d_j u_i - d_i u_j)^2)
    ens4 = np.zeros((N, N, N, N))
    for i in range(4):
        for j in range(i + 1, 4):
            wij = np.fft.ifftn(1j * (K[j] * uh[i] - K[i] * uh[j])).real
            ens4 += wij ** 2
    return np.sqrt(ens4)

w_mag_4d = evolve_4d_ns(N=12, nu=0.04, dt=0.005, n_steps=140)
nulls_4d = [phase_randomized_null_nd(w_mag_4d, rng) for _ in range(3)]
ns4d_curve = []
for q in q_grid:
    th = np.quantile(w_mag_4d, 1.0 - q)
    chi4 = exact_4d_euler_periodic(w_mag_4d >= th)
    nchis = [exact_4d_euler_periodic(nf >= np.quantile(nf, 1.0 - q)) for nf in nulls_4d]
    nmean = float(np.mean(nchis))
    ns4d_curve.append({
        "q": q, "chi4": chi4, "null_chi4": nmean,
        "drop_pct": float(100.0 * (nmean - chi4) / max(abs(nmean), 1.0))
    })

I_chi4_phys = float(np.trapezoid([r["chi4"] for r in ns4d_curve], q_grid))
I_chi4_null = float(np.trapezoid([r["null_chi4"] for r in ns4d_curve], q_grid))
print(f"  4D NS (12^4) continuous chi_4(q): Integrated I_chi4_phys={I_chi4_phys:.2f} vs I_chi4_null={I_chi4_null:.2f} "
      f"(overall drop={100.0*(I_chi4_null-I_chi4_phys)/max(abs(I_chi4_null),1e-9):+.1f}%)")

# 3D Anderson (L=10) continuous b1(q)/b0(q) curve across W
anderson_curves = {}
for W in [4.0, 16.5, 30.0]:
    H = build_3d_anderson(10, W, 0.0, 0.0, seed=404)
    vals, vecs = np.linalg.eigh(H)
    # Mid-band 20 eigenstates
    mid = len(vals) // 2
    idx_band = range(mid - 10, mid + 10)
    q_and = [0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
    curve = []
    for q in q_and:
        ratios = []
        for k in idx_band:
            psi2 = np.abs(vecs[:, k]).reshape(10, 10, 10) ** 2
            th = np.quantile(psi2, 1.0 - q)
            b0, b1, b2, chi = exact_3d_betti_periodic(psi2 >= th)
            ratios.append(b1 / max(b0, 1))
        curve.append({"q": q, "b1_over_b0": float(np.mean(ratios))})
    anderson_curves[f"W={W}"] = curve
    print(f"  3D Anderson L=10 W={W:4.1f}: b1/b0(q=0.08)={curve[1]['b1_over_b0']:.4f} | "
          f"(q=0.16)={curve[3]['b1_over_b0']:.4f} | (q=0.25)={curve[5]['b1_over_b0']:.4f}")

# =============================================================================
# 99.3 — SPATIAL CO-LOCALIZATION & SENSORY FUSION MATRIX IN 3D NS (24^3)
# =============================================================================
print("\n" + "=" * 72)
print("99.3 — SPATIAL CO-LOCALIZATION & SENSORY FUSION MATRIX (3D NS 24^3)")
print("=" * 72)

N = 24
# Build large-scale (k <= 3) and small-scale (4 <= k <= 8) velocity gradients
kmag = np.sqrt(k2_3d)
u_L = u_hat_3d * (kmag <= 3.5)
u_S = u_hat_3d * ((kmag > 3.5) & (kmag <= 8.0))
A_L = np.zeros((3, 3, N, N, N))
A_S = np.zeros((3, 3, N, N, N))
for i in range(3):
    for j in range(3):
        A_L[i, j] = np.fft.ifftn(1j * K_3d[j] * u_L[i]).real
        A_S[i, j] = np.fft.ifftn(1j * K_3d[j] * u_S[i]).real

# Subsample or compute all 24^3 = 13824 points (fast in Python for 3x3! Actually let's vectorize/subsample 4096 pts)
# Even better: compute exact on stride-1 (or random 3000 grid points + all top-5% tubes) -> 13824 3x3 schur/eig takes ~1.5s!
pts = N ** 3
A_flat = A_3d.reshape(3, 3, pts).transpose(2, 0, 1)  # (pts, 3, 3)
AL_flat = A_L.reshape(3, 3, pts).transpose(2, 0, 1)
AS_flat = A_S.reshape(3, 3, pts).transpose(2, 0, 1)
w_flat = omega_3d.reshape(3, pts).T  # (pts, 3)

# 1. Enstrophy |w|^2
ens_flat = np.sum(w_flat ** 2, axis=1)

# 2. Local cross-scale commutator norm ||[A_L, A_S]||_F
comm_flat = np.matmul(AL_flat, AS_flat) - np.matmul(AS_flat, AL_flat)
comm_norm = np.linalg.norm(comm_flat, axis=(1, 2))

# 3. Vortex stretching rate (w^T S w) / |w|^2
S_flat = 0.5 * (A_flat + np.swapaxes(A_flat, 1, 2))
stretch_num = np.einsum('ni,nij,nj->n', w_flat, S_flat, w_flat)
stretch_rate = stretch_num / np.maximum(ens_flat, 1e-12)

# 4. Schur non-normality, 5. Petermann K_loc, 6. Pseudospectral amplification A_loc (on 2500 stratified points)
# Use exact 13824 for fast Schur/Petermann on a stride-2 grid (12^3 = 1728) + top 500 enstrophy points?
# Actually 13824 3x3 eig in numpy batch np.linalg.eig is 0.04s! Let's do ALL 13,824 points!
evals_all, vr_all = np.linalg.eig(A_flat)  # (pts, 3), (pts, 3, 3)
# Left eigenvectors = inv(vr)^H normalized
# Guard near-singular
cond_vr = np.linalg.cond(vr_all)
safe = cond_vr < 1e8
K_loc = np.ones(pts)
inv_vr = np.zeros_like(vr_all)
inv_vr[safe] = np.linalg.inv(vr_all[safe])
# Row norms of inv_vr * col norms of vr (vr cols are unit norm)
row_norms = np.linalg.norm(inv_vr[safe], axis=2)  # (n_safe, 3)
# K_n = ||L_n||^2 * ||R_n||^2 when L_n R_n = 1
K_loc[safe] = np.mean(row_norms ** 2, axis=1)
K_loc[~safe] = np.percentile(K_loc[safe], 99)

# Schur non-normality: ||A||_F^2 - sum |lambda_i|^2 = ||T||_F^2 (exact identity!)
A_frob2 = np.sum(A_flat ** 2, axis=(1, 2))
D_frob2 = np.sum(np.abs(evals_all) ** 2, axis=1)
T_frob2 = np.maximum(A_frob2 - D_frob2, 0.0)
non_norm_ratio = T_frob2 / np.maximum(A_frob2, 1e-12)

# Pseudospectral amplification A_loc = max_k ||((lambda_k + i*eps) I - A)^{-1}||_2 * eps (dimensionless amplification >= 1)
eps_ps = 0.15 * np.sqrt(np.mean(A_frob2))
amp_loc = np.ones(pts)
I3 = np.eye(3, dtype=np.complex128)[None, :, :]
for k_idx in range(3):
    z = evals_all[:, k_idx] + 1j * eps_ps
    M_z = z[:, None, None] * I3 - A_flat
    s_min = np.linalg.svd(M_z, compute_uv=False)[:, -1]
    amp_k = eps_ps / np.maximum(s_min, 1e-12)
    amp_loc = np.maximum(amp_loc, amp_k)

names = ["Enstrophy", "Schur_NN", "Petermann_K", "Pseudospec_A", "Commutator", "Stretch_Rate"]
fields = [ens_flat, non_norm_ratio, K_loc, amp_loc, comm_norm, stretch_rate]
corr_mat = np.zeros((6, 6))
for i in range(6):
    for j in range(6):
        corr_mat[i, j] = float(spearmanr(fields[i], fields[j]).statistic)

# Regional comparison: Tube cores (top 5% enstrophy) vs Shear layers (top 5% T_frob2 outside top 5% ens) vs Background (bottom 50% ens)
q95_ens = np.quantile(ens_flat, 0.95)
q50_ens = np.quantile(ens_flat, 0.50)
q95_T = np.quantile(T_frob2, 0.95)
m_tubes = ens_flat >= q95_ens
m_shear = (T_frob2 >= q95_T) & (~m_tubes)
m_bg = ens_flat <= q50_ens

regions = {}
for rname, m_reg in [("tube_cores_top5pct", m_tubes), ("shear_layers_non_tube", m_shear), ("background_bot50pct", m_bg)]:
    regions[rname] = {
        "count": int(m_reg.sum()),
        "Enstrophy_med": float(np.median(ens_flat[m_reg])),
        "Schur_NN_med": float(np.median(non_norm_ratio[m_reg])),
        "Petermann_K_med": float(np.median(K_loc[m_reg])),
        "Pseudospec_A_med": float(np.median(amp_loc[m_reg])),
        "Commutator_med": float(np.median(comm_norm[m_reg])),
        "Stretch_Rate_med": float(np.median(stretch_rate[m_reg])),
    }

print("  6x6 Spearman Sensory Fusion Matrix (3D NS 24^3, all 13,824 points):")
header = "              " + " ".join(f"{n[:9]:>9s}" for n in names)
print(header)
for i, n in enumerate(names):
    row_s = " ".join(f"{corr_mat[i, j]:+9.3f}" for j in range(6))
    print(f"  {n:12s} {row_s}")

print("\n  Regional Fingerprints (Medians):")
for rname, vals in regions.items():
    print(f"    {rname:22s} (n={vals['count']:4d}): Ens={vals['Enstrophy_med']:6.2f} | "
          f"NN={vals['Schur_NN_med']:.3f} | K={vals['Petermann_K_med']:.2f} | "
          f"A_ps={vals['Pseudospec_A_med']:.2f} | Comm={vals['Commutator_med']:.2f} | "
          f"Stretch={vals['Stretch_Rate_med']:+.3f}")

# Save JSON
out = {
    "meta": {"pass": 99, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_99_1_infinitesimal_susceptibility": res_99_1,
    "exp_99_2_continuous_filtration": {
        "ns3d_curve": ns3d_curve,
        "ns3d_I1_phys": I1_phys,
        "ns3d_I1_null": I1_null,
        "ns3d_I1_ratio": I1_phys / max(I1_null, 1e-9),
        "ns4d_curve": ns4d_curve,
        "ns4d_I_chi4_phys": I_chi4_phys,
        "ns4d_I_chi4_null": I_chi4_null,
        "anderson_L10_curves": anderson_curves
    },
    "exp_99_3_sensory_fusion_3d_ns": {
        "names": names,
        "spearman_matrix": corr_mat.tolist(),
        "regions": regions
    }
}
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass99_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 99 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
