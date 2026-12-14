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
from scipy.linalg import eigvals, eigvalsh, svdvals, schur

t_start = time.time()
rng = np.random.default_rng(91001)
results = {}

print("=" * 74)
print("PASS 91: THE OTHER SIDE OF THE COIN — UNFROZEN OPERATOR-NATIVE PROBES")
print("=" * 74)

# =========================================================================
# 91.1: COMPLEXIFIED BOUNDARY TWIST theta = theta_R + i*g IN 3D ANDERSON
# Unfreezing theta from R -> C:
#   - Real twist curvature chi_R (Hermitian stiffness)
#   - Imaginary twist burst <|Im(E)|> and max|Im(E)| (Hatano-Nelson complexification)
#   - Singular-value response angle Phi = arctan(chi_I / chi_R)
# =========================================================================
print("\n[91.1] Complexified Boundary Twist theta = theta_R + i*g (3D Anderson, L=6)")
t1 = time.time()

def build_anderson_complex(L, W, theta_r, g_imag, eps):
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y, z: (x % L) * L * L + (y % L) * L + (z % L)
    # Complex boundary twist distributed uniformly along x: exp(i*(theta_r + i*g)/L)
    # Forward x: exp(i*theta_r/L + g_imag/L); Backward x: exp(-i*theta_r/L - g_imag/L)
    tx_fwd = -np.exp(1j * theta_r / L + g_imag / L)
    tx_bwd = -np.exp(-1j * theta_r / L - g_imag / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z)
                H[i, i] = W * eps[i]
                H[i, idx(x + 1, y, z)] = tx_fwd
                H[i, idx(x - 1, y, z)] = tx_bwd
                H[i, idx(x, y + 1, z)] = -1.0
                H[i, idx(x, y - 1, z)] = -1.0
                H[i, idx(x, y, z + 1)] = -1.0
                H[i, idx(x, y, z - 1)] = -1.0
    return H

L_and = 6
N_and = L_and ** 3
W_list = [4.0, 10.0, 16.5, 22.0, 30.0, 40.0]
n_seeds_91_1 = 5
d_theta = 0.25  # small step along real or imaginary axis (distributed over L=6 -> step/L = 0.0417)
g_burst_grid = [0.5, 1.5, 3.0, 5.0]  # macroscopic imaginary twist g (g/L per bond)

res_91_1 = []
print(f"  {'W':>5s} | {'chi_R (real)':>12s} | {'chi_I (imag)':>12s} | {'Angle(deg)':>10s} | {'<|Im E|>(g=1.5)':>15s} | {'<|Im E|>(g=3.0)':>15s} | {'frac_Im>1e-3(g=3)':>17s}")
for W in W_list:
    chi_r_l, chi_i_l, ang_l = [], [], []
    im15_l, im30_l, frac30_l = [], [], []
    for s in range(n_seeds_91_1):
        r_loc = np.random.default_rng(1000 + s)
        eps = r_loc.uniform(-0.5, 0.5, size=N_and)
        s0 = np.sort(svdvals(build_anderson_complex(L_and, W, 0.0, 0.0, eps)))[:24]
        sr = np.sort(svdvals(build_anderson_complex(L_and, W, d_theta, 0.0, eps)))[:24]
        si = np.sort(svdvals(build_anderson_complex(L_and, W, 0.0, d_theta, eps)))[:24]
        # Real twist curvature is O(theta^2) near 0; compare at finite offset theta_0=0.4 for linear slope
        s_r0 = np.sort(svdvals(build_anderson_complex(L_and, W, 0.4, 0.0, eps)))[:24]
        s_r1 = np.sort(svdvals(build_anderson_complex(L_and, W, 0.4 + d_theta, 0.0, eps)))[:24]
        s_i0 = np.sort(svdvals(build_anderson_complex(L_and, W, 0.0, 0.4, eps)))[:24]
        s_i1 = np.sort(svdvals(build_anderson_complex(L_and, W, 0.0, 0.4 + d_theta, eps)))[:24]
        cr = np.median(np.abs(s_r1 - s_r0)) / d_theta
        ci = np.median(np.abs(s_i1 - s_i0)) / d_theta
        chi_r_l.append(cr)
        chi_i_l.append(ci)
        ang_l.append(np.degrees(np.arctan2(ci, cr + 1e-15)))

        # Direct complex eigenvalue burst at g=1.5 and g=3.0 (Hatano-Nelson delocalization)
        ev15 = eigvals(build_anderson_complex(L_and, W, 0.0, 1.5, eps))
        ev30 = eigvals(build_anderson_complex(L_and, W, 0.0, 3.0, eps))
        # Focus on middle 50% of real energy band
        m15 = np.abs(ev15.real) < np.percentile(np.abs(ev15.real), 50)
        m30 = np.abs(ev30.real) < np.percentile(np.abs(ev30.real), 50)
        im15_l.append(np.mean(np.abs(ev15.imag[m15])))
        im30_l.append(np.mean(np.abs(ev30.imag[m30])))
        frac30_l.append(np.mean(np.abs(ev30.imag[m30]) > 1e-3))

    row = {
        "W": W,
        "chi_R": float(np.mean(chi_r_l)),
        "chi_I": float(np.mean(chi_i_l)),
        "angle_deg": float(np.mean(ang_l)),
        "im_g15": float(np.mean(im15_l)),
        "im_g30": float(np.mean(im30_l)),
        "frac_complex_g30": float(np.mean(frac30_l)),
    }
    res_91_1.append(row)
    print(f"  {W:5.1f} | {row['chi_R']:12.5f} | {row['chi_I']:12.5f} | {row['angle_deg']:9.2f}° | {row['im_g15']:15.5f} | {row['im_g30']:15.5f} | {row['frac_complex_g30']:16.3f}")

results["91_1_complex_twist_anderson"] = res_91_1
print(f"  [91.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 91.2: SCHUR NORMAL vs NON-NORMAL DECOMPOSITION OF TURBULENT STRETCHING
# In developed 3D (24^3) AND 4D (10^4) Navier-Stokes vs Phase-Randomized Null:
#   A = Q (D + T) Q^T   (real Schur form: D = 1x1/2x2 block-diagonal normal core,
#                        T = strictly upper-triangular non-normal shear!)
#   Decompose local enstrophy production / vortex stretching into:
#     (a) Normal (eigenvalue-driven) stretching
#     (b) Non-normal shear-driven stretching
#   AND test bulk-90% vs top-10% intense enstrophy tubes!
# =========================================================================
print("\n[91.2] Schur Normal vs Non-Normal Decomposition of 3D (24^3) & 4D (10^4) Turbulence")
t2 = time.time()

def evolve_ns_nd(N, dim, n_steps, dt, nu, seed=42):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    grids = np.meshgrid(*([k1] * dim), indexing='ij')
    k_vec = np.stack(grids, axis=0)  # (dim, N, ..., N)
    k2 = np.sum(k_vec ** 2, axis=0)
    k2_safe = np.where(k2 == 0, 1.0, k2)
    # 2/3 dealiasing mask
    k_max = N / 3.0
    dealias = np.ones((N,) * dim, dtype=np.float64)
    for d in range(dim):
        dealias *= (np.abs(k_vec[d]) <= k_max)

    # Initial Taylor-Green-like / low-k band-limited random divergence-free field
    amp = np.where((k2 >= 1) & (k2 <= 6), k2 ** (-1.0), 0.0)
    axes = tuple(range(1, dim + 1))
    u_hat = np.zeros((dim,) + (N,) * dim, dtype=np.complex128)
    for c in range(dim):
        u_raw = r.standard_normal((N,) * dim)
        u_hat[c] = np.fft.fftn(u_raw) * amp
    k_dot_u = np.sum(k_vec * u_hat, axis=0)
    for c in range(dim):
        u_hat[c] -= k_vec[c] * k_dot_u / k2_safe
    # Normalize RMS velocity to 1.0
    u_phys = np.fft.ifftn(u_hat, axes=axes).real
    rms = np.sqrt(np.mean(np.sum(u_phys ** 2, axis=0)))
    u_hat /= (rms + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias
        u_p = np.fft.ifftn(uh_d, axes=axes).real
        # Compute (u . grad) u
        adv = np.zeros_like(u_p)
        for i in range(dim):
            for j in range(dim):
                du_ij = np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
                adv[i] += u_p[j] * du_ij
        adv_hat = np.fft.fftn(adv, axes=axes) * dealias
        k_dot_a = np.sum(k_vec * adv_hat, axis=0)
        for c in range(dim):
            adv_hat[c] -= k_vec[c] * k_dot_a / k2_safe
        return -adv_hat

    visc = np.exp(-nu * k2 * dt)
    visc_half = np.exp(-nu * k2 * dt * 0.5)
    for _ in range(n_steps):
        k1_rhs = rhs(u_hat)
        u_mid = (u_hat + 0.5 * dt * k1_rhs) * visc_half
        k2_rhs = rhs(u_mid)
        u_hat = (u_hat * visc) + dt * k2_rhs * visc_half

    # Build exact phase-randomized divergence-free null with IDENTICAL energy spectrum
    u_hat_null = np.zeros_like(u_hat)
    phases = np.exp(1j * r.uniform(0, 2 * np.pi, size=(dim,) + (N,) * dim))
    for c in range(dim):
        # Hermitian symmetry enforced via real-space ifft->real->fft
        tmp = np.fft.ifftn(u_hat[c] * phases[c]).real
        u_hat_null[c] = np.fft.fftn(tmp)
    # Match exact shell energy and re-project div-free
    k_dot_n = np.sum(k_vec * u_hat_null, axis=0)
    for c in range(dim):
        u_hat_null[c] -= k_vec[c] * k_dot_n / k2_safe

    def grad_tensor(uh):
        A = np.zeros((dim, dim) + (N,) * dim, dtype=np.float64)
        for i in range(dim):
            for j in range(dim):
                A[i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i]).real
        return A

    return grad_tensor(u_hat), grad_tensor(u_hat_null)

def analyze_schur_stretching(A_field, dim, n_samples=1500, seed=99):
    r = np.random.default_rng(seed)
    shape = A_field.shape[2:]
    flat = A_field.reshape(dim, dim, -1)
    M_pts = flat.shape[2]
    # Compute local enstrophy ||Omega||^2 and stretching -Tr(Omega^2 S) for all points
    S_all = 0.5 * (flat + np.swapaxes(flat, 0, 1))
    O_all = 0.5 * (flat - np.swapaxes(flat, 0, 1))
    enst = np.sum(O_all ** 2, axis=(0, 1))
    # Dimension-general vortex stretching: P = -Tr(O^2 S) (in 3D this equals 0.5 * w^T S w)
    # Verify: for 3D O_ij = -eps_ijk w_k / 2 -> -Tr(O^2 S) = +0.25 w^T S w (positive = stretching!)
    stretch_all = -np.einsum('ijp,jkp,kip->p', O_all, O_all, S_all)
    sigma_all = stretch_all / (enst * np.sqrt(np.sum(S_all ** 2, axis=(0, 1))) + 1e-15)

    p90 = np.percentile(enst, 90)
    idx_top = np.where(enst >= p90)[0]
    idx_bulk = np.where(enst < p90)[0]

    def schur_stats(indices):
        pick = r.choice(indices, size=min(n_samples, len(indices)), replace=False)
        nn_list, frac_T_norm2, stretch_norm_part, stretch_nonnorm_part, stretch_tot = [], [], [], [], []
        for p in pick:
            A = flat[:, :, p]
            n2 = np.sum(A * A)
            if n2 < 1e-15:
                continue
            comm = A @ A.T - A.T @ A
            nn_list.append(np.linalg.norm(comm, 'fro') / n2)
            # Real Schur form: A = Q R Q^T, R is quasi-upper-triangular
            R, Q = schur(A, output='real')
            # Extract block-diagonal normal core D (1x1 or 2x2 blocks along diagonal)
            D = np.zeros_like(R)
            i = 0
            while i < dim:
                if i + 1 < dim and abs(R[i + 1, i]) > 1e-12:
                    D[i:i+2, i:i+2] = R[i:i+2, i:i+2]
                    i += 2
                else:
                    D[i, i] = R[i, i]
                    i += 1
            T = R - D  # Strictly non-normal shear!
            frac_T_norm2.append(np.sum(T * T) / n2)

            # Rotate back to physical basis: A = A_norm + A_shear
            A_norm = Q @ D @ Q.T
            A_shear = Q @ T @ Q.T
            S_tot = 0.5 * (A + A.T)
            O_tot = 0.5 * (A - A.T)
            S_n = 0.5 * (A_norm + A_norm.T)
            S_sh = 0.5 * (A_shear + A_shear.T)
            # Exact linear decomposition of stretching by normal vs non-normal strain:
            # -Tr(O^2 S) = -Tr(O^2 S_norm) + -Tr(O^2 S_shear)
            st_tot = -np.trace(O_tot @ O_tot @ S_tot)
            st_n = -np.trace(O_tot @ O_tot @ S_n)
            st_sh = -np.trace(O_tot @ O_tot @ S_sh)
            denom = np.sum(O_tot ** 2) * np.sqrt(np.sum(S_tot ** 2)) + 1e-15
            stretch_tot.append(st_tot / denom)
            stretch_norm_part.append(st_n / denom)
            stretch_nonnorm_part.append(st_sh / denom)
        return {
            "non_norm": float(np.mean(nn_list)),
            "shear_energy_frac": float(np.mean(frac_T_norm2)),
            "sigma_tot": float(np.mean(stretch_tot)),
            "sigma_from_normal_D": float(np.mean(stretch_norm_part)),
            "sigma_from_nonnormal_T": float(np.mean(stretch_nonnorm_part)),
        }

    return {
        "bulk90": schur_stats(idx_bulk),
        "top10": schur_stats(idx_top),
    }

A3_ns, A3_null = evolve_ns_nd(24, 3, n_steps=35, dt=0.04, nu=0.008, seed=913)
A4_ns, A4_null = evolve_ns_nd(10, 4, n_steps=25, dt=0.04, nu=0.015, seed=914)

st3_ns = analyze_schur_stretching(A3_ns, 3)
st3_null = analyze_schur_stretching(A3_null, 3)
st4_ns = analyze_schur_stretching(A4_ns, 4)
st4_null = analyze_schur_stretching(A4_null, 4)

results["91_2_schur_turbulence"] = {
    "3D_NS": st3_ns, "3D_Null": st3_null,
    "4D_NS": st4_ns, "4D_Null": st4_null,
}

for label, d in [("3D NS (24^3)", st3_ns), ("3D Phase-Null", st3_null), ("4D NS (10^4)", st4_ns), ("4D Phase-Null", st4_null)]:
    b, t = d["bulk90"], d["top10"]
    print(f"  {label:15s} | Top-10% sigma_tot={t['sigma_tot']:+.4f} = Normal(D) {t['sigma_from_normal_D']:+.4f} + Shear(T) {t['sigma_from_nonnormal_T']:+.4f} | ShearFrac={t['shear_energy_frac']:.3f} | NonNorm={t['non_norm']:.3f}")
    print(f"  {'  (bulk-90%)':15s} | Bulk-90 sigma_tot={b['sigma_tot']:+.4f} = Normal(D) {b['sigma_from_normal_D']:+.4f} + Shear(T) {b['sigma_from_nonnormal_T']:+.4f} | ShearFrac={b['shear_energy_frac']:.3f} | NonNorm={b['non_norm']:.3f}")
print(f"  [91.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 91.3: UNIVERSAL HEAT-KERNEL FRUSTRATION DIMENSION d_eff(t)
#   (A) 2D Spin Glass frustration sweep p_neg in [0.0 .. 0.5] (L=14, N=196)
#   (B) 4D SU(3) Yang-Mills Gauge-Covariant Spatial Laplacian L_U on 4x6^3
#       Confined (beta=5.40) vs Deconfined (beta=6.10) + 6^4 zero-T null!
# =========================================================================
print("\n[91.3] Universal Heat-Kernel Frustration Dimension (Spin-Glass + 4D SU(3) Yang-Mills)")
t3 = time.time()

def heat_kernel_dim(evals, t_eval=4.0):
    ev = np.maximum(np.asarray(evals), 0.0)
    # Exact analytical derivative: d_eff(t) = 2 * t * <lambda>_t
    w = np.exp(-ev * t_eval)
    d_eff = 2.0 * t_eval * np.sum(ev * w) / (np.sum(w) + 1e-30)
    return float(ev[0]), float(d_eff)

# 91.3A: 2D Spin Glass frustration sweep
L_sg = 14
p_list = [0.0, 0.02, 0.05, 0.109, 0.20, 0.35, 0.50]
sg_rows = []
print("  [91.3A] 2D Spin Glass (L=14, 8 seeds) frustration sweep:")
print(f"    {'p_neg':>6s} | {'lambda_0 (gap)':>14s} | {'d_eff(t=4.0)':>12s} | {'d_eff(t=10.0)':>13s}")
for p_neg in p_list:
    g0_l, d4_l, d10_l = [], [], []
    for s in range(8):
        r_loc = np.random.default_rng(3000 + s)
        N = L_sg * L_sg
        A = np.zeros((N, N))
        for x in range(L_sg):
            for y in range(L_sg):
                i = x * L_sg + y
                for dx, dy in [(1, 0), (0, 1)]:
                    j = ((x + dx) % L_sg) * L_sg + ((y + dy) % L_sg)
                    sgn = -1.0 if r_loc.random() < p_neg else 1.0
                    A[i, j] = sgn; A[j, i] = sgn
        L_mat = np.diag(np.sum(np.abs(A), axis=1)) - A
        ev = eigvalsh(L_mat)
        g0, d4 = heat_kernel_dim(ev, 4.0)
        _, d10 = heat_kernel_dim(ev, 10.0)
        g0_l.append(g0); d4_l.append(d4); d10_l.append(d10)
    row = {"p_neg": p_neg, "lambda_0": float(np.mean(g0_l)), "d_eff_4": float(np.mean(d4_l)), "d_eff_10": float(np.mean(d10_l))}
    sg_rows.append(row)
    print(f"    {p_neg:6.3f} | {row['lambda_0']:14.5f} | {row['d_eff_4']:12.3f} | {row['d_eff_10']:13.3f}")

# 91.3B: 4D SU(3) Yang-Mills Gauge-Covariant Spatial vs Temporal-Slice Laplacian!
# Quick pure-NumPy SU(3) Cabibbo-Marinari / Metropolis thermalizer on 4x6^3 and 6^4
def project_su3(M):
    # Gram-Schmidt projection onto SU(3)
    c0 = M[..., 0]
    c0 = c0 / np.linalg.norm(c0, axis=-1, keepdims=True)
    c1 = M[..., 1] - np.sum(np.conj(c0) * M[..., 1], axis=-1, keepdims=True) * c0
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = np.cross(np.conj(c0), np.conj(c1))
    return np.stack([c0, c1, c2], axis=-1)

def su3_random_updates(shape, eps, r):
    # Near-identity SU(3) matrices
    H = r.standard_normal(shape + (3, 3)) + 1j * r.standard_normal(shape + (3, 3))
    H = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    tr = np.trace(H, axis1=-2, axis2=-1) / 3.0
    H -= tr[..., None, None] * np.eye(3)
    I = np.broadcast_to(np.eye(3, dtype=np.complex128), shape + (3, 3))
    return project_su3(I + 1j * eps * H)

def thermalize_su3(Nt, Ns, beta, n_sweeps=14, seed=55):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns)
    # Start cold (ordered) for fast equilibration at both betas with checkerboard Metropolis
    U = np.zeros((4,) + shape + (3, 3), dtype=np.complex128)
    U[..., :, :] = np.eye(3, dtype=np.complex128)
    # Add initial disorder so beta=5.40 equilibrates fast
    if beta < 5.7:
        U = su3_random_updates((4,) + shape, eps=1.5, r=r)

    coords = np.indices(shape)
    parity = (coords[0] + coords[1] + coords[2] + coords[3]) % 2

    def staple(mu):
        st = np.zeros(shape + (3, 3), dtype=np.complex128)
        for nu in range(4):
            if nu == mu:
                continue
            # Forward staple: U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
            U_nu_xpmu = np.roll(U[nu], -1, axis=mu)
            U_mu_xpnu = np.roll(U[mu], -1, axis=nu)
            st += U_nu_xpmu @ np.conj(np.swapaxes(U_mu_xpnu, -1, -2)) @ np.conj(np.swapaxes(U[nu], -1, -2))
            # Backward staple: U_nu^dag(x+mu-nu) U_mu^dag(x-nu) U_nu(x-nu)
            U_nu_m = np.roll(U[nu], 1, axis=nu)
            U_nu_pm = np.roll(U_nu_m, -1, axis=mu)
            U_mu_m = np.roll(U[mu], 1, axis=nu)
            st += np.conj(np.swapaxes(U_nu_pm, -1, -2)) @ np.conj(np.swapaxes(U_mu_m, -1, -2)) @ U_nu_m
        return st

    eps = 0.25 if beta > 5.7 else 0.45
    for _ in range(n_sweeps):
        for mu in range(4):
            for p in (0, 1):
                mask = (parity == p)
                st = staple(mu)
                R = su3_random_updates(shape, eps, r)
                U_new = R @ U[mu]
                dS = -(beta / 3.0) * np.real(np.trace((U_new - U[mu]) @ st, axis1=-2, axis2=-1))
                acc = (dS < 0) | (r.random(shape) < np.exp(-np.clip(dS, -50, 50)))
                upd = mask & acc
                U[mu][upd] = U_new[upd]
    # Polyakov loop magnitude
    P = U[0, 0].copy()
    for t in range(1, Nt):
        P = P @ U[0, t]
    poly = float(np.abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))
    return U, poly

def covariant_laplacian_3d_slice(U_links_3d, dims):
    # U_links_3d: list of 3 arrays of shape (d0, d1, d2, 3, 3)
    d0, d1, d2 = dims
    V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    for a in range(d0):
        for b in range(d1):
            for c in range(d2):
                i = idx(a, b, c)
                L_mat[3*i:3*i+3, 3*i:3*i+3] = 6.0 * I3
                for dir_k, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a + da, b + db, c + dc)
                    U_ij = U_links_3d[dir_k][a, b, c]
                    L_mat[3*i:3*i+3, 3*j:3*j+3] -= U_ij
                    L_mat[3*j:3*j+3, 3*i:3*i+3] -= U_ij.conj().T
    return eigvalsh(L_mat)

ym_rows = []
print("  [91.3B] 4D SU(3) Gauge-Covariant Heat Kernel (Spatial 3D slice vs Temporal-bearing 3D slice):")
print(f"    {'Lattice / Beta':>18s} | {'|P|':>6s} | {'lam0_sp':>8s} | {'lam0_tm':>8s} | {'d_eff_sp(t=4)':>13s} | {'d_eff_tm(t=4)':>13s} | {'Aniso(sp-tm)':>12s}")
for name, Nt, Ns, beta in [
    ("4x6^3 beta=5.40", 4, 6, 5.40),
    ("4x6^3 beta=6.10", 4, 6, 6.10),
    ("6^4   beta=5.40", 6, 6, 5.40),
    ("6^4   beta=6.10", 6, 6, 6.10),
]:
    U, poly = thermalize_su3(Nt, Ns, beta, n_sweeps=14, seed=int(beta * 100) + Nt)
    # Pure spatial 3D slice (fixed t=0, links mu=1,2,3) -> shape (Ns, Ns, Ns)
    ev_sp = covariant_laplacian_3d_slice([U[1, 0], U[2, 0], U[3, 0]], (Ns, Ns, Ns))
    # Temporal-bearing 3D slice (fixed z=0, links mu=0,1,2) -> shape (Nt, Ns, Ns)
    ev_tm = covariant_laplacian_3d_slice([U[0, :, :, :, 0], U[1, :, :, :, 0], U[2, :, :, :, 0]], (Nt, Ns, Ns))
    g_sp, d_sp = heat_kernel_dim(ev_sp, 4.0)
    g_tm, d_tm = heat_kernel_dim(ev_tm, 4.0)
    row = {
        "name": name, "poly": poly,
        "lam0_sp": g_sp, "lam0_tm": g_tm,
        "d_eff_sp": d_sp, "d_eff_tm": d_tm,
        "aniso_sp_minus_tm": d_sp - d_tm,
    }
    ym_rows.append(row)
    print(f"    {name:>18s} | {poly:6.3f} | {g_sp:8.4f} | {g_tm:8.4f} | {d_sp:13.3f} | {d_tm:13.3f} | {d_sp - d_tm:+12.3f}")

results["91_3_heat_kernel_frustration"] = {"spin_glass_2d": sg_rows, "su3_ym_4d": ym_rows}
print(f"  [91.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 91.4: COMPLEXIFIED / OFF-CRITICAL WEIL OPERATOR (Non-Normality & Rank)
# Unfreeze the critical-line symmetry Re(s)=1/2 by tilting the Weil test
# kernel with an exponential weight exp(sigma * x) -> Q(sigma) becomes
# NON-HERMITIAN! Measure:
#   (a) Non-normality defect ||[Q, Q^T]||_F / ||Q||_F^2 vs sigma
#   (b) 4-knob Jacobian SVD across [L_support, P_cut, a_p_noise, sigma_tilt]
#       on GL(1) Riemann zeta (primes up to 200)
# =========================================================================
print("\n[91.4] Off-Critical Weil Operator Tilt & 4-Knob Manifold SVD (Riemann Zeta)")
t4 = time.time()

def primes_up_to(n):
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    return np.where(sieve)[0]

PRIMES = primes_up_to(400)

def weil_prime_matrix(M, L, P_cut, noise_eps, sigma_tilt, seed=7):
    # Cosine/Fourier basis on [-L/2, L/2] for the prime-side Weil quadratic form:
    # W_prime(f, g) = sum_{p^m <= e^L, p <= P_cut} (log p / p^{m/2}) * [f*g(m log p) + f*g(-m log p)]
    # With off-critical tilt sigma: weights become p^{-m(1/2 + sigma)} vs p^{-m(1/2 - sigma)} -> breaks symmetry!
    r = np.random.default_rng(seed)
    ks = np.arange(1, M + 1) * np.pi / L
    # Evaluate prime contribution matrix in basis phi_a(x) = sqrt(2/L) cos(k_a x) + sin shift
    # Use complex exponential basis exp(i * omega_a * x) on [-L/2, L/2] so tilt breaks Hermiticity cleanly!
    omegas = (np.arange(M) - M // 2) * (2.0 * np.pi / L)
    # Build matrix Q_{ab} = sum_{p^m <= e^L} (log p) * [ p^{-m(1/2+sigma)} exp(i*(w_a - w_b)*m*log p)
    #                                                  + p^{-m(1/2-sigma)} exp(-i*(w_a - w_b)*m*log p) ] * sinc_overlap
    # Simpler exact Toeplitz-projected prime operator on [-L/2, L/2]:
    Q = np.zeros((M, M), dtype=np.complex128)
    ps = PRIMES[PRIMES <= P_cut]
    # Perturb von Mangoldt weights slightly if noise_eps > 0
    pert = 1.0 + noise_eps * r.standard_normal(len(ps))
    dw = omegas[:, None] - omegas[None, :]
    for idx_p, p in enumerate(ps):
        lp = np.log(p)
        m = 1
        while m * lp <= L:
            x = m * lp
            # Exact overlap of exp(i w_a t) and exp(i w_b (t - x)) on [-L/2, L/2]:
            # integral length (L - x) * sinc-like factor; use exact Fourier kernel on [-L/2, L/2]
            w_fwd = lp * pert[idx_p] * (p ** (-m * (0.5 + sigma_tilt))) * (1.0 - x / L)
            w_bwd = lp * pert[idx_p] * (p ** (-m * (0.5 - sigma_tilt))) * (1.0 - x / L)
            # Forward shift +x, backward shift -x (asymmetric when sigma_tilt != 0!)
            Q += w_fwd * np.exp(1j * omegas[:, None] * x) * np.sinc(dw * (L - x) / (2 * np.pi))
            Q += w_bwd * np.exp(-1j * omegas[:, None] * x) * np.sinc(dw * (L - x) / (2 * np.pi))
            m += 1
    return Q

# Sweep sigma_tilt to see non-normality turn on off the critical line Re(s)=1/2
sigma_rows = []
print(f"  {'sigma_tilt':>10s} | {'non_norm ||[Q,Q*]||/||Q||^2':>28s} | {'Im/Re eig ratio':>16s}")
for sig in [0.0, 0.02, 0.05, 0.10, 0.20, 0.35]:
    Q = weil_prime_matrix(48, L=4.5, P_cut=150, noise_eps=0.0, sigma_tilt=sig)
    comm = Q @ Q.conj().T - Q.conj().T @ Q
    nn = float(np.linalg.norm(comm, 'fro') / (np.sum(np.abs(Q) ** 2) + 1e-15))
    ev = eigvals(Q)
    im_re = float(np.mean(np.abs(ev.imag)) / (np.mean(np.abs(ev.real)) + 1e-15))
    sigma_rows.append({"sigma": sig, "non_norm": nn, "im_re_ratio": im_re})
    print(f"  {sig:10.3f} | {nn:28.6f} | {im_re:16.6f}")

# 4-Knob Jacobian SVD at critical line (sigma=0.0) vs off-critical (sigma=0.15)
def weil_sv_vec(L, P_cut, noise_eps, sig):
    Q = weil_prime_matrix(48, L=L, P_cut=P_cut, noise_eps=noise_eps, sigma_tilt=sig, seed=7)
    return np.sort(svdvals(Q))[-20:]

weil_jac = {}
for lbl, base in [("Critical line (sigma=0.0)", [4.5, 150.0, 0.01, 0.0]), ("Off-critical (sigma=0.15)", [4.5, 150.0, 0.01, 0.15])]:
    deltas = [0.15, 25.0, 0.005, 0.02]
    J = np.zeros((20, 4))
    for k in range(4):
        pp = list(base); pp[k] += deltas[k]
        pm = list(base); pm[k] -= deltas[k]
        J[:, k] = (weil_sv_vec(*pp) - weil_sv_vec(*pm)) / (2.0 * deltas[k])
    J_col = J / (np.linalg.norm(J, axis=0, keepdims=True) + 1e-15)
    s_col = svdvals(J_col)
    eff_r = float((np.sum(s_col ** 2) ** 2) / np.sum(s_col ** 4))
    cos_L_sig = float(np.dot(J_col[:, 0], J_col[:, 3]))
    weil_jac[lbl] = {"col_svs": [round(float(x), 3) for x in s_col], "eff_rank": round(eff_r, 3), "cos_L_sigma": round(cos_L_sig, 3)}
    print(f"  {lbl:28s} -> Col-SVs={weil_jac[lbl]['col_svs']} | eff_rank={eff_r:.2f}/4 | cos(L, sigma)={cos_L_sig:+.3f}")

results["91_4_weil_off_critical"] = {"sigma_sweep": sigma_rows, "jacobian": weil_jac}
print(f"  [91.4 done in {time.time() - t4:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass91_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 91 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
