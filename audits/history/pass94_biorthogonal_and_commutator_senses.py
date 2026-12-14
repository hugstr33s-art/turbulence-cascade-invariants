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
from scipy.linalg import eig, eigvalsh, svdvals

t_start = time.time()
results = {}

print("=" * 78)
print("PASS 94: NEW OPERATOR SENSES — BIORTHOGONAL PETERMANN RIGIDITY (4 DOMAINS),")
print("         CROSS-SCALE TURBULENCE COMMUTATOR [A_L, A_S], g->0 RG & 4-CURVE WEIL")
print("=" * 78)

# Helper: Biorthogonal Petermann factor K_n = 1 / |<L_n | R_n>|^2 (with unit-norm L_n, R_n)
# For normal/Hermitian matrices, K_n = 1.0000 identically. Near Exceptional Points, K_n >> 1!
def petermann_stats(M, idx_selector=None):
    # scipy.linalg.eig returns w, vl, vr where vl[:, i]^H M = w[i] vl[:, i]^H and M vr[:, i] = w[i] vr[:, i]
    w, vl, vr = eig(M, left=True, right=True)
    # Normalize columns (scipy already normalizes to unit 2-norm, enforce defensively)
    vl = vl / (np.linalg.norm(vl, axis=0, keepdims=True) + 1e-15)
    vr = vr / (np.linalg.norm(vr, axis=0, keepdims=True) + 1e-15)
    overlaps = np.abs(np.sum(np.conj(vl) * vr, axis=0))
    K = 1.0 / np.maximum(overlaps ** 2, 1e-12)
    if idx_selector is not None:
        sel = idx_selector(w)
        K = K[sel]
    return float(np.median(K)), float(np.percentile(K, 90)), float(np.max(K))


# =========================================================================
# 94.1: INFINITESIMAL g -> 0 LIMIT OF 3D ANDERSON COMPLEX MOBILITY ANGLE
# Using th0 = 0.05, d_th = 0.04 (8x smaller than Pass 93's 0.40) on L=4,6,8
# Does the RG crossing snap up from W~12 toward exact W_c = 16.5?
# =========================================================================
print("\n[94.1] Infinitesimal g -> 0 Limit of 3D Anderson Complex Mobility Angle (L=4, 6, 8)")
t1 = time.time()

def build_anderson_3d_complex(L, W, theta_r, g_imag, eps):
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y, z: (x % L) * L * L + (y % L) * L + (z % L)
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

def measure_angle_small_g(L, W, eps, th0=0.05, d_th=0.04, n_mid=24):
    # Use second-order curvature near 0: |s(th) - s(0)| / th^2 is O(1) at 0,
    # OR linear slope at tiny th0=0.05! Compare both via small-th0 linear slope.
    sr0 = np.sort(svdvals(build_anderson_3d_complex(L, W, th0, 0.0, eps)))[:n_mid]
    sr1 = np.sort(svdvals(build_anderson_3d_complex(L, W, th0 + d_th, 0.0, eps)))[:n_mid]
    si0 = np.sort(svdvals(build_anderson_3d_complex(L, W, 0.0, th0, eps)))[:n_mid]
    si1 = np.sort(svdvals(build_anderson_3d_complex(L, W, 0.0, th0 + d_th, eps)))[:n_mid]
    cr = np.median(np.abs(sr1 - sr0)) / d_th
    ci = np.median(np.abs(si1 - si0)) / d_th
    return float(np.degrees(np.arctan2(ci, cr + 1e-15)))

W_list = [10.0, 14.0, 16.5, 19.0, 24.0]
L_cfg = [(4, 12), (6, 8), (8, 4)]
fss_small = {str(L): {} for L, _ in L_cfg}
for L, n_seeds in L_cfg:
    N = L ** 3
    n_mid = min(24, N // 4)
    for W in W_list:
        angs = []
        for s in range(n_seeds):
            eps = np.random.default_rng(9400 + L * 100 + s).uniform(-0.5, 0.5, size=N)
            angs.append(measure_angle_small_g(L, W, eps, th0=0.05, d_th=0.04, n_mid=n_mid))
        fss_small[str(L)][str(W)] = {
            "mean": float(np.mean(angs)),
            "se": float(np.std(angs, ddof=1) / np.sqrt(n_seeds)),
        }

print(f"  {'W':>5s} | {'L=4 (th0=0.05)':>15s} | {'L=6 (th0=0.05)':>15s} | {'L=8 (th0=0.05)':>15s} | {'Delta(8-4)':>11s}")
for W in W_list:
    d4, d6, d8 = fss_small["4"][str(W)], fss_small["6"][str(W)], fss_small["8"][str(W)]
    print(f"  {W:5.1f} | {d4['mean']:6.2f} ± {d4['se']:4.2f} | {d6['mean']:6.2f} ± {d6['se']:4.2f} | {d8['mean']:6.2f} ± {d8['se']:4.2f} | {d8['mean']-d4['mean']:+10.2f}°")
results["94_1_anderson_small_g_fss"] = fss_small
print(f"  [94.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 94.2: MULTI-CURVE GL(2) WEIL OFF-CRITICAL NON-NORMALITY AUDIT
# Test 4 distinct elliptic curves: 11a1, 14a1, 15a1, 37a1 against 30x exact
# shuffled-a_p nulls at sigma=0.15 across L=4.0 and L=4.5!
# =========================================================================
print("\n[94.2] Multi-Curve GL(2) Off-Critical Weil Non-Normality Audit (4 Elliptic Curves vs 30x Shuffled Nulls)")
t2 = time.time()

def primes_up_to(n):
    sieve = np.ones(n + 1, dtype=bool); sieve[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]: sieve[i*i::i] = False
    return np.where(sieve)[0]

PRIMES = primes_up_to(100)
# Exact Frobenius traces a_p for 4 famous conductor-minimal elliptic curves (verified by point counting mod p):
def compute_ap_elliptic(a1, a2, a3, a4, a6, primes):
    # y^2 + a1 xy + a3 y = x^3 + a2 x^2 + a4 x + a6 (mod p)
    ap_map = {}
    for p in primes:
        p = int(p)
        xs = np.arange(p)
        ys = np.arange(p)
        # Vectorized point count mod p
        rhs = (xs**3 + a2 * xs**2 + a4 * xs + a6) % p
        # For each x, count y in [0..p-1] with y^2 + (a1*x + a3)*y - rhs == 0 mod p
        lhs = (ys[:, None]**2 + (a1 * xs[None, :] + a3) * ys[:, None]) % p
        n_affine = int(np.sum(lhs == rhs[None, :]))
        # Number of points on E(F_p) = n_affine + 1 (point at infinity), a_p = p + 1 - #E(F_p) = p - n_affine
        ap_map[p] = p - n_affine
    return ap_map

CURVES = {
    "11a1 (N=11)": (0, -1, 1, -10, -20),
    "14a1 (N=14)": (1, 0, 1, 4, -6),
    "15a1 (N=15)": (1, 1, 1, -10, -10),
    "37a1 (N=37)": (0, 0, 1, -1, 0),
}

def weil_matrix_from_cp(cp_map, M=48, L=4.5, sigma=0.15):
    omegas = (np.arange(M) - M // 2) * (2.0 * np.pi / L)
    dw = omegas[:, None] - omegas[None, :]
    mw = 0.5 * (omegas[:, None] + omegas[None, :])
    Q = np.zeros((M, M), dtype=np.complex128)
    for p, cp in cp_map.items():
        lp = np.log(p)
        m = 1
        while m * lp <= L:
            x = m * lp
            w_fwd = lp * cp * (p ** (-m * (0.5 + sigma))) * (1.0 - x / L)
            w_bwd = lp * cp * (p ** (-m * (0.5 - sigma))) * (1.0 - x / L)
            sinc_m = np.sinc(dw * (L - x) / (2.0 * np.pi))
            Q += w_fwd * np.exp(1j * mw * x) * sinc_m + w_bwd * np.exp(-1j * mw * x) * sinc_m
            m += 1
    return Q

ps_90 = [int(p) for p in PRIMES if p <= 90]
weil_audit = {}
print(f"  {'Curve':>14s} | {'non_norm':>9s} | {'Shuffled (30x)':>18s} | {'z-score':>8s} | {'Petermann K_med':>15s} | {'Shuf K_med':>11s}")
r_sh = np.random.default_rng(9422)
for cname, coeffs in CURVES.items():
    ap = compute_ap_elliptic(*coeffs, ps_90)
    cp = {p: ap[p] / np.sqrt(p) for p in ps_90}
    Q = weil_matrix_from_cp(cp, M=48, L=4.5, sigma=0.15)
    comm = Q @ Q.conj().T - Q.conj().T @ Q
    nn = float(np.linalg.norm(comm, 'fro') / (np.sum(np.abs(Q) ** 2) + 1e-15))
    k_med, k_p90, _ = petermann_stats(Q)

    vals = [cp[p] for p in ps_90]
    sh_nn, sh_k = [], []
    for _ in range(30):
        perm = r_sh.permutation(vals)
        Qs = weil_matrix_from_cp({p: float(v) for p, v in zip(ps_90, perm)}, M=48, L=4.5, sigma=0.15)
        cs = Qs @ Qs.conj().T - Qs.conj().T @ Qs
        sh_nn.append(float(np.linalg.norm(cs, 'fro') / (np.sum(np.abs(Qs) ** 2) + 1e-15)))
        km, _, _ = petermann_stats(Qs)
        sh_k.append(km)
    z = (nn - np.mean(sh_nn)) / (np.std(sh_nn, ddof=1) + 1e-15)
    weil_audit[cname] = {
        "non_norm": nn, "shuf_mean": float(np.mean(sh_nn)), "shuf_sd": float(np.std(sh_nn, ddof=1)),
        "z_score": float(z), "K_med": k_med, "K_p90": k_p90, "shuf_K_med": float(np.mean(sh_k)),
    }
    print(f"  {cname:>14s} | {nn:9.5f} | {np.mean(sh_nn):8.5f} ± {np.std(sh_nn, ddof=1):7.5f} | {z:+7.2f}σ | {k_med:15.3f} | {np.mean(sh_k):11.3f}")

# Also GL(1) Petermann check for comparison
Q_gl1 = weil_matrix_from_cp({p: 1.0 for p in ps_90}, M=48, L=4.5, sigma=0.15)
k1_med, k1_p90, _ = petermann_stats(Q_gl1)
print(f"  {'GL(1) Riemann':>14s} | {'(ref)':>9s} | {'-':>18s} | {'-':>8s} | {k1_med:15.3f} | {'p90=' + f'{k1_p90:.2f}':>11s}")
weil_audit["GL1_ref"] = {"K_med": k1_med, "K_p90": k1_p90}
results["94_2_weil_multicurve_and_petermann"] = weil_audit
print(f"  [94.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 94.3: NEW SENSE #5 — BIORTHOGONAL PETERMANN FACTOR K_n ACROSS 3D ANDERSON
#       AND 4D SU(3) YANG-MILLS (Near Exceptional Points vs Rigidity!)
# =========================================================================
print("\n[94.3] Biorthogonal Petermann Factor K_n = 1/|<L_n|R_n>|^2 Across Anderson & 4D SU(3)")
t3 = time.time()

# 94.3A: 3D Anderson L=6 at g=1.5 across W in [4, 10, 16.5, 22, 30]
and_pet = []
print("  [94.3A] 3D Anderson (L=6, g=1.5, 4 seeds) Petermann Factor (middle 50% band):")
for W in [4.0, 10.0, 16.5, 22.0, 30.0]:
    km_l, kp_l = [], []
    for s in range(4):
        eps = np.random.default_rng(9430 + s).uniform(-0.5, 0.5, size=216)
        H = build_anderson_3d_complex(6, W, 0.0, 1.5, eps)
        km, kp, _ = petermann_stats(H, idx_selector=lambda w: np.abs(w.real) < np.percentile(np.abs(w.real), 50))
        km_l.append(km); kp_l.append(kp)
    row = {"W": W, "K_med": float(np.mean(km_l)), "K_p90": float(np.mean(kp_l))}
    and_pet.append(row)
    print(f"    W={W:4.1f} | K_med = {row['K_med']:8.3f} | K_p90 = {row['K_p90']:9.3f}")

# 94.3B: 4D SU(3) Yang-Mills (4x6^3, g=1.5) Confined vs Deconfined Petermann Factor!
def project_su3(M):
    c0 = M[..., 0]; c0 = c0 / np.linalg.norm(c0, axis=-1, keepdims=True)
    c1 = M[..., 1] - np.sum(np.conj(c0) * M[..., 1], axis=-1, keepdims=True) * c0
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = np.cross(np.conj(c0), np.conj(c1))
    return np.stack([c0, c1, c2], axis=-1)

def su3_rand(shape, eps, r):
    H = r.standard_normal(shape + (3, 3)) + 1j * r.standard_normal(shape + (3, 3))
    H = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    H -= (np.trace(H, axis1=-2, axis2=-1) / 3.0)[..., None, None] * np.eye(3)
    return project_su3(np.broadcast_to(np.eye(3, dtype=np.complex128), shape + (3, 3)) + 1j * eps * H)

def thermalize_su3(Nt, Ns, beta, n_sweeps=14, seed=55):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns)
    U = su3_rand((4,) + shape, 1.5, r) if beta < 5.7 else np.broadcast_to(np.eye(3, dtype=np.complex128), (4,) + shape + (3, 3)).copy()
    coords = np.indices(shape); parity = (coords[0] + coords[1] + coords[2] + coords[3]) % 2
    eps = 0.25 if beta >= 5.7 else 0.45
    for _ in range(n_sweeps):
        for mu in range(4):
            for p in (0, 1):
                st = np.zeros(shape + (3, 3), dtype=np.complex128)
                for nu in range(4):
                    if nu == mu: continue
                    st += np.roll(U[nu], -1, axis=mu) @ np.conj(np.swapaxes(np.roll(U[mu], -1, axis=nu), -1, -2)) @ np.conj(np.swapaxes(U[nu], -1, -2))
                    unm = np.roll(U[nu], 1, axis=nu)
                    st += np.conj(np.swapaxes(np.roll(unm, -1, axis=mu), -1, -2)) @ np.conj(np.swapaxes(np.roll(U[mu], 1, axis=nu), -1, -2)) @ unm
                R = su3_rand(shape, eps, r); Un = R @ U[mu]
                dS = -(beta / 3.0) * np.real(np.trace((Un - U[mu]) @ st, axis1=-2, axis2=-1))
                upd = (parity == p) & ((dS < 0) | (r.random(shape) < np.exp(-np.clip(dS, -50, 50))))
                U[mu][upd] = Un[upd]
    return U

def build_cov_lap(U_links, dims, g_imag=1.5):
    d0, d1, d2 = dims; V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    ff, fb = np.exp(g_imag / d0), np.exp(-g_imag / d0)
    for a in range(d0):
        for b in range(d1):
            for c in range(d2):
                i = idx(a, b, c); L_mat[3*i:3*i+3, 3*i:3*i+3] = 6.0 * I3
                for dk, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a+da, b+db, c+dc); Uij = U_links[dk][a, b, c]
                    if dk == 0:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= ff * Uij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= fb * Uij.conj().T
                    else:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= Uij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= Uij.conj().T
    return L_mat

ym_pet = []
print("  [94.3B] 4D SU(3) (4x6^3, g=1.5, 2 configs) Infrared Lowest-24 Modes Petermann Factor:")
for lbl, beta in [("Confined (beta=5.40)", 5.40), ("Deconfined (beta=6.10)", 6.10)]:
    ks_med, ks_p90, kt_med, kt_p90 = [], [], [], []
    for c in range(2):
        U = thermalize_su3(4, 6, beta, n_sweeps=14, seed=9435 + c * 17 + int(beta * 10))
        Ls = build_cov_lap([U[1, 0], U[2, 0], U[3, 0]], (6, 6, 6), g_imag=1.5)
        Lt = build_cov_lap([U[0, :, :, :, 0], U[1, :, :, :, 0], U[2, :, :, :, 0]], (4, 6, 6), g_imag=1.5)
        sm, sp, _ = petermann_stats(Ls, idx_selector=lambda w: np.argsort(w.real)[:24])
        tm, tp, _ = petermann_stats(Lt, idx_selector=lambda w: np.argsort(w.real)[:24])
        ks_med.append(sm); ks_p90.append(sp); kt_med.append(tm); kt_p90.append(tp)
    row = {"regime": lbl, "K_sp_med": float(np.mean(ks_med)), "K_sp_p90": float(np.mean(ks_p90)),
           "K_tm_med": float(np.mean(kt_med)), "K_tm_p90": float(np.mean(kt_p90))}
    ym_pet.append(row)
    print(f"    {lbl:24s} | Spatial K_med={row['K_sp_med']:7.2f} (p90={row['K_sp_p90']:8.2f}) | Temporal K_med={row['K_tm_med']:7.2f} (p90={row['K_tm_p90']:8.2f})")

results["94_3_petermann_anderson_ym"] = {"anderson_3d": and_pet, "su3_ym_4d": ym_pet}
print(f"  [94.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 94.4: NEW SENSE #6 — CROSS-SCALE MATRIX COMMUTATOR [A_L, A_S] & PETERMANN
#       IN 3D NAVIER-STOKES (24^3) vs EXACT PHASE-RANDOMIZED NULL!
# Do large-scale and small-scale velocity-gradient tensors commute less or
# more in real turbulence? Test adjacent octaves (2:1) vs distant (4:1)!
# =========================================================================
print("\n[94.4] Cross-Scale Matrix Commutator [A_L, A_S] & Petermann Rigidity in 3D NS (24^3)")
t4 = time.time()

def evolve_ns3d_uhat(N=24, n_steps=35, dt=0.04, nu=0.008, seed=944):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')
    k_vec = np.stack([kx, ky, kz], axis=0)
    k2 = kx**2 + ky**2 + kz**2; kmag = np.sqrt(k2)
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) <= N/3) & (np.abs(ky) <= N/3) & (np.abs(kz) <= N/3)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    u_hat = np.zeros((3, N, N, N), dtype=np.complex128)
    for c in range(3): u_hat[c] = np.fft.fftn(r.standard_normal((N, N, N))) * amp
    ku = np.sum(k_vec * u_hat, axis=0)
    for c in range(3): u_hat[c] -= k_vec[c] * ku / k2_safe
    up = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
    u_hat /= (np.sqrt(np.mean(np.sum(up**2, axis=0))) + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias
        up = np.fft.ifftn(uh_d, axes=(1, 2, 3)).real
        adv = np.zeros_like(up)
        for i in range(3):
            for j in range(3):
                adv[i] += up[j] * np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
        ah = np.fft.fftn(adv, axes=(1, 2, 3)) * dealias
        ka = np.sum(k_vec * ah, axis=0)
        for c in range(3): ah[c] -= k_vec[c] * ka / k2_safe
        return -ah

    visc = np.exp(-nu * k2 * dt); vh = np.exp(-nu * k2 * dt * 0.5)
    for _ in range(n_steps):
        k1r = rhs(u_hat); um = (u_hat + 0.5 * dt * k1r) * vh; k2r = rhs(um)
        u_hat = u_hat * visc + dt * k2r * vh

    u_null = np.zeros_like(u_hat)
    for c in range(3):
        ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(N, N, N)))
        u_null[c] = np.fft.fftn(np.fft.ifftn(u_hat[c] * ph).real)
    kn = np.sum(k_vec * u_null, axis=0)
    for c in range(3): u_null[c] -= k_vec[c] * kn / k2_safe
    return u_hat, u_null, k_vec, kmag

u_ns, u_null, k_vec, kmag = evolve_ns3d_uhat()

def band_grad(uh, k_lo, k_hi):
    mask = (kmag >= k_lo) & (kmag < k_hi)
    A = np.zeros((3, 3) + kmag.shape)
    for i in range(3):
        for j in range(3):
            A[i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i] * mask).real
    return A.reshape(3, 3, -1)

def commutator_and_petermann_3d(uh, label):
    # Full field Petermann factor (top-10% enstrophy vs bulk-90%)
    A_full = band_grad(uh, 0.5, 100.0)
    O_full = 0.5 * (A_full - np.swapaxes(A_full, 0, 1))
    enst = np.sum(O_full**2, axis=(0, 1))
    p90 = np.percentile(enst, 90)
    r_p = np.random.default_rng(9445)
    k_top, k_bulk = [], []
    for idx_arr, tgt in [(np.where(enst >= p90)[0], k_top), (np.where(enst < p90)[0], k_bulk)]:
        for p in r_p.choice(idx_arr, size=400, replace=False):
            km, _, _ = petermann_stats(A_full[:, :, p])
            tgt.append(km)

    # Cross-scale matrix commutator ||[A_L, A_S]||_F / (||A_L||_F ||A_S||_F)
    # Band 1: k in [1, 2.5), Band 2: [2.5, 5.0) (2:1 adjacent), Band 3: [5.0, 9.0) (4:1 distant from Band 1)
    A1 = band_grad(uh, 1.0, 2.5)
    A2 = band_grad(uh, 2.5, 5.0)
    A3 = band_grad(uh, 5.0, 9.0)

    def comm_ratio(X, Y):
        # X, Y shape (3, 3, V)
        XY = np.einsum('ijv,jkv->ikv', X, Y)
        YX = np.einsum('ijv,jkv->ikv', Y, X)
        C = XY - YX
        num = np.sqrt(np.sum(C**2, axis=(0, 1)))
        den = np.sqrt(np.sum(X**2, axis=(0, 1)) * np.sum(Y**2, axis=(0, 1))) + 1e-15
        # Also test symmetric strain commutator [S_L, S_S] (measures eigenframe alignment!)
        SX = 0.5 * (X + np.swapaxes(X, 0, 1))
        SY = 0.5 * (Y + np.swapaxes(Y, 0, 1))
        SC = np.einsum('ijv,jkv->ikv', SX, SY) - np.einsum('ijv,jkv->ikv', SY, SX)
        s_num = np.sqrt(np.sum(SC**2, axis=(0, 1)))
        s_den = np.sqrt(np.sum(SX**2, axis=(0, 1)) * np.sum(SY**2, axis=(0, 1))) + 1e-15
        return float(np.mean(num / den)), float(np.mean(s_num / s_den))

    c12, s12 = comm_ratio(A1, A2)
    c23, s23 = comm_ratio(A2, A3)
    c13, s13 = comm_ratio(A1, A3)
    out = {
        "Petermann_top10_med": float(np.median(k_top)),
        "Petermann_bulk90_med": float(np.median(k_bulk)),
        "comm_A_12_2to1": c12, "comm_S_12_2to1": s12,
        "comm_A_23_2to1": c23, "comm_S_23_2to1": s23,
        "comm_A_13_4to1": c13, "comm_S_13_4to1": s13,
    }
    print(f"  {label:14s} | Petermann K_med: top10={out['Petermann_top10_med']:.3f}, bulk90={out['Petermann_bulk90_med']:.3f}")
    print(f"  {'':14s} | [A_L, A_S] (2:1) 1-2={c12:.4f}, 2-3={c23:.4f} | (4:1) 1-3={c13:.4f}")
    print(f"  {'':14s} | [S_L, S_S] (2:1) 1-2={s12:.4f}, 2-3={s23:.4f} | (4:1) 1-3={s13:.4f}")
    return out

res_ns = commutator_and_petermann_3d(u_ns, "3D NS (24^3)")
res_null = commutator_and_petermann_3d(u_null, "3D Phase-Null")
results["94_4_turbulence_commutator_petermann"] = {"NS": res_ns, "Null": res_null}
print(f"  [94.4 done in {time.time() - t4:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass94_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 94 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
