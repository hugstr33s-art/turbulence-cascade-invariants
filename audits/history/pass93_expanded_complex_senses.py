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
results = {}

print("=" * 78)
print("PASS 93: EXPANDED OPERATOR SENSES — EVEN-PARITY RG, SU(3) BETA-SWEEP,")
print("         4-DOMAIN COMPLEX ANGLE, GL(1..3) COMMUTATOR & CAUSAL SCHUR SHEAR")
print("=" * 78)

# =========================================================================
# 93.1: EVEN-PARITY 3D ANDERSON RG CROSSING (L = 4, 6, 8) + 4D (L = 4)
# Eliminates bipartite odd/even parity oscillation seen in Pass 92.1!
# =========================================================================
print("\n[93.1] Even-Parity 3D Anderson RG Crossing of Phi(W, L) (L=4, 6, 8) + 4D Check (L=4)")
t1 = time.time()

def build_anderson_nd_complex(L, dim, W, theta_r, g_imag, eps):
    N = L ** dim
    H = np.zeros((N, N), dtype=np.complex128)
    tx_fwd = -np.exp(1j * theta_r / L + g_imag / L)
    tx_bwd = -np.exp(-1j * theta_r / L - g_imag / L)
    strides = [L ** (dim - 1 - d) for d in range(dim)]
    for i in range(N):
        H[i, i] = W * eps[i]
        rem = i
        coords = []
        for s in strides:
            coords.append(rem // s)
            rem %= s
        for d in range(dim):
            c_plus = list(coords); c_plus[d] = (c_plus[d] + 1) % L
            c_minus = list(coords); c_minus[d] = (c_minus[d] - 1) % L
            jp = sum(c_plus[k] * strides[k] for k in range(dim))
            jm = sum(c_minus[k] * strides[k] for k in range(dim))
            if d == 0:
                H[i, jp] = tx_fwd
                H[i, jm] = tx_bwd
            else:
                H[i, jp] = -1.0
                H[i, jm] = -1.0
    return H

def measure_complex_angle(build_fn, n_mid=24, th0=0.4, d_th=0.25):
    sr0 = np.sort(svdvals(build_fn(th0, 0.0)))[:n_mid]
    sr1 = np.sort(svdvals(build_fn(th0 + d_th, 0.0)))[:n_mid]
    si0 = np.sort(svdvals(build_fn(0.0, th0)))[:n_mid]
    si1 = np.sort(svdvals(build_fn(0.0, th0 + d_th)))[:n_mid]
    cr = np.median(np.abs(sr1 - sr0)) / d_th
    ci = np.median(np.abs(si1 - si0)) / d_th
    return float(np.degrees(np.arctan2(ci, cr + 1e-15))), float(cr), float(ci)

W_3d = [8.0, 12.0, 15.0, 16.5, 18.0, 22.0, 28.0]
L_even = [(4, 12), (6, 8), (8, 4)]
fss_3d = {str(L): {} for L, _ in L_even}

for L, n_seeds in L_even:
    N = L ** 3
    n_mid = min(24, N // 4)
    for W in W_3d:
        angs = []
        for s in range(n_seeds):
            r_loc = np.random.default_rng(9300 + L * 100 + s)
            eps = r_loc.uniform(-0.5, 0.5, size=N)
            ang, _, _ = measure_complex_angle(lambda tr, gi: build_anderson_nd_complex(L, 3, W, tr, gi, eps), n_mid=n_mid)
            angs.append(ang)
        fss_3d[str(L)][str(W)] = {
            "mean": float(np.mean(angs)),
            "se": float(np.std(angs, ddof=1) / np.sqrt(n_seeds)),
        }

print(f"  {'W':>5s} | {'L=4 Phi(deg)':>15s} | {'L=6 Phi(deg)':>15s} | {'L=8 Phi(deg)':>15s} | {'Delta(8-4)':>11s}")
for W in W_3d:
    d4, d6, d8 = fss_3d["4"][str(W)], fss_3d["6"][str(W)], fss_3d["8"][str(W)]
    print(f"  {W:5.1f} | {d4['mean']:6.2f} ± {d4['se']:4.2f} | {d6['mean']:6.2f} ± {d6['se']:4.2f} | {d8['mean']:6.2f} ± {d8['se']:4.2f} | {d8['mean']-d4['mean']:+10.2f}°")

# 4D Anderson L=4 (N=256) complex mobility angle sweep across W_c ~ 34.3
W_4d = [16.0, 26.0, 34.3, 44.0, 56.0]
res_4d = []
print("  [93.1B] 4D Anderson (L=4, N=256, 5 seeds) Complex Mobility Angle:")
for W in W_4d:
    angs = []
    for s in range(5):
        r_loc = np.random.default_rng(9340 + s)
        eps = r_loc.uniform(-0.5, 0.5, size=256)
        ang, _, _ = measure_complex_angle(lambda tr, gi: build_anderson_nd_complex(4, 4, W, tr, gi, eps), n_mid=24)
        angs.append(ang)
    m, se = float(np.mean(angs)), float(np.std(angs, ddof=1) / np.sqrt(5))
    res_4d.append({"W": W, "mean": m, "se": se})
    print(f"    4D W={W:4.1f} -> Phi = {m:6.2f}° ± {se:4.2f}°")

results["93_1_anderson_even_fss"] = {"3D_even": fss_3d, "4D_L4": res_4d}
print(f"  [93.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 93.2: 4D SU(3) BETA-SWEEP ACROSS beta_c = 5.70 (4x6^3, 4 configs/beta)
# Track Polyakov |P|, heat-kernel d_eff_sp & aniso, AND Complex Angle Phi!
# =========================================================================
print("\n[93.2] 4D SU(3) Beta-Sweep Across Deconfinement beta_c=5.70 (4x6^3, 4 configs/beta)")
t2 = time.time()

def project_su3(M):
    c0 = M[..., 0]
    c0 = c0 / np.linalg.norm(c0, axis=-1, keepdims=True)
    c1 = M[..., 1] - np.sum(np.conj(c0) * M[..., 1], axis=-1, keepdims=True) * c0
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = np.cross(np.conj(c0), np.conj(c1))
    return np.stack([c0, c1, c2], axis=-1)

def su3_random_updates(shape, eps, r):
    H = r.standard_normal(shape + (3, 3)) + 1j * r.standard_normal(shape + (3, 3))
    H = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    tr = np.trace(H, axis1=-2, axis2=-1) / 3.0
    H -= tr[..., None, None] * np.eye(3)
    I = np.broadcast_to(np.eye(3, dtype=np.complex128), shape + (3, 3))
    return project_su3(I + 1j * eps * H)

def thermalize_su3(Nt, Ns, beta, n_sweeps=16, start="auto", seed=55):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns)
    if start == "hot" or (start == "auto" and beta < 5.7):
        U = su3_random_updates((4,) + shape, eps=1.5, r=r)
    else:
        U = np.zeros((4,) + shape + (3, 3), dtype=np.complex128)
        U[..., :, :] = np.eye(3, dtype=np.complex128)
    coords = np.indices(shape)
    parity = (coords[0] + coords[1] + coords[2] + coords[3]) % 2

    def staple(mu):
        st = np.zeros(shape + (3, 3), dtype=np.complex128)
        for nu in range(4):
            if nu == mu:
                continue
            U_nu_xpmu = np.roll(U[nu], -1, axis=mu)
            U_mu_xpnu = np.roll(U[mu], -1, axis=nu)
            st += U_nu_xpmu @ np.conj(np.swapaxes(U_mu_xpnu, -1, -2)) @ np.conj(np.swapaxes(U[nu], -1, -2))
            U_nu_m = np.roll(U[nu], 1, axis=nu)
            U_nu_pm = np.roll(U_nu_m, -1, axis=mu)
            U_mu_m = np.roll(U[mu], 1, axis=nu)
            st += np.conj(np.swapaxes(U_nu_pm, -1, -2)) @ np.conj(np.swapaxes(U_mu_m, -1, -2)) @ U_nu_m
        return st

    eps = 0.25 if beta >= 5.7 else 0.45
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
    P = U[0, 0].copy()
    for t in range(1, Nt):
        P = P @ U[0, t]
    poly = float(np.abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))
    return U, poly

def build_cov_laplacian_3d(U_links_3d, dims, theta_r=0.0, g_imag=0.0):
    d0, d1, d2 = dims
    V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    fac_fwd = np.exp(1j * theta_r / d0 + g_imag / d0)
    fac_bwd = np.exp(-1j * theta_r / d0 - g_imag / d0)
    for a in range(d0):
        for b in range(d1):
            for c in range(d2):
                i = idx(a, b, c)
                L_mat[3*i:3*i+3, 3*i:3*i+3] = 6.0 * I3
                for dir_k, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a + da, b + db, c + dc)
                    U_ij = U_links_3d[dir_k][a, b, c]
                    if dir_k == 0:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= fac_fwd * U_ij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= fac_bwd * U_ij.conj().T
                    else:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= U_ij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= U_ij.conj().T
    return L_mat

def heat_kernel_dim(evals, t_eval=4.0):
    ev = np.maximum(np.asarray(evals), 0.0)
    w = np.exp(-ev * t_eval)
    return float(ev[0]), float(2.0 * t_eval * np.sum(ev * w) / (np.sum(w) + 1e-30))

beta_sweep_cfg = [
    ("5.40 (hot)",  5.40, "hot"),
    ("5.60 (hot)",  5.60, "hot"),
    ("5.70 (hot)",  5.70, "hot"),
    ("5.70 (cold)", 5.70, "cold"),
    ("5.85 (cold)", 5.85, "cold"),
    ("6.10 (cold)", 6.10, "cold"),
]
ym_sweep = []
print(f"  {'Beta (start)':>12s} | {'|P|':>6s} | {'d_sp':>6s} | {'d_aniso':>8s} | {'Phi_sp':>7s} | {'Phi_tm':>7s} | {'Phi(tm-sp)':>10s}")
for lbl, beta, st in beta_sweep_cfg:
    ps, dsp, dan, phis, phit = [], [], [], [], []
    for c in range(3):
        U, poly = thermalize_su3(4, 6, beta, n_sweeps=16, start=st, seed=9320 + c * 19 + int(beta * 100))
        sp_links = [U[1, 0], U[2, 0], U[3, 0]]
        tm_links = [U[0, :, :, :, 0], U[1, :, :, :, 0], U[2, :, :, :, 0]]
        _, d_s = heat_kernel_dim(eigvalsh(build_cov_laplacian_3d(sp_links, (6, 6, 6))), 4.0)
        _, d_t = heat_kernel_dim(eigvalsh(build_cov_laplacian_3d(tm_links, (4, 6, 6))), 4.0)
        a_s, _, _ = measure_complex_angle(lambda tr, gi: build_cov_laplacian_3d(sp_links, (6, 6, 6), tr, gi), n_mid=24)
        a_t, _, _ = measure_complex_angle(lambda tr, gi: build_cov_laplacian_3d(tm_links, (4, 6, 6), tr, gi), n_mid=24)
        ps.append(poly); dsp.append(d_s); dan.append(d_s - d_t); phis.append(a_s); phit.append(a_t)
    row = {
        "label": lbl, "beta": beta, "start": st,
        "poly": float(np.mean(ps)),
        "d_sp": float(np.mean(dsp)), "d_aniso": float(np.mean(dan)),
        "phi_sp": float(np.mean(phis)), "phi_tm": float(np.mean(phit)),
        "phi_aniso": float(np.mean(phit) - np.mean(phis)),
    }
    ym_sweep.append(row)
    print(f"  {lbl:>12s} | {row['poly']:6.3f} | {row['d_sp']:6.2f} | {row['d_aniso']:+8.3f} | {row['phi_sp']:6.2f}° | {row['phi_tm']:6.2f}° | {row['phi_aniso']:+9.2f}°")

results["93_2_su3_beta_sweep"] = ym_sweep
print(f"  [93.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 93.3: COMPLEXIFIED BOUNDARY TWIST IN 2D SPIN GLASS (L=12) & 2D QUANTUM CHAOS
# Does the Complex Mobility Angle Phi detect Spin-Glass frustration and
# Quantum Chaos transitions too?
# =========================================================================
print("\n[93.3] Complexified Boundary Twist in 2D Spin Glass (L=12) & 2D Quantum Chaos (12x12)")
t3 = time.time()

def build_sg_2d_complex(L, J_x, J_y, theta_r, g_imag):
    N = L * L
    M = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx = np.exp(1j * theta_r / L + g_imag / L)
    bx = np.exp(-1j * theta_r / L - g_imag / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y)
            M[i, i] = 4.0
            jx = J_x[x, y]
            jy = J_y[x, y]
            j_right = idx(x + 1, y)
            j_up = idx(x, y + 1)
            M[i, j_right] -= fx * jx
            M[j_right, i] -= bx * jx
            M[i, j_up] -= jy
            M[j_up, i] -= jy
    return M

sg_complex = []
print("  [93.3A] 2D Spin Glass (L=12, 6 seeds) Complex Mobility Angle vs Frustration p_neg:")
for p_neg in [0.0, 0.05, 0.109, 0.25, 0.50]:
    angs, ims = [], []
    for s in range(6):
        r_loc = np.random.default_rng(9330 + s)
        Jx = np.where(r_loc.random((12, 12)) < p_neg, -1.0, 1.0)
        Jy = np.where(r_loc.random((12, 12)) < p_neg, -1.0, 1.0)
        ang, _, _ = measure_complex_angle(lambda tr, gi: build_sg_2d_complex(12, Jx, Jy, tr, gi), n_mid=24)
        ev = eigvals(build_sg_2d_complex(12, Jx, Jy, 0.0, 1.5))
        ord_ir = np.argsort(ev.real)[:24]
        angs.append(ang)
        ims.append(float(np.mean(np.abs(ev.imag[ord_ir]))))
    row = {"p_neg": p_neg, "phi_deg": float(np.mean(angs)), "phi_se": float(np.std(angs, ddof=1)/np.sqrt(6)), "im_g15": float(np.mean(ims))}
    sg_complex.append(row)
    print(f"    p_neg={p_neg:5.3f} | Phi = {row['phi_deg']:6.2f}° ± {row['phi_se']:4.2f}° | <|Im E|>(g=1.5) = {row['im_g15']:.5f}")

# 93.3B: 2D Quantum Chaos (2D tight-binding with smooth anharmonic chaotic potential + disorder W)
# Compare Integrable (zero-disorder/separable) vs Chaotic/GOE (Bunimovich-like potential, W=1) vs Localized (W=12)
def build_qchaos_2d_complex(L, V_pot, theta_r, g_imag):
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx = -np.exp(1j * theta_r / L + g_imag / L)
    bx = -np.exp(-1j * theta_r / L - g_imag / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y)
            H[i, i] = V_pot[x, y]
            H[i, idx(x + 1, y)] = fx
            H[i, idx(x - 1, y)] = bx
            H[i, idx(x, y + 1)] = -1.0
            H[i, idx(x, y - 1)] = -1.0
    return H

qc_complex = []
print("  [93.3B] 2D Quantum Chaos (12x12, 6 seeds) Complex Mobility Angle:")
xs, ys = np.meshgrid(np.linspace(0, 2*np.pi, 12, endpoint=False), np.linspace(0, 2*np.pi, 12, endpoint=False), indexing='ij')
V_chaos_base = 1.2 * np.cos(xs) * np.cos(2 * ys) + 0.9 * np.sin(2 * xs + ys)
for lbl, W_dis, use_chaos in [
    ("Integrable (separable, W=0.2)", 0.2, False),
    ("Chaotic/GOE (non-sep, W=1.5)", 1.5, True),
    ("Intermediate (W=5.0)", 5.0, True),
    ("Localized (W=14.0)", 14.0, True),
]:
    angs, ims = [], []
    for s in range(6):
        r_loc = np.random.default_rng(9360 + s)
        V = (V_chaos_base if use_chaos else 1.2 * np.cos(xs)) + r_loc.uniform(-W_dis/2, W_dis/2, size=(12, 12))
        ang, _, _ = measure_complex_angle(lambda tr, gi: build_qchaos_2d_complex(12, V, tr, gi), n_mid=24)
        ev = eigvals(build_qchaos_2d_complex(12, V, 0.0, 1.5))
        m_mid = np.abs(ev.real) < np.percentile(np.abs(ev.real), 50)
        angs.append(ang)
        ims.append(float(np.mean(np.abs(ev.imag[m_mid]))))
    row = {"regime": lbl, "phi_deg": float(np.mean(angs)), "im_g15": float(np.mean(ims))}
    qc_complex.append(row)
    print(f"    {lbl:30s} | Phi = {row['phi_deg']:6.2f}° | <|Im E|>(g=1.5) = {row['im_g15']:.5f}")

results["93_3_complex_sg_and_qchaos"] = {"spin_glass_2d": sg_complex, "quantum_chaos_2d": qc_complex}
print(f"  [93.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 93.4: GL(1) vs GL(2) vs GL(3) vs SHUFFLED NULL OFF-CRITICAL WEIL COMMUTATOR
# Test whether the exact 0.50x ratio in Pass 92.3 is purely E[c_p^2] or
# carries an automorphic prime-correlation signature!
# =========================================================================
print("\n[93.4] Off-Critical Weil Non-Normality: GL(1), GL(2), GL(3) & Shuffled Null (sigma=0.15)")
t4 = time.time()

def primes_up_to(n):
    sieve = np.ones(n + 1, dtype=bool); sieve[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]: sieve[i*i::i] = False
    return np.where(sieve)[0]

PRIMES = primes_up_to(120)
A_P_11A1 = {
    2: -2, 3: -1, 5: 1, 7: -2, 11: 1, 13: 4, 17: -2, 19: 0, 23: -1, 29: 0,
    31: 7, 37: 3, 41: -8, 43: -6, 47: 8, 53: -6, 59: 5, 61: 12, 67: -7,
    71: -3, 73: 4, 79: -10, 83: -6, 89: 15, 97: -7, 101: 2, 103: -16, 107: 18, 109: 10, 113: 9
}

def weil_commutator_from_cp(cp_map, M=48, L=4.5, P_cut=90, sigma=0.15):
    omegas = (np.arange(M) - M // 2) * (2.0 * np.pi / L)
    dw = omegas[:, None] - omegas[None, :]
    mw = 0.5 * (omegas[:, None] + omegas[None, :])
    Q = np.zeros((M, M), dtype=np.complex128)
    ps = PRIMES[PRIMES <= P_cut]
    for p in ps:
        lp = np.log(p)
        cp = cp_map[int(p)]
        m = 1
        while m * lp <= L:
            x = m * lp
            w_fwd = lp * cp * (p ** (-m * (0.5 + sigma))) * (1.0 - x / L)
            w_bwd = lp * cp * (p ** (-m * (0.5 - sigma))) * (1.0 - x / L)
            sinc_m = np.sinc(dw * (L - x) / (2.0 * np.pi))
            Q += w_fwd * np.exp(1j * mw * x) * sinc_m + w_bwd * np.exp(-1j * mw * x) * sinc_m
            m += 1
    comm = Q @ Q.conj().T - Q.conj().T @ Q
    nn = float(np.linalg.norm(comm, 'fro') / (np.sum(np.abs(Q) ** 2) + 1e-15))
    ev = eigvals(Q)
    im_re = float(np.mean(np.abs(ev.imag)) / (np.mean(np.abs(ev.real)) + 1e-15))
    return nn, im_re

ps_act = [int(p) for p in PRIMES if p <= 90]
cp_gl1 = {p: 1.0 for p in ps_act}
cp_gl2 = {p: A_P_11A1[p] / np.sqrt(p) for p in ps_act}
cp_gl3 = {p: (A_P_11A1[p] / np.sqrt(p)) ** 2 - 1.0 for p in ps_act}  # Sym^2(11a1)

# Shuffled GL(2) null (exact same set of c_p values, randomly permuted across primes!)
r_sh = np.random.default_rng(9344)
vals_gl2 = [cp_gl2[p] for p in ps_act]
sh_nns, sh_ims = [], []
for _ in range(20):
    perm = r_sh.permutation(vals_gl2)
    nn_s, im_s = weil_commutator_from_cp({p: float(v) for p, v in zip(ps_act, perm)})
    sh_nns.append(nn_s); sh_ims.append(im_s)

weil_93_4 = {}
for lbl, cmap in [("GL(1) Riemann", cp_gl1), ("GL(2) 11a1", cp_gl2), ("GL(3) Sym^2(11a1)", cp_gl3)]:
    nn, im = weil_commutator_from_cp(cmap)
    weil_93_4[lbl] = {"non_norm": nn, "im_re": im, "mean_cp": float(np.mean(list(cmap.values())))}
    print(f"  {lbl:20s} | non_norm={nn:.5f} | Im/Re={im:.5f} | <c_p>={weil_93_4[lbl]['mean_cp']:+.3f}")
weil_93_4["GL(2) Shuffled (20x)"] = {"non_norm_mean": float(np.mean(sh_nns)), "non_norm_sd": float(np.std(sh_nns)), "im_re_mean": float(np.mean(sh_ims))}
print(f"  {'GL(2) Shuffled (20x)':20s} | non_norm={np.mean(sh_nns):.5f} ± {np.std(sh_nns):.5f} | Im/Re={np.mean(sh_ims):.5f}")

results["93_4_weil_gl123_null"] = weil_93_4
print(f"  [93.4 done in {time.time() - t4:.2f}s]")


# =========================================================================
# 93.5: CAUSAL TIME-LAG TEST OF NON-NORMAL SCHUR SHEAR T IN 3D NS (24^3)
# Does local non-normal shear T(t) LEAD future enstrophy growth dΩ²(t+Δt)
# more strongly than it lags past growth dΩ²(t-Δt)? (Time-asymmetric arrow!)
# =========================================================================
print("\n[93.5] Causal Time-Lag Test: Does Non-Normal Shear T(t) Lead Enstrophy Growth in 3D NS?")
t5 = time.time()

def run_ns3d_snapshots(N=24, dt=0.04, nu=0.008, seed=935):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')
    k_vec = np.stack([kx, ky, kz], axis=0)
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) <= N/3) & (np.abs(ky) <= N/3) & (np.abs(kz) <= N/3)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    u_hat = np.zeros((3, N, N, N), dtype=np.complex128)
    for c in range(3):
        u_hat[c] = np.fft.fftn(r.standard_normal((N, N, N))) * amp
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

    def grad3(uh):
        A = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j in range(3):
                A[i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i]).real
        return A

    visc = np.exp(-nu * k2 * dt)
    vh = np.exp(-nu * k2 * dt * 0.5)
    snaps = {}
    for step in range(41):
        if step in (25, 30, 35):
            snaps[step] = grad3(u_hat)
        k1r = rhs(u_hat)
        um = (u_hat + 0.5 * dt * k1r) * vh
        k2r = rhs(um)
        u_hat = u_hat * visc + dt * k2r * vh
    return snaps

snaps = run_ns3d_snapshots()
# Measure enstrophy at t_past (25), t_now (30), t_fut (35) and Schur shear T at t_now (30)
def enst_field(A):
    O = 0.5 * (A - np.swapaxes(A, 0, 1))
    return np.sum(O**2, axis=(0, 1)).ravel()

E_past = enst_field(snaps[25])
E_now  = enst_field(snaps[30])
E_fut  = enst_field(snaps[35])
dE_past = E_now - E_past   # growth BEFORE t=30
dE_fut  = E_fut - E_now    # growth AFTER  t=30

flat_now = snaps[30].reshape(3, 3, -1)
r_s = np.random.default_rng(9355)
pick = r_s.choice(flat_now.shape[2], size=2500, replace=False)
T_norm2, T_frac, D_norm2 = [], [], []
for p in pick:
    A = flat_now[:, :, p]
    n2 = np.sum(A * A) + 1e-15
    R, _ = schur(A, output='real')
    D = np.zeros_like(R)
    i = 0
    while i < 3:
        if i + 1 < 3 and abs(R[i+1, i]) > 1e-12:
            D[i:i+2, i:i+2] = R[i:i+2, i:i+2]; i += 2
        else:
            D[i, i] = R[i, i]; i += 1
    T = R - D
    T_norm2.append(np.sum(T * T))
    T_frac.append(np.sum(T * T) / n2)
    D_norm2.append(np.sum(D * D))

T_norm2, T_frac, D_norm2 = np.array(T_norm2), np.array(T_frac), np.array(D_norm2)
c_T_fut  = float(np.corrcoef(T_frac, dE_fut[pick])[0, 1])
c_T_past = float(np.corrcoef(T_frac, dE_past[pick])[0, 1])
c_Tn_fut  = float(np.corrcoef(T_norm2, dE_fut[pick])[0, 1])
c_Tn_past = float(np.corrcoef(T_norm2, dE_past[pick])[0, 1])
print(f"  ShearFrac T(t)/||A||^2 vs FUTURE dE(t+5) = {c_T_fut:+.4f}  | vs PAST dE(t-5) = {c_T_past:+.4f}  | Asymmetry = {c_T_fut - c_T_past:+.4f}")
print(f"  ShearNorm ||T(t)||^2   vs FUTURE dE(t+5) = {c_Tn_fut:+.4f} | vs PAST dE(t-5) = {c_Tn_past:+.4f} | Asymmetry = {c_Tn_fut - c_Tn_past:+.4f}")

results["93_5_causal_shear_3d_ns"] = {
    "corr_Tfrac_future": c_T_fut, "corr_Tfrac_past": c_T_past, "asymmetry_Tfrac": c_T_fut - c_T_past,
    "corr_Tnorm2_future": c_Tn_fut, "corr_Tnorm2_past": c_Tn_past, "asymmetry_Tnorm2": c_Tn_fut - c_Tn_past,
}
print(f"  [93.5 done in {time.time() - t5:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass93_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 93 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
