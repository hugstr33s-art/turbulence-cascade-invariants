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
from scipy.linalg import eig, eigvalsh

t_start = time.time()
results = {}

print("=" * 78)
print("PASS 95 (HIGHBEAMS): BIORTHOGONAL PETERMANN ATLAS (CLASS I vs CLASS II),")
print("  SU(3) HYSTERESIS + IPR MECHANISM, AND 3D/4D SUB-COMMUTATOR DECOMPOSITION")
print("=" * 78)

def petermann_and_ipr(M, idx_selector=None):
    w, vl, vr = eig(M, left=True, right=True)
    vl = vl / (np.linalg.norm(vl, axis=0, keepdims=True) + 1e-15)
    vr = vr / (np.linalg.norm(vr, axis=0, keepdims=True) + 1e-15)
    overlaps = np.abs(np.sum(np.conj(vl) * vr, axis=0))
    K = 1.0 / np.maximum(overlaps ** 2, 1e-12)
    # Right-eigenvector IPR * N (delocalized plane wave ~ 1, single-site localized ~ N)
    N = M.shape[0]
    ipr_norm = N * np.sum(np.abs(vr) ** 4, axis=0)
    if idx_selector is not None:
        sel = idx_selector(w)
        K = K[sel]
        ipr_norm = ipr_norm[sel]
        w_sel = np.sort(w.real[sel])
        mean_spacing = float(np.mean(np.diff(w_sel))) if len(w_sel) > 1 else 0.0
    else:
        mean_spacing = 0.0
    return float(np.median(K)), float(np.percentile(K, 90)), float(np.median(ipr_norm)), mean_spacing


# =========================================================================
# 95.1: BIORTHOGONAL PETERMANN ATLAS — 2D SPIN GLASS & 2D QUANTUM CHAOS
# Which side of the Class I (Anderson rigid) vs Class II (SU(3) EP-crowded)
# divide do frustration and quantum chaos fall on?
# =========================================================================
print("\n[95.1] Petermann Inversion Atlas: 2D Spin Glass (L=12) & 2D Quantum Chaos (12x12) at g=1.5")
t1 = time.time()

def build_sg_2d(L, Jx, Jy, g_imag=1.5):
    N = L * L
    M = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx, bx = np.exp(g_imag / L), np.exp(-g_imag / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y); M[i, i] = 4.0
            jr, ju = idx(x + 1, y), idx(x, y + 1)
            M[i, jr] -= fx * Jx[x, y]; M[jr, i] -= bx * Jx[x, y]
            M[i, ju] -= Jy[x, y];      M[ju, i] -= Jy[x, y]
    return M

sg_atlas = []
print("  [95.1A] 2D Spin Glass (L=12, 6 seeds, lowest 24 IR modes, g=1.5):")
for p_neg in [0.0, 0.05, 0.109, 0.25, 0.50]:
    km_l, kp_l, ipr_l, sp_l = [], [], [], []
    for s in range(6):
        r = np.random.default_rng(9510 + s)
        Jx = np.where(r.random((12, 12)) < p_neg, -1.0, 1.0)
        Jy = np.where(r.random((12, 12)) < p_neg, -1.0, 1.0)
        M = build_sg_2d(12, Jx, Jy, g_imag=1.5)
        km, kp, ipr, sp = petermann_and_ipr(M, idx_selector=lambda w: np.argsort(w.real)[:24])
        km_l.append(km); kp_l.append(kp); ipr_l.append(ipr); sp_l.append(sp)
    row = {"p_neg": p_neg, "K_med": float(np.mean(km_l)), "K_p90": float(np.mean(kp_l)),
           "N_IPR_med": float(np.mean(ipr_l)), "mean_dE": float(np.mean(sp_l))}
    sg_atlas.append(row)
    print(f"    p_neg={p_neg:5.3f} | K_med={row['K_med']:7.2f} | K_p90={row['K_p90']:8.2f} | N*IPR={row['N_IPR_med']:6.2f} | <dE>={row['mean_dE']:.4f}")

# 95.1B: 2D Quantum Chaos (12x12, 6 seeds, middle 50% band, g=1.5)
def build_qchaos_2d(L, V, g_imag=1.5):
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx, bx = -np.exp(g_imag / L), -np.exp(-g_imag / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y); H[i, i] = V[x, y]
            H[i, idx(x + 1, y)] = fx; H[i, idx(x - 1, y)] = bx
            H[i, idx(x, y + 1)] = -1.0; H[i, idx(x, y - 1)] = -1.0
    return H

xs, ys = np.meshgrid(np.linspace(0, 2*np.pi, 12, endpoint=False), np.linspace(0, 2*np.pi, 12, endpoint=False), indexing='ij')
V_chaos = 1.2 * np.cos(xs) * np.cos(2 * ys) + 0.9 * np.sin(2 * xs + ys)
qc_atlas = []
print("  [95.1B] 2D Quantum Chaos (12x12, 6 seeds, middle 50% band, g=1.5):")
for lbl, W_d, use_c in [
    ("Integrable (sep, W=0.2)", 0.2, False),
    ("Chaotic/GOE (W=1.5)", 1.5, True),
    ("Intermediate (W=5.0)", 5.0, True),
    ("Localized (W=14.0)", 14.0, True),
]:
    km_l, kp_l, ipr_l = [], [], []
    for s in range(6):
        r = np.random.default_rng(9520 + s)
        V = (V_chaos if use_c else 1.2 * np.cos(xs)) + r.uniform(-W_d/2, W_d/2, size=(12, 12))
        H = build_qchaos_2d(12, V, g_imag=1.5)
        km, kp, ipr, _ = petermann_and_ipr(H, idx_selector=lambda w: np.abs(w.real) < np.percentile(np.abs(w.real), 50))
        km_l.append(km); kp_l.append(kp); ipr_l.append(ipr)
    row = {"regime": lbl, "K_med": float(np.mean(km_l)), "K_p90": float(np.mean(kp_l)), "N_IPR_med": float(np.mean(ipr_l))}
    qc_atlas.append(row)
    print(f"    {lbl:24s} | K_med={row['K_med']:7.2f} | K_p90={row['K_p90']:8.2f} | N*IPR={row['N_IPR_med']:6.2f}")

results["95_1_petermann_atlas"] = {"spin_glass_2d": sg_atlas, "quantum_chaos_2d": qc_atlas}
print(f"  [95.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 95.2 & 95.3: 4D SU(3) PETERMANN HYSTERESIS ACROSS beta_c=5.70 + MECHANISM
# Measure K_med, K_p90, Delta ln(K) = ln(K_tm) - ln(K_sp), N*IPR & <dE>
# across 5.40(hot), 5.70(hot), 5.70(cold), 6.10(cold) on 4x6^3 + 6^4 nulls!
# =========================================================================
print("\n[95.2 & 95.3] 4D SU(3) Petermann Hysteresis (beta_c=5.70) & IPR/Level-Crowding Mechanism (4 configs/branch)")
t2 = time.time()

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

def thermalize_su3(Nt, Ns, beta, n_sweeps=16, start="hot", seed=55):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns)
    U = su3_rand((4,) + shape, 1.5, r) if start == "hot" else np.broadcast_to(np.eye(3, dtype=np.complex128), (4,) + shape + (3, 3)).copy()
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
    P = U[0, 0].copy()
    for t in range(1, Nt): P = P @ U[0, t]
    poly = float(np.abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))
    return U, poly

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

ym_specs = [
    ("4x6^3 5.40 (hot)",  4, 6, 5.40, "hot"),
    ("4x6^3 5.70 (hot)",  4, 6, 5.70, "hot"),
    ("4x6^3 5.70 (cold)", 4, 6, 5.70, "cold"),
    ("4x6^3 6.10 (cold)", 4, 6, 6.10, "cold"),
    ("6^4   5.40 (null)", 6, 6, 5.40, "hot"),
    ("6^4   6.10 (null)", 6, 6, 6.10, "cold"),
]
ym_pet_rows = []
print(f"  {'Ensemble':>18s} | {'|P|':>5s} | {'K_sp_med':>8s} | {'K_sp_p90':>8s} | {'K_tm_med':>8s} | {'dlnK(tm-sp)':>11s} | {'N*IPR_sp':>8s} | {'<dE>_sp':>7s}")
for lbl, Nt, Ns, beta, st in ym_specs:
    ps, ksm, ksp, ktm, dlnk, iprs, des = [], [], [], [], [], [], []
    n_c = 3
    for c in range(n_c):
        U, poly = thermalize_su3(Nt, Ns, beta, n_sweeps=16, start=st, seed=9550 + c * 29 + Nt * 7 + int(beta * 100))
        Ls = build_cov_lap([U[1, 0], U[2, 0], U[3, 0]], (Ns, Ns, Ns), g_imag=1.5)
        Lt = build_cov_lap([U[0, :, :, :, 0], U[1, :, :, :, 0], U[2, :, :, :, 0]], (Nt, Ns, Ns), g_imag=1.5)
        sm, sp, sipr, sde = petermann_and_ipr(Ls, idx_selector=lambda w: np.argsort(w.real)[:24])
        tm, tp, _, _ = petermann_and_ipr(Lt, idx_selector=lambda w: np.argsort(w.real)[:24])
        ps.append(poly); ksm.append(sm); ksp.append(sp); ktm.append(tm)
        dlnk.append(np.log(tm / (sm + 1e-12))); iprs.append(sipr); des.append(sde)
    row = {
        "name": lbl, "poly": float(np.mean(ps)),
        "K_sp_med": float(np.mean(ksm)), "K_sp_p90": float(np.mean(ksp)),
        "K_tm_med": float(np.mean(ktm)), "dlnK": float(np.mean(dlnk)),
        "N_IPR_sp": float(np.mean(iprs)), "mean_dE_sp": float(np.mean(des)),
    }
    ym_pet_rows.append(row)
    print(f"  {lbl:>18s} | {row['poly']:5.3f} | {row['K_sp_med']:8.2f} | {row['K_sp_p90']:8.2f} | {row['K_tm_med']:8.2f} | {row['dlnK']:+11.3f} | {row['N_IPR_sp']:8.2f} | {row['mean_dE_sp']:7.4f}")

results["95_2_su3_petermann_hysteresis_and_mechanism"] = ym_pet_rows
print(f"  [95.2 & 95.3 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 95.4: 3D (32^3) & 4D (10^4) TURBULENCE CROSS-SCALE SUB-COMMUTATORS
# Decompose [A_L, A_S] into:
#   [S_L, S_S] (strain-strain eigenframe alignment)
#   [O_L, O_S] (vorticity-vorticity alignment)
#   [S_L, O_S] (large-scale strain vs small-scale vorticity alignment!)
#   [O_L, S_S] (large-scale vorticity vs small-scale strain alignment)
# =========================================================================
print("\n[95.4] Cross-Scale Sub-Commutator Anatomy in 3D (32^3) & 4D (10^4) Navier-Stokes vs Phase-Null")
t4 = time.time()

def evolve_ns_nd_uhat(N, dim, n_steps, dt, nu, seed):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    grids = np.meshgrid(*([k1] * dim), indexing='ij')
    k_vec = np.stack(grids, axis=0)
    k2 = np.sum(k_vec**2, axis=0); kmag = np.sqrt(k2)
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = np.ones((N,) * dim, dtype=bool)
    for d in range(dim): dealias &= (np.abs(k_vec[d]) <= N / 3.0)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    axes = tuple(range(1, dim + 1))
    u_hat = np.zeros((dim,) + (N,) * dim, dtype=np.complex128)
    for c in range(dim): u_hat[c] = np.fft.fftn(r.standard_normal((N,) * dim)) * amp
    ku = np.sum(k_vec * u_hat, axis=0)
    for c in range(dim): u_hat[c] -= k_vec[c] * ku / k2_safe
    up = np.fft.ifftn(u_hat, axes=axes).real
    u_hat /= (np.sqrt(np.mean(np.sum(up**2, axis=0))) + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias
        up = np.fft.ifftn(uh_d, axes=axes).real
        adv = np.zeros_like(up)
        for i in range(dim):
            for j in range(dim):
                adv[i] += up[j] * np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
        ah = np.fft.fftn(adv, axes=axes) * dealias
        ka = np.sum(k_vec * ah, axis=0)
        for c in range(dim): ah[c] -= k_vec[c] * ka / k2_safe
        return -ah

    visc = np.exp(-nu * k2 * dt); vh = np.exp(-nu * k2 * dt * 0.5)
    for _ in range(n_steps):
        k1r = rhs(u_hat); um = (u_hat + 0.5 * dt * k1r) * vh; k2r = rhs(um)
        u_hat = u_hat * visc + dt * k2r * vh

    u_null = np.zeros_like(u_hat)
    for c in range(dim):
        ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(N,) * dim))
        u_null[c] = np.fft.fftn(np.fft.ifftn(u_hat[c] * ph).real)
    kn = np.sum(k_vec * u_null, axis=0)
    for c in range(dim): u_null[c] -= k_vec[c] * kn / k2_safe
    return u_hat, u_null, k_vec, kmag

def sub_commutators(uh, k_vec, kmag, dim, b1, b2):
    def get_band(lo, hi):
        m = (kmag >= lo) & (kmag < hi)
        A = np.zeros((dim, dim) + kmag.shape)
        for i in range(dim):
            for j in range(dim):
                A[i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i] * m).real
        return A.reshape(dim, dim, -1)
    AL, AS = get_band(*b1), get_band(*b2)
    SL, OL = 0.5 * (AL + np.swapaxes(AL, 0, 1)), 0.5 * (AL - np.swapaxes(AL, 0, 1))
    SS, OS = 0.5 * (AS + np.swapaxes(AS, 0, 1)), 0.5 * (AS - np.swapaxes(AS, 0, 1))

    def cnorm(X, Y):
        C = np.einsum('ijv,jkv->ikv', X, Y) - np.einsum('ijv,jkv->ikv', Y, X)
        return float(np.mean(np.sqrt(np.sum(C**2, axis=(0, 1))) / (np.sqrt(np.sum(X**2, axis=(0, 1)) * np.sum(Y**2, axis=(0, 1))) + 1e-15)))

    return {
        "A_L_A_S": cnorm(AL, AS),
        "S_L_S_S": cnorm(SL, SS),
        "O_L_O_S": cnorm(OL, OS),
        "S_L_O_S": cnorm(SL, OS),
        "O_L_S_S": cnorm(OL, SS),
    }

u3, u3n, kv3, km3 = evolve_ns_nd_uhat(32, 3, n_steps=35, dt=0.035, nu=0.005, seed=9543)
u4, u4n, kv4, km4 = evolve_ns_nd_uhat(10, 4, n_steps=25, dt=0.04, nu=0.015, seed=9544)

turb_comm = {}
for lbl, uh, uhn, kv, km, dim, b1, b2 in [
    ("3D NS 32^3 (2:1 oct)", u3, u3n, kv3, km3, 3, (1.5, 3.5), (3.5, 7.5)),
    ("4D NS 10^4 (2:1 oct)", u4, u4n, kv4, km4, 4, (1.0, 2.2), (2.2, 4.5)),
]:
    c_real = sub_commutators(uh, kv, km, dim, b1, b2)
    c_null = sub_commutators(uhn, kv, km, dim, b1, b2)
    pct = {k: round(100.0 * (c_real[k] - c_null[k]) / c_null[k], 2) for k in c_real}
    turb_comm[lbl] = {"NS": c_real, "Null": c_null, "pct_vs_null": pct}
    print(f"  {lbl}:")
    for k in ["A_L_A_S", "S_L_S_S", "O_L_O_S", "S_L_O_S", "O_L_S_S"]:
        print(f"    [{k:7s}] NS={c_real[k]:.4f} vs Null={c_null[k]:.4f} ({pct[k]:+6.2f}%)")

results["95_4_turbulence_sub_commutators"] = turb_comm
print(f"  [95.4 done in {time.time() - t4:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass95_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 95 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
