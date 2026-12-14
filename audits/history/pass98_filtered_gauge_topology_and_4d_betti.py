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
from scipy.linalg import eigh
from scipy.ndimage import label
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh

t_start = time.time()
results = {}

print("=" * 78)
print("PASS 98: UV-FILTERED SU(3) BETTI TOPOLOGY, 4D HYPERCUBICAL EULER chi_4,")
print("         2D SPIN-GLASS/QCHAOS TOPOLOGY & L=12 ANDERSON MULTIFRACTAL PEAK")
print("=" * 78)

# =========================================================================
# TOPOLOGY HELPERS (2D, 3D, AND EXACT 4D HYPERCUBICAL EULER CHARACTERISTIC!)
# =========================================================================
def betti_2d(mask):
    p = np.pad(mask.astype(bool), 1, mode='constant', constant_values=False)
    V = int(np.sum(p))
    E = int(np.sum(p[:-1, :] & p[1:, :]) + np.sum(p[:, :-1] & p[:, 1:]))
    F = int(np.sum(p[:-1, :-1] & p[1:, :-1] & p[:-1, 1:] & p[1:, 1:]))
    chi = V - E + F
    _, b0 = label(p)
    _, n_bg = label(~p, structure=np.ones((3, 3), dtype=int))
    b1 = max(0, int(n_bg) - 1)
    return {"b0": int(b0), "b1": int(b1), "chi": int(chi)}

def betti_3d(mask):
    p = np.pad(mask.astype(bool), 1, mode='constant', constant_values=False)
    V = int(np.sum(p))
    E = int(np.sum(p[:-1, :, :] & p[1:, :, :]) +
            np.sum(p[:, :-1, :] & p[:, 1:, :]) +
            np.sum(p[:, :, :-1] & p[:, :, 1:]))
    F = int(np.sum(p[:-1, :-1, :] & p[1:, :-1, :] & p[:-1, 1:, :] & p[1:, 1:, :]) +
            np.sum(p[:-1, :, :-1] & p[1:, :, :-1] & p[:-1, :, 1:] & p[1:, :, 1:]) +
            np.sum(p[:, :-1, :-1] & p[:, 1:, :-1] & p[:, :-1, 1:] & p[:, 1:, 1:]))
    C = int(np.sum(p[:-1, :-1, :-1] & p[1:, :-1, :-1] & p[:-1, 1:, :-1] & p[1:, 1:, :-1] &
                   p[:-1, :-1, 1:] & p[1:, :-1, 1:] & p[:-1, 1:, 1:] & p[1:, 1:, 1:]))
    chi = V - E + F - C
    _, b0 = label(p)
    _, n_bg = label(~p, structure=np.ones((3, 3, 3), dtype=int))
    b2 = max(0, int(n_bg) - 1)
    b1 = int(b0 + b2 - chi)
    return {"b0": int(b0), "b1": b1, "b2": b2, "chi": int(chi)}

def euler_4d_hypercubical(mask):
    # Exact 4D hypercubical Euler characteristic: chi_4 = V0 - E1 + F2 - C3 + H4
    # Plus exact 4D connected components b0 (8-connected in 4D)
    p = np.pad(mask.astype(bool), 1, mode='constant', constant_values=False)
    V0 = int(np.sum(p))
    # 4 edge orientations
    E1 = 0
    for ax in range(4):
        sl0 = [slice(None)] * 4; sl1 = [slice(None)] * 4
        sl0[ax] = slice(None, -1); sl1[ax] = slice(1, None)
        E1 += int(np.sum(p[tuple(sl0)] & p[tuple(sl1)]))
    # 6 2-face orientations
    F2 = 0
    for a in range(4):
        for b in range(a + 1, 4):
            m = np.ones(tuple(s - (1 if d in (a, b) else 0) for d, s in enumerate(p.shape)), dtype=bool)
            for da in (0, 1):
                for db in (0, 1):
                    sl = [slice(None)] * 4
                    sl[a] = slice(da, -1 + da if da == 0 else None)
                    sl[b] = slice(db, -1 + db if db == 0 else None)
                    m &= p[tuple(sl)]
            F2 += int(np.sum(m))
    # 4 3-cube orientations
    C3 = 0
    for skip in range(4):
        axes = [d for d in range(4) if d != skip]
        m = np.ones(tuple(s - (1 if d in axes else 0) for d, s in enumerate(p.shape)), dtype=bool)
        for d0 in (0, 1):
            for d1 in (0, 1):
                for d2 in (0, 1):
                    sl = [slice(None)] * 4
                    for ax, val in zip(axes, (d0, d1, d2)):
                        sl[ax] = slice(val, -1 + val if val == 0 else None)
                    m &= p[tuple(sl)]
        C3 += int(np.sum(m))
    # 1 4-hypercube orientation (2x2x2x2)
    m4 = np.ones(tuple(s - 1 for s in p.shape), dtype=bool)
    for d0 in (0, 1):
        for d1 in (0, 1):
            for d2 in (0, 1):
                for d3 in (0, 1):
                    m4 &= p[d0:(-1+d0 if d0==0 else None),
                            d1:(-1+d1 if d1==0 else None),
                            d2:(-1+d2 if d2==0 else None),
                            d3:(-1+d3 if d3==0 else None)]
    H4 = int(np.sum(m4))
    chi4 = V0 - E1 + F2 - C3 + H4
    _, b0 = label(p)  # 8-connected components in 4D
    return {"V0": V0, "H4": H4, "b0_4d": int(b0), "chi_4": int(chi4)}


# =========================================================================
# 98.1: UV-FILTERED 4D SU(3) BETTI TOPOLOGY (4x8^3, 4 configs)
#   (A) 4-step 3D Spatial APE Smearing -> Plaquette Action Density Betti
#   (B) Sparse Infrared Covariant-Laplacian Eigenmodes |psi_0(x)|^2 Betti
# =========================================================================
print("\n[98.1] UV-Filtered 4D SU(3) Betti Topology (4x8^3, 4 configs): APE Smearing & IR Eigenmodes")
t1 = time.time()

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

def thermalize_su3(Nt, Ns, beta, n_sweeps=15, start="hot", seed=55):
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
    return U

def ape_smear_3d(U3, n_steps=4, alpha=0.5):
    U = [u.copy() for u in U3]
    for _ in range(n_steps):
        U_new = []
        for i in range(3):
            st = np.zeros_like(U[i])
            for j in range(3):
                if j == i: continue
                st += U[j] @ np.roll(U[i], -1, axis=j) @ np.conj(np.swapaxes(np.roll(U[j], -1, axis=i), -1, -2))
                ujm = np.roll(U[j], 1, axis=j)
                st += np.conj(np.swapaxes(ujm, -1, -2)) @ np.roll(U[i], 1, axis=j) @ np.roll(ujm, -1, axis=i)
            U_new.append(project_su3((1.0 - alpha) * U[i] + (alpha / 4.0) * st))
        U = U_new
    return U

def plaq_density_3d(U3):
    s = np.zeros(U3[0].shape[:3], dtype=np.float64)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        pl = U3[i] @ np.roll(U3[j], -1, axis=i) @ np.conj(np.swapaxes(np.roll(U3[i], -1, axis=j), -1, -2)) @ np.conj(np.swapaxes(U3[j], -1, -2))
        s += 1.0 - np.real(np.trace(pl, axis1=-2, axis2=-1)) / 3.0
    return s / 3.0

def sparse_cov_lap_ir_modes(U3, Ns=8, k=4):
    V = Ns ** 3
    L = lil_matrix((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % Ns) * Ns * Ns + (b % Ns) * Ns + (c % Ns)
    I3 = np.eye(3, dtype=np.complex128)
    for a in range(Ns):
        for b in range(Ns):
            for c in range(Ns):
                i = idx(a, b, c)
                for r in range(3): L[3*i+r, 3*i+r] = 6.0
                for dk, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a+da, b+db, c+dc); Uij = U3[dk][a, b, c]
                    for r in range(3):
                        for col in range(3):
                            L[3*i+r, 3*j+col] = -Uij[r, col]
                            L[3*j+col, 3*i+r] = -np.conj(Uij[r, col])
    _, vecs = eigsh(L.tocsr(), k=k, which='SM')
    dens = []
    for m in range(k):
        psi = vecs[:, m].reshape(Ns, Ns, Ns, 3)
        dens.append(np.sum(np.abs(psi) ** 2, axis=-1))
    return dens

ym_98 = {}
r_sh = np.random.default_rng(9811)
for lbl, beta, st in [("Confined 4x8^3 (beta=5.40)", 5.40, "hot"), ("Deconfined 4x8^3 (beta=6.10)", 6.10, "cold")]:
    ape_b0, ape_b1, ape_nb0, ape_nb1 = [], [], [], []
    ir_b0, ir_b1, ir_nb0, ir_nb1 = [], [], [], []
    for c in range(4):
        U = thermalize_su3(4, 8, beta, n_sweeps=15, start=st, seed=9815 + c * 19 + int(beta * 100))
        U3_raw = [U[1, 0], U[2, 0], U[3, 0]]
        # (A) 4-step APE-smeared plaquette action density (top 20% volume)
        U3_ape = ape_smear_3d(U3_raw, n_steps=4, alpha=0.5)
        s_ape = plaq_density_3d(U3_ape)
        q20 = np.percentile(s_ape, 80)
        ta = betti_3d(s_ape > q20)
        tan = betti_3d(r_sh.permutation(s_ape.ravel()).reshape(s_ape.shape) > q20)
        ape_b0.append(ta["b0"]); ape_b1.append(ta["b1"])
        ape_nb0.append(tan["b0"]); ape_nb1.append(tan["b1"])
        # (B) Lowest 4 IR covariant-Laplacian eigenmodes (top 20% volume)
        for rho in sparse_cov_lap_ir_modes(U3_raw, Ns=8, k=4):
            qr = np.percentile(rho, 80)
            tr = betti_3d(rho > qr)
            trn = betti_3d(r_sh.permutation(rho.ravel()).reshape(rho.shape) > qr)
            ir_b0.append(tr["b0"]); ir_b1.append(tr["b1"])
            ir_nb0.append(trn["b0"]); ir_nb1.append(trn["b1"])
    ym_98[lbl] = {
        "ape_b0": float(np.mean(ape_b0)), "ape_b1": float(np.mean(ape_b1)),
        "ape_null_b0": float(np.mean(ape_nb0)), "ape_null_b1": float(np.mean(ape_nb1)),
        "ir_b0": float(np.mean(ir_b0)), "ir_b1": float(np.mean(ir_b1)),
        "ir_null_b0": float(np.mean(ir_nb0)), "ir_null_b1": float(np.mean(ir_nb1)),
    }
    d = ym_98[lbl]
    print(f"  {lbl}:")
    print(f"    4-step APE Action (top 20%): b0={d['ape_b0']:5.2f} (null {d['ape_null_b0']:5.2f}) | b1(loops)={d['ape_b1']:5.2f} (null {d['ape_null_b1']:5.2f})")
    print(f"    IR Eigenmode rho  (top 20%): b0={d['ir_b0']:5.2f} (null {d['ir_null_b0']:5.2f}) | b1(loops)={d['ir_b1']:5.2f} (null {d['ir_null_b1']:5.2f})")

results["98_1_su3_filtered_betti"] = ym_98
print(f"  [98.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 98.2: 4D NAVIER-STOKES (12^4) — 3D HYPERPLANE BETTI + EXACT 4D EULER chi_4!
# =========================================================================
print("\n[98.2] 4D Navier-Stokes (12^4) vs Exact Phase-Null: 3D-Slice Betti & Exact 4D Euler chi_4")
t2 = time.time()

def evolve_ns_4d_enst(N=12, n_steps=22, dt=0.04, nu=0.012, seed=982):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    grids = np.meshgrid(k1, k1, k1, k1, indexing='ij')
    k_vec = np.stack(grids, axis=0)
    k2 = np.sum(k_vec**2, axis=0); k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = np.ones((N,)*4, dtype=bool)
    for d in range(4): dealias &= (np.abs(k_vec[d]) <= N / 3.0)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    axes = (1, 2, 3, 4)
    u_hat = np.zeros((4, N, N, N, N), dtype=np.complex128)
    for c in range(4): u_hat[c] = np.fft.fftn(r.standard_normal((N,)*4)) * amp
    ku = np.sum(k_vec * u_hat, axis=0)
    for c in range(4): u_hat[c] -= k_vec[c] * ku / k2_safe
    up = np.fft.ifftn(u_hat, axes=axes).real
    u_hat /= (np.sqrt(np.mean(np.sum(up**2, axis=0))) + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias; up = np.fft.ifftn(uh_d, axes=axes).real
        adv = np.zeros_like(up)
        for i in range(4):
            for j in range(4): adv[i] += up[j] * np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
        ah = np.fft.fftn(adv, axes=axes) * dealias
        ka = np.sum(k_vec * ah, axis=0)
        for c in range(4): ah[c] -= k_vec[c] * ka / k2_safe
        return -ah

    visc = np.exp(-nu * k2 * dt); vh = np.exp(-nu * k2 * dt * 0.5)
    for _ in range(n_steps):
        k1r = rhs(u_hat); um = (u_hat + 0.5 * dt * k1r) * vh; k2r = rhs(um)
        u_hat = u_hat * visc + dt * k2r * vh

    u_null = np.zeros_like(u_hat)
    for c in range(4):
        ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(N,)*4))
        u_null[c] = np.fft.fftn(np.fft.ifftn(u_hat[c] * ph).real)
    kn = np.sum(k_vec * u_null, axis=0)
    for c in range(4): u_null[c] -= k_vec[c] * kn / k2_safe

    def enst4(uh):
        # 4D enstrophy = sum_{i<j} (d_i u_j - d_j u_i)^2
        e = np.zeros((N,)*4, dtype=np.float64)
        for i in range(4):
            for j in range(i + 1, 4):
                w_ij = np.fft.ifftn(1j * (k_vec[i] * uh[j] - k_vec[j] * uh[i])).real
                e += w_ij ** 2
        return e
    return enst4(u_hat), enst4(u_null)

e4_ns, e4_nl = evolve_ns_4d_enst()
turb4_rows = []
print(f"  {'Top%':>5s} | {'3D-slice NS b0 / b1':>20s} | {'3D-slice Null b0 / b1':>21s} | {'4D b0 (NS vs Null)':>18s} | {'4D chi_4 (NS vs Null)':>22s}")
for pct in [15, 10, 5]:
    qn = np.percentile(e4_ns, 100 - pct); ql = np.percentile(e4_nl, 100 - pct)
    mn = e4_ns > qn; ml = e4_nl > ql
    # Average 3D Betti over all 12 hyperplane slices along w
    s_ns = [betti_3d(mn[:, :, :, w]) for w in range(12)]
    s_nl = [betti_3d(ml[:, :, :, w]) for w in range(12)]
    ns_b0, ns_b1 = float(np.mean([x["b0"] for x in s_ns])), float(np.mean([x["b1"] for x in s_ns]))
    nl_b0, nl_b1 = float(np.mean([x["b0"] for x in s_nl])), float(np.mean([x["b1"] for x in s_nl]))
    e4n = euler_4d_hypercubical(mn)
    e4l = euler_4d_hypercubical(ml)
    row = {"top_pct": pct, "slice_ns_b0": ns_b0, "slice_ns_b1": ns_b1, "slice_nl_b0": nl_b0, "slice_nl_b1": nl_b1,
           "euler4_ns": e4n, "euler4_null": e4l}
    turb4_rows.append(row)
    print(f"  {pct:4d}% | {ns_b0:7.2f} / {ns_b1:7.2f}    | {nl_b0:7.2f} / {nl_b1:7.2f}     | {e4n['b0_4d']:5d} vs {e4l['b0_4d']:5d}     | {e4n['chi_4']:+7d} vs {e4l['chi_4']:+7d}")

results["98_2_4d_ns_hypercubical_topology"] = turb4_rows
print(f"  [98.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 98.3: 2D SPIN GLASS (L=16) & 2D QUANTUM CHAOS (16x16) EIGENMODE BETTI
# =========================================================================
print("\n[98.3] 2D Spin Glass (L=16) & 2D Quantum Chaos (16x16) Eigenmode Betti Topology (Top 20% Vol)")
t3 = time.time()

# 98.3A: 2D Spin Glass (L=16, 4 seeds, lowest 6 IR modes)
sg_98 = []
print("  [98.3A] 2D Spin Glass (L=16, lowest 6 IR modes, top 20%):")
for p_neg in [0.0, 0.05, 0.109, 0.25, 0.50]:
    b0s, b1s, chis = [], [], []
    for s in range(4):
        r = np.random.default_rng(9830 + s)
        L = 16; N = L * L; M = np.zeros((N, N))
        idx = lambda x, y: (x % L) * L + (y % L)
        for x in range(L):
            for y in range(L):
                i = idx(x, y); M[i, i] = 4.0
                for dx, dy in [(1, 0), (0, 1)]:
                    j = idx(x+dx, y+dy); sgn = -1.0 if r.random() < p_neg else 1.0
                    M[i, j] = -sgn; M[j, i] = -sgn
        _, vecs = eigh(M)
        for m in range(6):
            prob = (vecs[:, m] ** 2).reshape(L, L)
            t = betti_2d(prob > np.percentile(prob, 80))
            b0s.append(t["b0"]); b1s.append(t["b1"]); chis.append(t["chi"])
    row = {"p_neg": p_neg, "b0": float(np.mean(b0s)), "b1": float(np.mean(b1s)), "chi": float(np.mean(chis))}
    sg_98.append(row)
    print(f"    p_neg={p_neg:5.3f} | b0(islands)={row['b0']:5.2f} | b1(holes)={row['b1']:5.2f} | chi={row['chi']:+6.2f}")

# 98.3B: 2D Quantum Chaos (16x16, 4 seeds, 6 mid-band modes)
xs, ys = np.meshgrid(np.linspace(0, 2*np.pi, 16, endpoint=False), np.linspace(0, 2*np.pi, 16, endpoint=False), indexing='ij')
V_ch = 1.2 * np.cos(xs) * np.cos(2 * ys) + 0.9 * np.sin(2 * xs + ys)
qc_98 = []
print("  [98.3B] 2D Quantum Chaos (16x16, 6 mid-band modes, top 20%):")
for lbl, W_d, use_c in [("Integrable (W=0.2)", 0.2, False), ("Chaotic/GOE (W=1.5)", 1.5, True), ("Localized (W=14.0)", 14.0, True)]:
    b0s, b1s, chis = [], [], []
    for s in range(4):
        r = np.random.default_rng(9840 + s)
        L = 16; N = L * L; H = np.zeros((N, N))
        V = (V_ch if use_c else 1.2 * np.cos(xs)) + r.uniform(-W_d/2, W_d/2, size=(L, L))
        idx = lambda x, y: (x % L) * L + (y % L)
        for x in range(L):
            for y in range(L):
                i = idx(x, y); H[i, i] = V[x, y]
                for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]: H[i, idx(x+dx, y+dy)] = -1.0
        _, vecs = eigh(H)
        mid = N // 2
        for m in range(mid - 3, mid + 3):
            prob = (vecs[:, m] ** 2).reshape(L, L)
            t = betti_2d(prob > np.percentile(prob, 80))
            b0s.append(t["b0"]); b1s.append(t["b1"]); chis.append(t["chi"])
    row = {"regime": lbl, "b0": float(np.mean(b0s)), "b1": float(np.mean(b1s)), "chi": float(np.mean(chis))}
    qc_98.append(row)
    print(f"    {lbl:22s} | b0(islands)={row['b0']:5.2f} | b1(holes)={row['b1']:5.2f} | chi={row['chi']:+6.2f}")

results["98_3_2d_eigenmode_betti"] = {"spin_glass_2d": sg_98, "qchaos_2d": qc_98}
print(f"  [98.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 98.4: SCALED L=12 (N=1728) 3D ANDERSON MULTIFRACTAL b1/b0 CHECK
# Compare fixed threshold (>1.5/N) AND volume-matched top-10% quantile!
# =========================================================================
print("\n[98.4] Scaled L=12 (N=1728) 3D Anderson Multifractal Betti Peak Check (8 states x 3 seeds)")
t4 = time.time()

def anderson_sparse(L, W, seed):
    r = np.random.default_rng(seed); N = L ** 3
    H = lil_matrix((N, N), dtype=np.float64)
    idx = lambda x, y, z: (x % L) * L * L + (y % L) * L + (z % L)
    eps = r.uniform(-W/2, W/2, size=N)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z); H[i, i] = eps[i]
                for dx, dy, dz in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
                    H[i, idx(x+dx, y+dy, z+dz)] = -1.0
    return H.tocsr()

and12 = []
print(f"  {'W':>5s} | {'Fixed(>1.5/N) b0 / b1 / b1/b0':>30s} | {'Top-10% Vol b0 / b1 / b1/b0':>28s}")
for W in [6.0, 12.0, 16.5, 22.0, 30.0]:
    fb0, fb1, qb0, qb1 = [], [], [], []
    for s in range(3):
        H = anderson_sparse(12, W, seed=9850 + s)
        _, vecs = eigsh(H, k=8, sigma=0.0, which='LM')
        for j in range(8):
            prob = (vecs[:, j] ** 2).reshape(12, 12, 12)
            tf = betti_3d(prob > (1.5 / 1728.0))
            tq = betti_3d(prob > np.percentile(prob, 90))
            fb0.append(tf["b0"]); fb1.append(tf["b1"])
            qb0.append(tq["b0"]); qb1.append(tq["b1"])
    row = {
        "W": W,
        "fix_b0": float(np.mean(fb0)), "fix_b1": float(np.mean(fb1)), "fix_ratio": float(np.mean(fb1)/(np.mean(fb0)+1e-9)),
        "q10_b0": float(np.mean(qb0)), "q10_b1": float(np.mean(qb1)), "q10_ratio": float(np.mean(qb1)/(np.mean(qb0)+1e-9)),
    }
    and12.append(row)
    print(f"  {W:5.1f} | {row['fix_b0']:7.2f} / {row['fix_b1']:5.2f} / {row['fix_ratio']:7.4f}     | {row['q10_b0']:6.2f} / {row['q10_b1']:5.2f} / {row['q10_ratio']:7.4f}")

results["98_4_anderson_L12_betti"] = and12
print(f"  [98.4 done in {time.time() - t4:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass98_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 98 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
