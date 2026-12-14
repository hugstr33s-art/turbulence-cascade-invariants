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
from scipy.linalg import eig, eigvals, eigh, svdvals
from scipy.ndimage import label

t_start = time.time()
results = {}

print("=" * 78)
print("PASS 96: AWAKENING THE THREE DORMANT SENSES")
print("  (1) Pseudospectra A(delta)  (2) Non-Abelian Berry Holonomy F_NA")
print("  (3) Exact 3D Cubical Betti Topology (b0, b1, b2, chi)  +  [A_L, A_S] Audit")
print("=" * 78)

# =========================================================================
# SHARED HELPERS
# =========================================================================
def pseudospectral_amp(M, z_probes, delta_ref=None):
    # A(z) = dist(z, spec(M)) / sigma_min(zI - M) >= 1.0 (==1.0000 for any normal matrix!)
    evals = eigvals(M)
    N = M.shape[0]
    I = np.eye(N, dtype=np.complex128)
    amps = []
    for z in z_probes:
        dist = float(np.min(np.abs(z - evals)))
        if dist < 1e-12:
            continue
        smin = float(svdvals(z * I - M)[-1])
        amps.append(dist / (smin + 1e-15))
    return float(np.median(amps)), float(np.max(amps))

def nonabelian_berry_plaquette(build_fn, th_x0, th_y0, dth, k_modes=12, mode_slice="lowest"):
    # Fukui-Hatsugai-Suzuki gauge-invariant non-Abelian Wilson loop on a dth x dth plaquette
    corners = [
        (th_x0, th_y0),
        (th_x0 + dth, th_y0),
        (th_x0 + dth, th_y0 + dth),
        (th_x0, th_y0 + dth),
    ]
    Vs = []
    for tx, ty in corners:
        H = build_fn(tx, ty)
        evals, evecs = eigh(H)
        if mode_slice == "lowest":
            V = evecs[:, :k_modes]
        else:
            mid = len(evals) // 2
            V = evecs[:, mid - k_modes // 2 : mid + k_modes // 2]
        Vs.append(V)

    def unitary_link(Va, Vb):
        # Polar unitary projection of Va^H Vb
        M = Va.conj().T @ Vb
        U, _, Vh = np.linalg.svd(M)
        return U @ Vh

    W = unitary_link(Vs[0], Vs[1]) @ unitary_link(Vs[1], Vs[2]) @ unitary_link(Vs[2], Vs[3]) @ unitary_link(Vs[3], Vs[0])
    # Abelian flux: |arg det(W)| / dth^2
    ab_flux = float(abs(np.angle(np.linalg.det(W))) / (dth ** 2))
    # Non-Abelian Wilczek-Zee curvature norm: ||W - I||_F / (sqrt(k) * dth^2)
    na_curv = float(np.linalg.norm(W - np.eye(k_modes), 'fro') / (np.sqrt(k_modes) * (dth ** 2)))
    return ab_flux, na_curv


# =========================================================================
# SU(3) THERMALIZER & LAPLACIAN WITH 2D TWIST (theta_0, theta_1)
# =========================================================================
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

def build_cov_lap_2twist(U_links, dims, th0=0.0, th1=0.0, g0=0.0):
    d0, d1, d2 = dims; V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    f0, b0 = np.exp(1j * th0 / d0 + g0 / d0), np.exp(-1j * th0 / d0 - g0 / d0)
    f1, b1 = np.exp(1j * th1 / d1), np.exp(-1j * th1 / d1)
    for a in range(d0):
        for b in range(d1):
            for c in range(d2):
                i = idx(a, b, c); L_mat[3*i:3*i+3, 3*i:3*i+3] = 6.0 * I3
                for dk, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a+da, b+db, c+dc); Uij = U_links[dk][a, b, c]
                    if dk == 0:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= f0 * Uij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= b0 * Uij.conj().T
                    elif dk == 1:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= f1 * Uij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= b1 * Uij.conj().T
                    else:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= Uij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= Uij.conj().T
    return L_mat


# =========================================================================
# 96.1: DORMANT SENSE #1 — PSEUDOSPECTRAL AMPLIFICATION A(z) = dist/smin
# Across 3D Anderson (g=1.5), 4D SU(3) YM (g=1.5), and 3D NS Turbulence!
# =========================================================================
print("\n[96.1] Dormant Sense #1: Pseudospectral Amplification A(z) = dist(z,spec) * ||(zI-M)^-1||_2")
t1 = time.time()

def build_anderson_3d(L, W, g_imag, eps):
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y, z: (x % L) * L * L + (y % L) * L + (z % L)
    ff, fb = -np.exp(g_imag / L), -np.exp(-g_imag / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z); H[i, i] = W * eps[i]
                H[i, idx(x+1,y,z)] = ff; H[i, idx(x-1,y,z)] = fb
                H[i, idx(x,y+1,z)] = -1.0; H[i, idx(x,y-1,z)] = -1.0
                H[i, idx(x,y,z+1)] = -1.0; H[i, idx(x,y,z-1)] = -1.0
    return H

# 96.1A: 3D Anderson (L=6, g=1.5, 3 seeds; probe z = E_r + 0.15j across mid-band)
and_ps = []
print("  [96.1A] 3D Anderson (L=6, g=1.5, mid-band probes z = E + 0.15i):")
for W in [4.0, 16.5, 30.0]:
    am, ax = [], []
    for s in range(3):
        eps = np.random.default_rng(9610 + s).uniform(-0.5, 0.5, size=216)
        H = build_anderson_3d(6, W, 1.5, eps)
        probes = [e + 0.15j for e in np.linspace(-1.5, 1.5, 9)]
        m, mx = pseudospectral_amp(H, probes)
        am.append(m); ax.append(mx)
    and_ps.append({"W": W, "A_med": float(np.mean(am)), "A_max": float(np.mean(ax))})
    print(f"    W={W:4.1f} | A_med = {np.mean(am):6.3f} | A_max = {np.mean(ax):7.3f}")

# 96.1B: 4D SU(3) Yang-Mills (4x6^3, g=1.5, 2 configs; probes right above IR gap lambda_0 + [0.1..0.6] + 0.15i)
U_conf = [thermalize_su3(4, 6, 5.40, 14, seed=9615 + c) for c in range(2)]
U_decf = [thermalize_su3(4, 6, 6.10, 14, seed=9625 + c) for c in range(2)]
ym_ps = []
print("  [96.1B] 4D SU(3) (4x6^3, g=1.5, IR-band probes z = lam0 + [0.1..0.6] + 0.15i):")
for lbl, U_list in [("Confined (beta=5.40)", U_conf), ("Deconfined (beta=6.10)", U_decf)]:
    am_s, ax_s, am_t, ax_t = [], [], [], []
    for U in U_list:
        Ls = build_cov_lap_2twist([U[1,0], U[2,0], U[3,0]], (6,6,6), g0=1.5)
        Lt = build_cov_lap_2twist([U[0,:,:,:,0], U[1,:,:,:,0], U[2,:,:,:,0]], (4,6,6), g0=1.5)
        l0_s = float(np.min(eigvals(Ls).real))
        l0_t = float(np.min(eigvals(Lt).real))
        ms, mxs = pseudospectral_amp(Ls, [l0_s + d + 0.15j for d in np.linspace(0.1, 0.6, 6)])
        mt, mxt = pseudospectral_amp(Lt, [l0_t + d + 0.15j for d in np.linspace(0.1, 0.6, 6)])
        am_s.append(ms); ax_s.append(mxs); am_t.append(mt); ax_t.append(mxt)
    row = {"regime": lbl, "A_sp_med": float(np.mean(am_s)), "A_sp_max": float(np.mean(ax_s)),
           "A_tm_med": float(np.mean(am_t)), "A_tm_max": float(np.mean(ax_t))}
    ym_ps.append(row)
    print(f"    {lbl:24s} | Spatial A_med={row['A_sp_med']:6.3f} (max={row['A_sp_max']:6.3f}) | Temporal A_med={row['A_tm_med']:6.3f} (max={row['A_tm_max']:6.3f})")

results["96_1_pseudospectra"] = {"anderson_3d": and_ps, "su3_ym_4d": ym_ps}
print(f"  [96.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 96.2: DORMANT SENSE #2 — CLOSED-LOOP NON-ABELIAN BERRY HOLONOMY F_NA
# Walk a closed plaquette in (theta_x, theta_y) parameter space!
# Across: (A) 2D Quantum Chaos, (B) 2D Spin Glass, (C) 4D SU(3) Yang-Mills!
# =========================================================================
print("\n[96.2] Dormant Sense #2: Closed-Loop Non-Abelian Berry Holonomy F_NA in (theta_x, theta_y)")
t2 = time.time()

# 96.2A: 2D Quantum Chaos (12x12, k=12 mid-band, dth=0.4)
def build_qchaos_2twist(L, V, tx, ty):
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx, bx = -np.exp(1j * tx / L), -np.exp(-1j * tx / L)
    fy, by = -np.exp(1j * ty / L), -np.exp(-1j * ty / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y); H[i, i] = V[x, y]
            H[i, idx(x+1,y)] = fx; H[i, idx(x-1,y)] = bx
            H[i, idx(x,y+1)] = fy; H[i, idx(x,y-1)] = by
    return H

xs, ys = np.meshgrid(np.linspace(0, 2*np.pi, 12, endpoint=False), np.linspace(0, 2*np.pi, 12, endpoint=False), indexing='ij')
V_chaos = 1.2 * np.cos(xs) * np.cos(2 * ys) + 0.9 * np.sin(2 * xs + ys)
qc_berry = []
print("  [96.2A] 2D Quantum Chaos (12x12, k=12 mid-band, dth=0.4, 5 seeds):")
for lbl, W_d, use_c in [("Integrable (W=0.2)", 0.2, False), ("Chaotic/GOE (W=1.5)", 1.5, True), ("Localized (W=14.0)", 14.0, True)]:
    ab_l, na_l = [], []
    for s in range(5):
        r = np.random.default_rng(9630 + s)
        V = (V_chaos if use_c else 1.2 * np.cos(xs)) + r.uniform(-W_d/2, W_d/2, size=(12, 12))
        ab, na = nonabelian_berry_plaquette(lambda tx, ty: build_qchaos_2twist(12, V, tx, ty), 0.3, 0.3, 0.4, k_modes=12, mode_slice="mid")
        ab_l.append(ab); na_l.append(na)
    qc_berry.append({"regime": lbl, "F_abelian": float(np.mean(ab_l)), "F_nonabelian": float(np.mean(na_l))})
    print(f"    {lbl:22s} | Abelian F_Ab={np.mean(ab_l):.5f} | Non-Abelian F_NA={np.mean(na_l):.5f}")

# 96.2B: 2D Spin Glass (L=12, k=12 lowest IR modes, dth=0.4)
def build_sg_2twist(L, Jx, Jy, tx, ty):
    N = L * L
    M = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y: (x % L) * L + (y % L)
    fx, bx = np.exp(1j * tx / L), np.exp(-1j * tx / L)
    fy, by = np.exp(1j * ty / L), np.exp(-1j * ty / L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y); M[i, i] = 4.0
            jr, ju = idx(x+1, y), idx(x, y+1)
            M[i, jr] -= fx * Jx[x, y]; M[jr, i] -= bx * Jx[x, y]
            M[i, ju] -= fy * Jy[x, y]; M[ju, i] -= by * Jy[x, y]
    return M

sg_berry = []
print("  [96.2B] 2D Spin Glass (L=12, k=12 IR modes, dth=0.4, 5 seeds):")
for p_neg in [0.0, 0.05, 0.109, 0.25, 0.50]:
    ab_l, na_l = [], []
    for s in range(5):
        r = np.random.default_rng(9640 + s)
        Jx = np.where(r.random((12, 12)) < p_neg, -1.0, 1.0)
        Jy = np.where(r.random((12, 12)) < p_neg, -1.0, 1.0)
        ab, na = nonabelian_berry_plaquette(lambda tx, ty: build_sg_2twist(12, Jx, Jy, tx, ty), 0.3, 0.3, 0.4, k_modes=12, mode_slice="lowest")
        ab_l.append(ab); na_l.append(na)
    sg_berry.append({"p_neg": p_neg, "F_abelian": float(np.mean(ab_l)), "F_nonabelian": float(np.mean(na_l))})
    print(f"    p_neg={p_neg:5.3f} | Abelian F_Ab={np.mean(ab_l):.5f} | Non-Abelian F_NA={np.mean(na_l):.5f}")

# 96.2C: 4D SU(3) Yang-Mills (4x6^3, k=12 IR modes, dth=0.4, spatial (x,y) vs temporal (t,x) plaquette!)
ym_berry = []
print("  [96.2C] 4D SU(3) (4x6^3, k=12 IR modes, dth=0.4, spatial (x,y) vs temporal (t,x) plaquette):")
for lbl, U_list in [("Confined (beta=5.40)", U_conf), ("Deconfined (beta=6.10)", U_decf)]:
    nas, nat, abs_, abt = [], [], [], []
    for U in U_list:
        sp_links = [U[1,0], U[2,0], U[3,0]]
        tm_links = [U[0,:,:,:,0], U[1,:,:,:,0], U[2,:,:,:,0]]
        a1, n1 = nonabelian_berry_plaquette(lambda t0, t1: build_cov_lap_2twist(sp_links, (6,6,6), t0, t1), 0.3, 0.3, 0.4, k_modes=12, mode_slice="lowest")
        a2, n2 = nonabelian_berry_plaquette(lambda t0, t1: build_cov_lap_2twist(tm_links, (4,6,6), t0, t1), 0.3, 0.3, 0.4, k_modes=12, mode_slice="lowest")
        abs_.append(a1); nas.append(n1); abt.append(a2); nat.append(n2)
    row = {"regime": lbl, "F_NA_sp": float(np.mean(nas)), "F_NA_tm": float(np.mean(nat)),
           "F_Ab_sp": float(np.mean(abs_)), "F_Ab_tm": float(np.mean(abt))}
    ym_berry.append(row)
    print(f"    {lbl:24s} | Spatial F_NA={row['F_NA_sp']:.5f} (F_Ab={row['F_Ab_sp']:.5f}) | Temporal F_NA={row['F_NA_tm']:.5f} (F_Ab={row['F_Ab_tm']:.5f})")

results["96_2_nonabelian_berry_holonomy"] = {"qchaos_2d": qc_berry, "spin_glass_2d": sg_berry, "su3_ym_4d": ym_berry}
print(f"  [96.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 96.3 & 96.4: DORMANT SENSE #3 — EXACT 3D CUBICAL BETTI TOPOLOGY (b0, b1, b2, chi)
#              OF 3D TURBULENCE ENSTROPHY FIELD + CROSS-TERM INTERFERENCE AUDIT!
# =========================================================================
print("\n[96.3 & 96.4] Dormant Sense #3: Exact 3D Betti Topology (b0, b1, b2, chi) + [A_L, A_S] Interference")
t3 = time.time()

def evolve_ns3d(N=24, n_steps=35, dt=0.04, nu=0.008, seed=963):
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

def grad_field(uh, k_vec, mask=None):
    N = k_vec.shape[1]
    A = np.zeros((3, 3, N, N, N))
    for i in range(3):
        for j in range(3):
            src = uh[i] if mask is None else uh[i] * mask
            A[i, j] = np.fft.ifftn(1j * k_vec[j] * src).real
    return A

def exact_cubical_betti_3d(mask):
    # Exact cubical complex of 6-connected voxels (non-periodic padded by False so b2 = enclosed cavities cleanly!)
    m = mask.astype(bool)
    # Pad by 1 layer of False on all sides so boundary doesn't wrap
    p = np.pad(m, 1, mode='constant', constant_values=False)
    # In voxel-vertex cubical complex (each True voxel = a 0-cell vertex, edges between 6-neighbors,
    # faces = 2x2 squares of True voxels, 3-cubes = 2x2x2 blocks of True voxels):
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
    # b0 = 6-connected components of True
    _, b0 = label(p)
    # b2 = 26-connected cavities of False (minus 1 exterior component!)
    struct26 = np.ones((3, 3, 3), dtype=int)
    _, n_bg = label(~p, structure=struct26)
    b2 = max(0, int(n_bg) - 1)
    # Exact Euler-Poincare relation: chi = b0 - b1 + b2  =>  b1 = b0 + b2 - chi
    b1 = int(b0 + b2 - chi)
    return {"vol_frac": float(np.mean(m)), "b0_comp": int(b0), "b1_loops": b1, "b2_voids": b2, "chi": int(chi)}

u_ns, u_null, k_vec, kmag = evolve_ns3d()
A_ns = grad_field(u_ns, k_vec)
A_nl = grad_field(u_null, k_vec)

# Enstrophy normalized by mean: Omega^2 / <Omega^2>
def norm_enstrophy(A):
    O = 0.5 * (A - np.swapaxes(A, 0, 1))
    e = np.sum(O**2, axis=(0, 1))
    return e / (np.mean(e) + 1e-15)

e_ns = norm_enstrophy(A_ns)
e_nl = norm_enstrophy(A_nl)

topo_rows = []
print("  [96.3] Exact 3D Cubical Betti Numbers of Enstrophy Excursion Sets (Omega^2 / <Omega^2> > tau):")
print(f"    {'tau':>4s} | {'NS vol%':>7s} {'b0':>4s} {'b1(loops)':>9s} {'b2':>4s} {'chi':>6s} | {'Null vol%':>9s} {'b0':>4s} {'b1(loops)':>9s} {'b2':>4s} {'chi':>6s}")
for tau in [1.0, 2.0, 3.5, 5.0]:
    t_ns = exact_cubical_betti_3d(e_ns > tau)
    t_nl = exact_cubical_betti_3d(e_nl > tau)
    topo_rows.append({"tau": tau, "NS": t_ns, "Null": t_nl})
    print(f"    {tau:4.1f} | {100*t_ns['vol_frac']:6.2f}% {t_ns['b0_comp']:4d} {t_ns['b1_loops']:9d} {t_ns['b2_voids']:4d} {t_ns['chi']:6d} | {100*t_nl['vol_frac']:8.2f}% {t_nl['b0_comp']:4d} {t_nl['b1_loops']:9d} {t_nl['b2_voids']:4d} {t_nl['chi']:6d}")

# Also quick 96.1C: Pseudospectral amplification A(z) of 3D NS A_ij (top-10% vortex tubes vs phase-null!)
flat_ns = A_ns.reshape(3, 3, -1); flat_nl = A_nl.reshape(3, 3, -1)
p90_ns = np.percentile(e_ns.ravel(), 90); p90_nl = np.percentile(e_nl.ravel(), 90)
r_ps = np.random.default_rng(9619)
def mean_A_turb(flat, idx_arr):
    vals = []
    for p in r_ps.choice(idx_arr, size=250, replace=False):
        M = flat[:, :, p]
        # Shift probe by 0.2 * ||M||_F off the real axis from mean eigenvalue
        sc = np.linalg.norm(M, 'fro')
        if sc < 1e-12: continue
        ev = eigvals(M)
        z = ev[0] + 0.15 * sc * (1.0 + 1j) / np.sqrt(2)
        dist = float(np.min(np.abs(z - ev)))
        smin = float(svdvals(z * np.eye(3) - M)[-1])
        vals.append(dist / (smin + 1e-15))
    return float(np.median(vals)), float(np.percentile(vals, 90))

ns_A_top = mean_A_turb(flat_ns, np.where(e_ns.ravel() >= p90_ns)[0])
nl_A_top = mean_A_turb(flat_nl, np.where(e_nl.ravel() >= p90_nl)[0])
print(f"  [96.1C] 3D NS Top-10% Vortex Tubes Pseudospectral A: NS med={ns_A_top[0]:.3f} (p90={ns_A_top[1]:.3f}) vs Null med={nl_A_top[0]:.3f} (p90={nl_A_top[1]:.3f})")

# 96.4: Exact Destructive Cross-Term Audit inside [A_L, A_S] = ([S_L,S_S] + [O_L,O_S]) + ([S_L,O_S] + [O_L,S_S])
# Note: [S_L, S_S] and [O_L, O_S] are BOTH skew-symmetric, while [S_L, O_S] and [O_L, S_S] are BOTH symmetric!
# So the ONLY cross-terms that can interfere are:
#   (1) cos([S_L, S_S], [O_L, O_S])  (skew-skew interference!)
#   (2) cos([S_L, O_S], [O_L, S_S])  (sym-sym interference!)
def cross_term_audit(uh):
    AL = grad_field(uh, k_vec, (kmag >= 1.0) & (kmag < 2.5)).reshape(3, 3, -1)
    AS = grad_field(uh, k_vec, (kmag >= 2.5) & (kmag < 5.0)).reshape(3, 3, -1)
    SL, OL = 0.5*(AL + np.swapaxes(AL,0,1)), 0.5*(AL - np.swapaxes(AL,0,1))
    SS, OS = 0.5*(AS + np.swapaxes(AS,0,1)), 0.5*(AS - np.swapaxes(AS,0,1))
    comm = lambda X, Y: np.einsum('ijv,jkv->ikv', X, Y) - np.einsum('ijv,jkv->ikv', Y, X)
    cSS, cOO = comm(SL, SS), comm(OL, OS)
    cSO, cOS = comm(SL, OS), comm(OL, SS)
    cos_skew = float(np.mean(np.sum(cSS * cOO, axis=(0,1)) / (np.sqrt(np.sum(cSS**2, axis=(0,1)) * np.sum(cOO**2, axis=(0,1))) + 1e-15)))
    cos_sym  = float(np.mean(np.sum(cSO * cOS, axis=(0,1)) / (np.sqrt(np.sum(cSO**2, axis=(0,1)) * np.sum(cOS**2, axis=(0,1))) + 1e-15)))
    return {"cos_skew_SS_OO": cos_skew, "cos_sym_SO_OS": cos_sym}

ct_ns = cross_term_audit(u_ns)
ct_nl = cross_term_audit(u_null)
print(f"  [96.4] Cross-Term Interference inside [A_L, A_S] (2:1 octaves):")
print(f"    3D NS   : cos([S_L,S_S], [O_L,O_S]) = {ct_ns['cos_skew_SS_OO']:+.4f} | cos([S_L,O_S], [O_L,S_S]) = {ct_ns['cos_sym_SO_OS']:+.4f}")
print(f"    3D Null : cos([S_L,S_S], [O_L,O_S]) = {ct_nl['cos_skew_SS_OO']:+.4f} | cos([S_L,O_S], [O_L,S_S]) = {ct_nl['cos_sym_SO_OS']:+.4f}")

results["96_3_betti_topology_3d_ns"] = topo_rows
results["96_1c_turb_pseudospectra"] = {"NS_top10": ns_A_top, "Null_top10": nl_A_top}
results["96_4_commutator_cross_terms"] = {"NS": ct_ns, "Null": ct_nl}
print(f"  [96.3 & 96.4 done in {time.time() - t3:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass96_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 96 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
