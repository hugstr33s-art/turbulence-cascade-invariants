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
print("PASS 97: BETTI TOPOLOGY ACROSS 3 DOMAINS (SU(3) YM, 3D ANDERSON, 32^3 NS)")
print("         + 4D SU(3) NON-ABELIAN BERRY HOLONOMY ENSEMBLE & 6^4 NULL")
print("=" * 78)

# =========================================================================
# SHARED: EXACT 3D CUBICAL BETTI NUMBERS (b0, b1, b2, chi)
# =========================================================================
def exact_cubical_betti_3d(mask):
    m = mask.astype(bool)
    p = np.pad(m, 1, mode='constant', constant_values=False)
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


# =========================================================================
# SU(3) UTILITIES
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
    P = U[0, 0].copy()
    for t in range(1, Nt): P = P @ U[0, t]
    poly_field = np.abs(np.trace(P, axis1=-2, axis2=-1) / 3.0)
    poly_mean = float(np.abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))
    return U, poly_mean, poly_field

def build_cov_lap_2twist(U_links, dims, th0=0.0, th1=0.0):
    d0, d1, d2 = dims; V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    f0, b0 = np.exp(1j * th0 / d0), np.exp(-1j * th0 / d0)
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

def nonabelian_berry(build_fn, th0=0.3, th1=0.3, dth=0.4, k=12):
    corners = [(th0, th1), (th0 + dth, th1), (th0 + dth, th1 + dth), (th0, th1 + dth)]
    Vs = [eigh(build_fn(a, b))[1][:, :k] for a, b in corners]
    def link(Va, Vb):
        U, _, Vh = np.linalg.svd(Va.conj().T @ Vb)
        return U @ Vh
    W = link(Vs[0], Vs[1]) @ link(Vs[1], Vs[2]) @ link(Vs[2], Vs[3]) @ link(Vs[3], Vs[0])
    return float(np.linalg.norm(W - np.eye(k), 'fro') / (np.sqrt(k) * (dth ** 2)))


# =========================================================================
# 97.1: 4D SU(3) NON-ABELIAN BERRY HOLONOMY ENSEMBLE + 6^4 NULL + HYSTERESIS
# =========================================================================
print("\n[97.1] 4D SU(3) Non-Abelian Berry Holonomy Ensemble (4 configs/branch) + 6^4 Zero-T Null")
t1 = time.time()
berry_specs = [
    ("4x6^3 5.40 (hot)",  4, 6, 5.40, "hot"),
    ("4x6^3 5.70 (hot)",  4, 6, 5.70, "hot"),
    ("4x6^3 5.70 (cold)", 4, 6, 5.70, "cold"),
    ("4x6^3 6.10 (cold)", 4, 6, 6.10, "cold"),
    ("6^4   5.40 (null)", 6, 6, 5.40, "hot"),
    ("6^4   6.10 (null)", 6, 6, 6.10, "cold"),
]
berry_rows = []
print(f"  {'Ensemble':>18s} | {'|P|':>5s} | {'F_NA_sp':>12s} | {'F_NA_tm':>12s} | {'ln(sp/tm)':>18s}")
for lbl, Nt, Ns, beta, st in berry_specs:
    ps, fsp, ftm, dln = [], [], [], []
    n_c = 4
    for c in range(n_c):
        U, poly, _ = thermalize_su3(Nt, Ns, beta, n_sweeps=15, start=st, seed=9710 + c * 23 + Nt * 7 + int(beta * 100))
        sp_l = [U[1,0], U[2,0], U[3,0]]
        tm_l = [U[0,:,:,:,0], U[1,:,:,:,0], U[2,:,:,:,0]]
        fs = nonabelian_berry(lambda a, b: build_cov_lap_2twist(sp_l, (Ns,Ns,Ns), a, b))
        ft = nonabelian_berry(lambda a, b: build_cov_lap_2twist(tm_l, (Nt,Ns,Ns), a, b))
        ps.append(poly); fsp.append(fs); ftm.append(ft); dln.append(np.log((fs + 1e-12) / (ft + 1e-12)))
    m_dln, se_dln = float(np.mean(dln)), float(np.std(dln, ddof=1) / np.sqrt(n_c))
    sig = m_dln / (se_dln + 1e-9)
    row = {
        "name": lbl, "poly": float(np.mean(ps)),
        "F_NA_sp": float(np.mean(fsp)), "F_NA_tm": float(np.mean(ftm)),
        "dln_mean": m_dln, "dln_se": se_dln, "sigma": float(sig),
    }
    berry_rows.append(row)
    print(f"  {lbl:>18s} | {row['poly']:5.3f} | {row['F_NA_sp']:5.3f}±{np.std(fsp,ddof=1)/2:5.3f} | {row['F_NA_tm']:5.3f}±{np.std(ftm,ddof=1)/2:5.3f} | {m_dln:+6.3f}±{se_dln:5.3f} ({sig:+4.1f}σ)")

results["97_1_su3_berry_ensemble"] = berry_rows
print(f"  [97.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 97.2: SENSE #9 ON 4D SU(3) (4x8^3, 4 configs) — EXACT 3D BETTI TOPOLOGY
#       OF SPATIAL PLAQUETTE ACTION DENSITY & POLYAKOV FIELD vs SHUFFLED NULL!
# Volume-matched top 20% and top 10% quantiles!
# =========================================================================
print("\n[97.2] Sense #9 on 4D SU(3) (4x8^3, 4 configs): Exact Betti Topology (Top 20% Quantile) vs Shuffled Null")
t2 = time.time()

def spatial_plaquette_density_3d(U_t0):
    # U_t0: U[1..3, t=0] -> 3 arrays of shape (Ns, Ns, Ns, 3, 3)
    # Local chromomagnetic action density s(x) = 1 - (1/3) avg_{i<j} Re Tr U_{ij}(x)
    s_field = np.zeros(U_t0[0].shape[:3], dtype=np.float64)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        Ui = U_t0[i]; Uj = U_t0[j]
        Uj_pi = np.roll(Uj, -1, axis=i)
        Ui_pj = np.roll(Ui, -1, axis=j)
        plaq = Ui @ Uj_pi @ np.conj(np.swapaxes(Ui_pj, -1, -2)) @ np.conj(np.swapaxes(Uj, -1, -2))
        s_field += 1.0 - np.real(np.trace(plaq, axis1=-2, axis2=-1)) / 3.0
    return s_field / 3.0

ym_topo = {}
r_sh = np.random.default_rng(9722)
for lbl, beta, st in [("Confined 4x8^3 (beta=5.40)", 5.40, "hot"), ("Deconfined 4x8^3 (beta=6.10)", 6.10, "cold")]:
    b0_s, b1_s, b0_sh, b1_sh = [], [], [], []
    b0_p, b1_p, b0_psh, b1_psh = [], [], [], []
    for c in range(4):
        U, _, pfield = thermalize_su3(4, 8, beta, n_sweeps=15, start=st, seed=9725 + c * 17 + int(beta * 100))
        sfield = spatial_plaquette_density_3d([U[1, 0], U[2, 0], U[3, 0]])
        # Top 20% volume-matched quantile
        qs = np.percentile(sfield, 80)
        ts = exact_cubical_betti_3d(sfield > qs)
        sf_sh = r_sh.permutation(sfield.ravel()).reshape(sfield.shape)
        tsh = exact_cubical_betti_3d(sf_sh > qs)
        b0_s.append(ts["b0"]); b1_s.append(ts["b1"]); b0_sh.append(tsh["b0"]); b1_sh.append(tsh["b1"])

        qp = np.percentile(pfield, 80)
        tp = exact_cubical_betti_3d(pfield > qp)
        pf_sh = r_sh.permutation(pfield.ravel()).reshape(pfield.shape)
        tpsh = exact_cubical_betti_3d(pf_sh > qp)
        b0_p.append(tp["b0"]); b1_p.append(tp["b1"]); b0_psh.append(tpsh["b0"]); b1_psh.append(tpsh["b1"])

    ym_topo[lbl] = {
        "action_b0": float(np.mean(b0_s)), "action_b1": float(np.mean(b1_s)),
        "action_null_b0": float(np.mean(b0_sh)), "action_null_b1": float(np.mean(b1_sh)),
        "poly_b0": float(np.mean(b0_p)), "poly_b1": float(np.mean(b1_p)),
        "poly_null_b0": float(np.mean(b0_psh)), "poly_null_b1": float(np.mean(b1_psh)),
    }
    d = ym_topo[lbl]
    print(f"  {lbl:30s}")
    print(f"    Plaquette Action (top 20%): b0={d['action_b0']:5.1f} (null {d['action_null_b0']:5.1f}) | b1(loops)={d['action_b1']:5.2f} (null {d['action_null_b1']:5.2f})")
    print(f"    Polyakov |P(x)|  (top 20%): b0={d['poly_b0']:5.1f} (null {d['poly_null_b0']:5.1f}) | b1(loops)={d['poly_b1']:5.2f} (null {d['poly_null_b1']:5.2f})")

results["97_2_su3_betti_topology"] = ym_topo
print(f"  [97.2 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 97.3: SENSE #9 ON 3D ANDERSON (L=10, N=1000) WAVEFUNCTION BETTI TOPOLOGY
# Exact (b0, b1, b2, chi) of |psi(x)|^2 > 1.5/N across W = 4 .. 30!
# =========================================================================
print("\n[97.3] Sense #9 on 3D Anderson (L=10, N=1000): Exact Wavefunction Betti Topology Across W_c=16.5")
t3 = time.time()

def anderson_sparse_3d(L, W, seed):
    r = np.random.default_rng(seed)
    N = L ** 3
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

and_topo = []
print(f"  {'W':>5s} | {'vol%(>1.5/N)':>12s} | {'b0(blobs)':>9s} | {'b1(loops)':>9s} | {'b1/b0':>7s} | {'chi':>7s}")
for W in [4.0, 10.0, 16.5, 22.0, 30.0]:
    vols, b0s, b1s, chis = [], [], [], []
    for s in range(3):
        H = anderson_sparse_3d(10, W, seed=9730 + s)
        # 6 mid-band eigenstates nearest E=0 via shift-invert
        _, vecs = eigsh(H, k=6, sigma=0.0, which='LM')
        for j in range(6):
            prob = (vecs[:, j] ** 2).reshape(10, 10, 10)
            mask = prob > (1.5 / 1000.0)
            t = exact_cubical_betti_3d(mask)
            vols.append(float(np.mean(mask))); b0s.append(t["b0"]); b1s.append(t["b1"]); chis.append(t["chi"])
    row = {"W": W, "vol_pct": float(100*np.mean(vols)), "b0": float(np.mean(b0s)),
           "b1": float(np.mean(b1s)), "b1_over_b0": float(np.mean(b1s)/(np.mean(b0s)+1e-9)), "chi": float(np.mean(chis))}
    and_topo.append(row)
    print(f"  {W:5.1f} | {row['vol_pct']:11.2f}% | {row['b0']:9.2f} | {row['b1']:9.2f} | {row['b1_over_b0']:7.3f} | {row['chi']:+7.2f}")

results["97_3_anderson_wavefunction_betti"] = and_topo
print(f"  [97.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 97.4: VOLUME-MATCHED QUANTILE BETTI TOPOLOGY ON 32^3 3D TURBULENCE vs NULL
# Exact same volume fraction (top 15%, 10%, 5%, 2%) — zero volume confound!
# =========================================================================
print("\n[97.4] Volume-Matched Quantile Betti Topology on 32^3 3D Navier-Stokes vs Exact Phase-Null")
t4 = time.time()

def evolve_ns3d_enst(N=32, n_steps=35, dt=0.035, nu=0.005, seed=974):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')
    k_vec = np.stack([kx, ky, kz], axis=0)
    k2 = kx**2 + ky**2 + kz**2; k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) <= N/3) & (np.abs(ky) <= N/3) & (np.abs(kz) <= N/3)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    u_hat = np.zeros((3, N, N, N), dtype=np.complex128)
    for c in range(3): u_hat[c] = np.fft.fftn(r.standard_normal((N, N, N))) * amp
    ku = np.sum(k_vec * u_hat, axis=0)
    for c in range(3): u_hat[c] -= k_vec[c] * ku / k2_safe
    up = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
    u_hat /= (np.sqrt(np.mean(np.sum(up**2, axis=0))) + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias; up = np.fft.ifftn(uh_d, axes=(1, 2, 3)).real
        adv = np.zeros_like(up)
        for i in range(3):
            for j in range(3): adv[i] += up[j] * np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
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

    def enst(uh):
        wx = np.fft.ifftn(1j * (k_vec[1] * uh[2] - k_vec[2] * uh[1])).real
        wy = np.fft.ifftn(1j * (k_vec[2] * uh[0] - k_vec[0] * uh[2])).real
        wz = np.fft.ifftn(1j * (k_vec[0] * uh[1] - k_vec[1] * uh[0])).real
        return wx**2 + wy**2 + wz**2
    return enst(u_hat), enst(u_null)

e_ns32, e_nl32 = evolve_ns3d_enst()
turb_q = []
print(f"  {'Top Vol%':>8s} | {'NS b0':>6s} {'NS b1':>7s} {'NS chi':>7s} | {'Null b0':>7s} {'Null b1':>7s} {'Null chi':>8s} | {'b1 Ratio (NS/Null)':>18s}")
for pct in [15, 10, 5, 2]:
    q_ns = np.percentile(e_ns32, 100 - pct)
    q_nl = np.percentile(e_nl32, 100 - pct)
    tns = exact_cubical_betti_3d(e_ns32 > q_ns)
    tnl = exact_cubical_betti_3d(e_nl32 > q_nl)
    ratio = tns["b1"] / max(tnl["b1"], 1)
    turb_q.append({"top_pct": pct, "NS": tns, "Null": tnl, "b1_ratio": float(ratio)})
    print(f"  {pct:7d}% | {tns['b0']:6d} {tns['b1']:7d} {tns['chi']:+7d} | {tnl['b0']:7d} {tnl['b1']:7d} {tnl['chi']:+8d} | {ratio:17.2f}x")

results["97_4_turbulence_32_volume_matched_betti"] = turb_q
print(f"  [97.4 done in {time.time() - t4:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass97_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 97 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
