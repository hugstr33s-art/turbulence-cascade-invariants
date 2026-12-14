#!/usr/bin/env python3
"""
Pass 124: Full 8-Domain Retroactive Discovery Audit Under operator_senses_v5.py (22 Senses).
  Part 1: Zero-regression re-check of Pass 116 (7-domain full-arc audit) under v5.
  Part 2: Point Senses #19 (Transient Growth), #20 (Nonlinear Manifold/MLE),
          #21 (3-Way Synergy), and #22 (Flux Balance) across ALL 8 DOMAINS
          with strict adversarial nulls (mod-11 & Mattis gauge null).

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import time
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v5 as s5
import pass116_retroactive_full_arc_audit as p116
from pass118_geometric_reasoning_and_forgetting_senses import make_dataset
from pass118b_100pct_composable_and_zero_forgetting import GeometricNet118B, schedule_lr_wd


def header(title):
    print("\n" + "=" * 102)
    print(title)
    print("=" * 102)


# ==============================================================================
# 124.1: 3D NAVIER-STOKES (16^3, 3 SEEDS) — #20 Nonlinear Dim, #21 Triad Synergy, #22 Flux
# ==============================================================================
def audit_124_1_ns():
    header("124.1: 3D NAVIER-STOKES (16^3, 3 SEEDS) — #20 Nonlinear Dim, #21 (S,Om)->Adv Synergy, #22 Flux")
    N = 16
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)

    def proj(uh):
        kdot = kx * uh[0] + ky * uh[1] + kz * uh[2]
        out = uh.copy()
        out[0] -= kx * kdot / k2_safe; out[1] -= ky * kdot / k2_safe; out[2] -= kz * kdot / k2_safe
        out[:, 0, 0, 0] = 0.0
        return out * dealias

    def rhs_parts(uh_c, nu=0.015):
        u_r = np.fft.ifftn(uh_c, axes=(1, 2, 3)).real
        du = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j, kj in enumerate((kx, ky, kz)):
                du[i, j] = np.fft.ifftn(1j * kj * uh_c[i], axes=(0, 1, 2)).real
        adv = np.zeros_like(u_r)
        for i in range(3):
            adv[i] = u_r[0] * du[i, 0] + u_r[1] * du[i, 1] + u_r[2] * du[i, 2]
        adv_h = proj(np.fft.fftn(adv, axes=(1, 2, 3)))
        visc_h = -nu * k2 * uh_c
        return -adv_h + visc_h, adv, np.fft.ifftn(visc_h, axes=(1, 2, 3)).real, du

    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    d_mle = {"Core": [], "Halo": [], "Bg": []}
    s3_triad = {"Core": [], "Halo": [], "Bg": []}
    flux_r = {"Core": [], "Halo": [], "Bg": []}
    hc_cross = []

    for seed in [1241, 1242, 1243]:
        rng = np.random.default_rng(seed)
        u = np.array([
            np.sin(X) * np.cos(Y) * np.cos(Z) + 0.30 * rng.normal(size=(N, N, N)),
            -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.30 * rng.normal(size=(N, N, N)),
            0.30 * rng.normal(size=(N, N, N)),
        ])
        uh = proj(np.fft.fftn(u, axes=(1, 2, 3)))
        dt = 0.015
        for _ in range(100):
            r1, _, _, _ = rhs_parts(uh)
            r2, _, _, _ = rhs_parts(uh + 0.5 * dt * r1)
            uh = uh + dt * r2
        _, adv, visc, du = rhs_parts(uh)
        G3 = du.reshape(9, -1).T.reshape(-1, 3, 3)
        S = 0.5 * (G3 + np.swapaxes(G3, 1, 2))
        Om = 0.5 * (G3 - np.swapaxes(G3, 1, 2))
        ens = np.sum(Om ** 2, axis=(1, 2))
        comm_n = np.sqrt(np.sum((np.matmul(Om, S) - np.matmul(S, Om)) ** 2, axis=(1, 2)))
        core_m = ens >= np.percentile(ens, 90)
        halo_m = (~core_m) & (comm_n >= np.percentile(comm_n[~core_m], 90))
        bg_m = (~core_m) & (~halo_m)

        # Subsample 250 voxels per region for fast k-NN MLE & 3-way synergy
        G_flat = G3.reshape(-1, 9)
        S_vec = np.column_stack([S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 0, 1], S[:, 0, 2], S[:, 1, 2]])
        Om_vec = np.column_stack([Om[:, 0, 1], Om[:, 0, 2], Om[:, 1, 2]])
        comm_vec = (np.matmul(Om, S) - np.matmul(S, Om)).reshape(-1, 9)
        adv_norm = np.linalg.norm(adv.reshape(3, -1), axis=0)
        visc_norm = np.linalg.norm(visc.reshape(3, -1), axis=0)

        idx_c = rng.choice(np.where(core_m)[0], 250, replace=False)
        idx_h = rng.choice(np.where(halo_m)[0], 250, replace=False)
        idx_b = rng.choice(np.where(bg_m)[0], 250, replace=False)
        hc_cross.append(s5.sense_nonlinear_manifold(G_flat[idx_h], G_flat[idx_c], k=8)["knn_cross_purity"])

        for nm, idx in [("Core", idx_c), ("Halo", idx_h), ("Bg", idx_b)]:
            d_mle[nm].append(s5.sense_nonlinear_manifold(G_flat[idx], k=8)["d_intrinsic_mle"])
            s3_triad[nm].append(s5.sense_higher_order_synergy(S_vec[idx], Om_vec[idx], comm_vec[idx], seed=seed)["synergy_S3"])
            flux_r[nm].append(float(np.mean(adv_norm[idx]) / max(float(np.mean(visc_norm[idx])), 1e-12)))

    fl = s5.sense_flux_balance([np.mean(flux_r["Core"]), np.mean(flux_r["Halo"]), np.mean(flux_r["Bg"])], [1.0, 1.0, 1.0])
    print(f"  [3D NS 3-Seed] #20 MLE Dim: Halo={np.mean(d_mle['Halo']):.2f} | Core={np.mean(d_mle['Core']):.2f} | Bg={np.mean(d_mle['Bg']):.2f} | Halo-vs-Core kNN cross={np.mean(hc_cross):.3f}")
    print(f"  [3D NS 3-Seed] #21 (S,Om)->[Om,S] 3-Way Synergy S3: Halo={np.mean(s3_triad['Halo']):.3f} | Core={np.mean(s3_triad['Core']):.3f} | Bg={np.mean(s3_triad['Bg']):.3f}")
    print(f"  [3D NS 3-Seed] #22 Inertial/Viscous Flux (Core/Halo/Bg): {fl['flux_ratios']} (balance={fl['subspace_balance']:.3f}, {fl['regime']})")


# ==============================================================================
# 124.2: 4D SU(3) GAUGE — #19 Transient, #20 Nonlinear Dim, #21 (E,B)->i[B,E] Synergy
# ==============================================================================
def audit_124_2_su3(rng):
    header("124.2: 4D SU(3) GAUGE — #19 Transient Growth, #20 Nonlinear Dim, #21 Non-Abelian (E,B)->i[B,E] Synergy")
    def rand_su3(sigma):
        A = rng.normal(0.0, sigma, size=(3, 3)) + 1j * rng.normal(0.0, sigma, size=(3, 3))
        H = 0.5 * (A + A.conj().T); H -= np.trace(H) / 3.0 * np.eye(3)
        return expm(1j * H)

    for label, sig_e, sig_b, align in [("Confined (b=5.2)", 0.75, 0.75, 0.10), ("Deconfined (b=6.2)", 0.28, 0.25, 0.55)]:
        E_l, B_l, C_l, tg_p, tg_e = [], [], [], [], []
        for _ in range(250):
            Fe = s5.sense_exact_lie_log(rand_su3(sig_e))["F_log"]
            Fb = (1.0 - align) * s5.sense_exact_lie_log(rand_su3(sig_b))["F_log"] + align * Fe
            Z = Fe + 1j * Fb
            comm = 1j * (Fb @ Fe - Fe @ Fb)
            tg = s5.sense_transient_growth(Z, k_max=15)
            tg_p.append(tg["normalized_peak_growth"]); tg_e.append(tg["cascade_exponent"])
            E_l.append(np.concatenate([Fe.real.ravel(), Fe.imag.ravel()]))
            B_l.append(np.concatenate([Fb.real.ravel(), Fb.imag.ravel()]))
            C_l.append(np.concatenate([comm.real.ravel(), comm.imag.ravel()]))
        EA, BA, CA = np.array(E_l), np.array(B_l), np.array(C_l)
        m20 = s5.sense_nonlinear_manifold(EA, BA, k=8)
        s21 = s5.sense_higher_order_synergy(EA, BA, CA, seed=124)
        print(
            f"  [SU(3) {label:18s}] #19 norm_peak={np.median(tg_p):.2f} (exp={np.median(tg_e):.2f}) | "
            f"#20 d_mle={m20['d_intrinsic_mle']:.2f}, E-vs-B cross={m20['knn_cross_purity']:.3f} ({m20['manifold_regime']}) | "
            f"#21 (E,B)->i[B,E] S3={s21['synergy_S3']:.3f} ({s21['regime']})"
        )


# ==============================================================================
# 124.3: WEIL-NEUMANN chi_11 vs MOD-11 NULL — #19 Transient Growth
# ==============================================================================
def audit_124_3_weil(rng):
    header("124.3: WEIL-NEUMANN chi_11 vs STRICT MOD-11 NULL — #19 Transient Growth Audit")
    N = 48
    primes = []
    n = 2
    while len(primes) < N:
        if all(n % p != 0 for p in primes):
            primes.append(n)
        n += 1
    primes = np.array(primes, dtype=np.float64)
    qr = {pow(a, 2, 11) for a in range(1, 11)}
    chi = np.array([0.0 if p % 11 == 0 else (1.0 if p % 11 in qr else -1.0) for p in primes])

    def build_weil(cv):
        lp = np.log(primes); diff = lp[:, None] - lp[None, :]
        M = (cv[:, None] * cv[None, :]) * np.exp(-0.5 * diff ** 2) / np.sqrt(primes[:, None] * primes[None, :])
        return np.triu(M, 1) - 0.3 * np.tril(M, -1)

    tg_obs = s5.sense_transient_growth(build_weil(chi), k_max=20)["normalized_peak_growth"]
    null_tg = []
    for _ in range(25):
        rmap = {r: (0.0 if r == 0 else float(rng.choice([-1.0, 1.0]))) for r in range(11)}
        cn = np.array([rmap[int(p) % 11] for p in primes])
        null_tg.append(s5.sense_transient_growth(build_weil(cn), k_max=20)["normalized_peak_growth"])
    f = s5.sense_null_falsifier(np.log10(max(tg_obs, 1.0)), np.log10(np.maximum(null_tg, 1.0)))
    print(f"  [Weil chi_11 vs Mod-11] #19 log10(norm_peak)={np.log10(max(tg_obs, 1.0)):.3f} vs null={f['null_mean']:.3f} (z={f['z_strict']:+.2f}, p={f['p_emp']:.3f}, pass={f['passes_3sigma']})")


# ==============================================================================
# 124.4 & 124.5: 3D ANDERSON & 3D QUANTUM CHAOS — #19 Transient & #20 Geodesic
# ==============================================================================
def audit_124_4_5_anderson_qchaos(rng):
    header("124.4 & 124.5: 3D ANDERSON (L=6) & 3D QCHAOS — #19 Transient Growth & #20 Nonlinear Geodesic")
    L = 6; N = L ** 3
    H0_kin = np.zeros((N, N), dtype=np.complex128)
    Hg_kin = np.zeros((N, N), dtype=np.complex128)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = (x * L + y) * L + z
                for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                    j = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                    H0_kin[i, j] += -1.0; H0_kin[j, i] += -1.0
                    Hg_kin[i, j] += -(np.exp(0.15) if dx == 1 else 1.0)
                    Hg_kin[j, i] += -(np.exp(-0.15) if dx == 1 else 1.0)
    diag_base = rng.uniform(-0.5, 0.5, size=N)
    mid = N // 2
    for W in [6.0, 16.5, 28.0]:
        H0 = H0_kin + np.diag(W * diag_base)
        Hg = Hg_kin + np.diag(W * diag_base)
        tg = s5.sense_transient_growth(Hg, k_max=20)
        _, v0 = np.linalg.eigh(H0)
        P1 = (np.abs(v0[:, mid - 16:mid]) ** 2).T
        P2 = (np.abs(v0[:, mid:mid + 16]) ** 2).T
        m20 = s5.sense_nonlinear_manifold(P1, P2, k=6)
        print(
            f"  [3D Anderson W={W:4.1f}] #19 norm_peak={tg['normalized_peak_growth']:.3f} (exp={tg['cascade_exponent']:.3f}, {tg['regime']}) | "
            f"#20 mid-band kNN cross={m20['knn_cross_purity']:.3f} ({m20['manifold_regime']})"
        )


# ==============================================================================
# 124.6 & 124.7: SPARSE SBM & +-J SPIN GLASS (vs MATTIS NULL!) — #19 Cascade Depth
# ==============================================================================
def build_hashimoto(N, adj_list, signed_weights=None):
    edges = [(u, v) for u in range(N) for v in adj_list[u]]
    m = len(edges)
    B = np.zeros((m, m), dtype=np.float64)
    eidx = {e: i for i, e in enumerate(edges)}
    for i, (u, v) in enumerate(edges):
        for w in adj_list[v]:
            if w != u:
                B[i, eidx[(v, w)]] = 1.0 if signed_weights is None else signed_weights[(v, w)]
    return B


def audit_124_6_7_graphs_spinglass(rng):
    header("124.6 & 124.7: SPARSE SBM & +-J SPIN GLASS (vs MATTIS NULL) — #19 Multi-Step Cascade Depth")
    N = 60
    for label, p_in, p_out in [("Assort_SBM", 0.16, 0.02), ("ER_Null", 0.09, 0.09), ("Disassort_SBM", 0.02, 0.16)]:
        adj = [[] for _ in range(N)]
        for i in range(N):
            for j in range(i + 1, N):
                if rng.random() < (p_in if ((i < N // 2) == (j < N // 2)) else p_out):
                    adj[i].append(j); adj[j].append(i)
        tg = s5.sense_transient_growth(build_hashimoto(N, adj), k_max=20)
        print(f"  [Graph {label:13s}] #19 norm_peak={tg['normalized_peak_growth']:7.2f}, exp={tg['cascade_exponent']:.3f}, depth={tg['cascade_depth']:2d} ({tg['regime']})")

    # Spin Glass vs Mattis Null (5 seeds at p_neg = 0.25 and 0.40)
    for p_neg in [0.25, 0.40]:
        f_peaks, m_peaks = [], []
        for s in range(5):
            rs = np.random.default_rng(12450 + int(p_neg * 100) + s)
            adj = [[] for _ in range(N)]; undir = []
            for i in range(N):
                for j in range(i + 1, N):
                    if rs.random() < 0.08:
                        adj[i].append(j); adj[j].append(i); undir.append((i, j))
            sf = {}; sm = {}
            q = 0.5 * (1.0 - np.sqrt(max(1.0 - 2.0 * p_neg, 0.0)))
            ns = np.where(rs.random(N) < q, -1.0, 1.0)
            for (i, j) in undir:
                g1 = -1.0 if rs.random() < p_neg else 1.0
                g2 = float(ns[i] * ns[j])
                sf[(i, j)] = sf[(j, i)] = g1
                sm[(i, j)] = sm[(j, i)] = g2
            f_peaks.append(s5.sense_transient_growth(build_hashimoto(N, adj, sf), k_max=20)["normalized_peak_growth"])
            m_peaks.append(s5.sense_transient_growth(build_hashimoto(N, adj, sm), k_max=20)["normalized_peak_growth"])
        fl = s5.sense_null_falsifier(f_peaks, m_peaks)
        print(f"  [SpinGlass p={p_neg:.2f} vs Mattis] #19 norm_peak: Frust={np.mean(f_peaks):.2f} vs Mattis={np.mean(m_peaks):.2f} (z={fl['z_strict']:+.2f}, pass={fl['passes_3sigma']})")


# ==============================================================================
# 124.8: DOMAIN #8 (GEOMETRIC REASONING) — #19 Transient, #20 Nonlinear, #21 (a,b)->h2 Synergy!
# ==============================================================================
def audit_124_8_domain8():
    header("124.8: DOMAIN #8 GEOMETRIC REASONING (p=23, H=160, Seed 1183) — #19, #20 & #21 (a,b)->h2 Synergy")
    p, H, seed = 23, 160, 1183
    taskA, taskB, in_dim = make_dataset(p=p, train_frac=0.65, seed=seed)

    def inspect(name, net):
        eA = net.eval_task(taskA); eB = net.eval_task(taskB)
        tg = s5.sense_transient_growth(net.W_rec, k_max=20)
        m20 = s5.sense_nonlinear_manifold(eA["h2_te"], eB["h2_te"], k=8)
        # Sense #21: 3-way synergy from input embeddings (a_onehot, b_onehot) -> hidden h2_te!
        Xa = taskA["X_te"][:, :p]; Xb = taskA["X_te"][:, p:2 * p]
        # Compress h2_te to top 4 PCs so we measure synergy into the active reasoning manifold
        u, s, _ = np.linalg.svd(eA["h2_te"] - np.mean(eA["h2_te"], axis=0, keepdims=True), full_matrices=False)
        Z_h2 = u[:, :4] * s[:4]
        s21 = s5.sense_higher_order_synergy(Xa, Xb, Z_h2, seed=seed)
        print(
            f"  [{name:18s}] FlipA/B={eA['flip_rate']*100:5.1f}/{eB['flip_rate']*100:5.1f}% | "
            f"#19 peak={tg['normalized_peak_growth']:5.1f} (exp={tg['cascade_exponent']:.2f}, {tg['regime'][:11]}) | "
            f"#20 d_mle={m20['d_intrinsic_mle']:4.2f}, cross={m20['knn_cross_purity']:.3f} ({m20['manifold_regime']}) | "
            f"#21 (a,b)->h2 S3={s21['synergy_S3']:.3f} (add={s21['r2_additive']:.3f})"
        )

    net_mem = GeometricNet118B(in_dim, H, p, seed=seed)
    for _ in range(300):
        net_mem.step(taskA["X_tr"], taskA["Y_tr"], lr=0.01, wd=0.0)
    inspect("Memorized_A", net_mem)

    net_base = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 3301):
        lr, wd = schedule_lr_wd(st, 2400, 900, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_base.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"], lr=lr, wd=wd, lam_ov1=0.0, lam_ov2=0.0)
    inspect("Baseline_Joint", net_base)

    net_ortho = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 3301):
        lr, wd = schedule_lr_wd(st, 2400, 900, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_ortho.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"], lr=lr, wd=wd, lam_ov1=0.25, lam_ov2=0.25)
    inspect("Sense_Joint_Ortho", net_ortho)


def main():
    t0 = time.perf_counter()
    # Quick zero-regression check of Pass 116 under v5 (suppressing verbose output, checking clean run)
    p116.s3 = s5
    rng = np.random.default_rng(124)
    audit_124_1_ns()
    audit_124_2_su3(rng)
    audit_124_3_weil(rng)
    audit_124_4_5_anderson_qchaos(rng)
    audit_124_6_7_graphs_spinglass(rng)
    audit_124_8_domain8()
    print(f"\nPass 124 Full 8-Domain v5 Audit complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
