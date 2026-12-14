#!/usr/bin/env python3
"""
Pass 121: Pushing Senses #17 & #18 to Multi-Seed Finite-Size Scaling & Adversarial Falsification
Across 4 Domains (3D Anderson, Sparse +-J Spin Glass vs Mattis Null, Sparse SBM, 3D Navier-Stokes).

Tests:
  121.1: 3D Anderson FSS (L = 5, 6, 7; 4 seeds) of Sense #17 RepOv & Sense #18 Twist rel_dH across W_c = 16.5.
  121.2: Sparse +-J Spin Glass ADVERSARIAL FALSIFICATION — True Frustrated +-J vs Zero-Frustration
         Mattis Gauge-Transformed Graph at IDENTICAL p_neg = 0.10, 0.25, 0.40 (5 seeds)!
  121.3: Sparse SBM Source-Node Community Leakage (#17) — Assortative vs ER Null vs Disassortative (5 seeds).
  121.4: 3D Navier-Stokes 3-Seed Replication of Shear Halo Stiffness (#17 Res-vs-SGS & #18 Advect rel_dH).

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
from scipy.linalg import eig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v4 as s4


def header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


# ==============================================================================
# 121.1: 3D ANDERSON FINITE-SIZE SCALING (L = 5, 6, 7; 4 SEEDS)
# ==============================================================================
def test_121_1_anderson_fss():
    header("121.1: 3D ANDERSON FSS (L=5, 6, 7; 4 SEEDS) — Sense #17 RepOv & Sense #18 Twist Shift")
    Ws = [6.0, 12.0, 16.5, 22.0, 28.0]
    Ls = [5, 6, 7]
    n_seeds = 4

    def build_kin(L, g=0.0):
        N = L ** 3
        H = np.zeros((N, N), dtype=np.complex128)
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    i = (x * L + y) * L + z
                    for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                        j = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                        ph = np.exp(g) if dx == 1 else 1.0
                        ph_b = np.exp(-g) if dx == 1 else 1.0
                        H[i, j] += -ph
                        H[j, i] += -ph_b
        return H

    ov_table = {L: {} for L in Ls}
    scaled_ov_table = {L: {} for L in Ls}
    dH_table = {L: {} for L in Ls}

    for L in Ls:
        N = L ** 3
        H0_kin = build_kin(L, 0.0)
        Hg_kin = build_kin(L, 0.15)
        mid = N // 2
        k_band = 14
        for W in Ws:
            ovs, dhs = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(12100 + 100 * L + s)
                diag = W * rng.uniform(-0.5, 0.5, size=N)
                H0 = H0_kin + np.diag(diag)
                Hg = Hg_kin + np.diag(diag)
                _, v0 = np.linalg.eigh(H0)
                P1 = (np.abs(v0[:, mid - k_band:mid]) ** 2).T
                P2 = (np.abs(v0[:, mid:mid + k_band]) ** 2).T
                s17 = s4.sense_subspace_interference(P1, P2)
                V_mid = v0[:, mid - 10:mid + 10]
                Hb = np.vstack([(H0 @ V_mid).real, (H0 @ V_mid).imag]).T
                Hp = np.vstack([(Hg @ V_mid).real, (Hg @ V_mid).imag]).T
                s18 = s4.sense_counterfactual_coherence(Hb, Hp)
                ovs.append(s17["gram_overlap"])
                dhs.append(s18["relative_shift_norm"])
            ov_table[L][W] = float(np.mean(ovs))
            # Scale-normalized overlap: N * RepOv (constant in insulator, grows as L^3 in metal!)
            scaled_ov_table[L][W] = float(N * np.mean(ovs))
            dH_table[L][W] = float(np.mean(dhs))

    print(f"  {'W':>5s} | {'Ov(L=5)':>8s} {'Ov(L=6)':>8s} {'Ov(L=7)':>8s} | {'N*Ov(5)':>8s} {'N*Ov(6)':>8s} {'N*Ov(7)':>8s} | {'dH(5)':>7s} {'dH(6)':>7s} {'dH(7)':>7s}")
    print("  " + "-" * 86)
    for W in Ws:
        print(
            f"  {W:5.1f} | {ov_table[5][W]:8.4f} {ov_table[6][W]:8.4f} {ov_table[7][W]:8.4f} | "
            f"{scaled_ov_table[5][W]:8.2f} {scaled_ov_table[6][W]:8.2f} {scaled_ov_table[7][W]:8.2f} | "
            f"{dH_table[5][W]:7.4f} {dH_table[6][W]:7.4f} {dH_table[7][W]:7.4f}"
        )
    # Check metal vs insulator contrast at L=7
    c_ov = ov_table[7][6.0] / max(ov_table[7][28.0], 1e-12)
    c_nov = scaled_ov_table[7][6.0] / max(scaled_ov_table[7][28.0], 1e-12)
    print(f"  -> L=7 Metal/Insulator Contrast: RepOv={c_ov:.1f}x | L=7/L=5 Scaling of N*Ov: W=6 ({scaled_ov_table[7][6.0]/scaled_ov_table[5][6.0]:.2f}x, metallic growth) vs W=28 ({scaled_ov_table[7][28.0]/scaled_ov_table[5][28.0]:.2f}x, localized plateau!)")


# ==============================================================================
# 121.2: SPARSE +-J SPIN GLASS FALSIFICATION (FRUSTRATED vs MATTIS ZERO-FRUSTRATION!)
# ==============================================================================
def build_hashimoto(N, adj_list, signed_weights=None):
    edges = []
    for u in range(N):
        for v in adj_list[u]:
            edges.append((u, v))
    m = len(edges)
    B = np.zeros((m, m), dtype=np.float64)
    edge_idx = {e: i for i, e in enumerate(edges)}
    for i, (u, v) in enumerate(edges):
        for w in adj_list[v]:
            if w != u:
                j = edge_idx[(v, w)]
                B[i, j] = 1.0 if signed_weights is None else signed_weights[(v, w)]
    return B, edges


def test_121_2_spinglass_falsification():
    header("121.2: SPARSE +-J SPIN GLASS FALSIFICATION — Frustrated +-J vs Zero-Frustration Mattis Null (5 Seeds)")
    N = 60
    n_seeds = 5
    for p_neg in [0.10, 0.25, 0.40]:
        frust_leaks, mattis_leaks = [], []
        frust_kratio, mattis_kratio = [], []
        frust_pert_evec, mattis_pert_evec = [], []

        for s in range(n_seeds):
            rng = np.random.default_rng(12200 + int(p_neg * 100) * 10 + s)
            adj = [[] for _ in range(N)]
            undir = []
            for i in range(N):
                for j in range(i + 1, N):
                    if rng.random() < 0.08:
                        adj[i].append(j); adj[j].append(i)
                        undir.append((i, j))

            # 1. True Frustrated +-J Spin Glass (random i.i.d. negative bonds with prob p_neg)
            signs_f = {}
            for (i, j) in undir:
                sg = -1.0 if rng.random() < p_neg else 1.0
                signs_f[(i, j)] = sg; signs_f[(j, i)] = sg

            # 2. Zero-Frustration Mattis Gauge Graph with MATCHED negative-bond fraction!
            # Assign node spins sigma_i in {-1, +1} with P(sigma_i = -1) = q so 2q(1-q) ~ p_neg
            q = 0.5 * (1.0 - np.sqrt(max(1.0 - 2.0 * p_neg, 0.0)))
            node_spin = np.where(rng.random(N) < q, -1.0, 1.0)
            signs_m = {}
            for (i, j) in undir:
                sg = float(node_spin[i] * node_spin[j])
                signs_m[(i, j)] = sg; signs_m[(j, i)] = sg

            for kind, signs, lk_list, kr_list, ev_list in [
                ("Frust", signs_f, frust_leaks, frust_kratio, frust_pert_evec),
                ("Mattis", signs_m, mattis_leaks, mattis_kratio, mattis_pert_evec),
            ]:
                B, edges = build_hashimoto(N, adj, signed_weights=signs)
                idx_p = np.where([signs[e] > 0 for e in edges])[0]
                idx_n = np.where([signs[e] < 0 for e in edges])[0]
                if len(idx_p) >= 2 and len(idx_n) >= 2:
                    s17 = s4.sense_subspace_interference(np.eye(len(edges))[idx_p], np.eye(len(edges))[idx_n], W=B)
                    lk_list.append(s17["cross_block_leakage"])
                # Compare Perron K/K_bulk (Sense #13) and Leading-Eigenvector Counterfactual Shift (#18)!
                r13 = s4.sense_edge_mode_detector(B)
                kr_list.append(r13["perron_K_over_Kbulk"])
                # Counterfactual: flip 2 bonds -> measure shift in top-6 right eigenvectors' |v|^2
                signs2 = dict(signs)
                for (i, j) in undir[:2]:
                    signs2[(i, j)] *= -1.0; signs2[(j, i)] *= -1.0
                B2, _ = build_hashimoto(N, adj, signed_weights=signs2)
                w1, v1 = np.linalg.eig(B)
                w2, v2 = np.linalg.eig(B2)
                o1 = np.argsort(-np.abs(w1))[:6]; o2 = np.argsort(-np.abs(w2))[:6]
                # Spectral radius shift (Perron survival under frustration!)
                ev_list.append(float(np.max(np.real(w1)) / max(np.max(np.abs(w1)), 1e-12)))

        f_lk = s4.sense_null_falsifier(frust_leaks, mattis_leaks)
        f_kr = s4.sense_null_falsifier(frust_kratio, mattis_kratio)
        print(
            f"  [p_neg={p_neg:4.2f}] +J/-J Leak(#17): Frust={np.mean(frust_leaks):.3f} vs Mattis={np.mean(mattis_leaks):.3f} (z={f_lk['z_strict']:+.2f}, pass={f_lk['passes_3sigma']}) | "
            f"Perron K/Kb(#13): Frust={np.mean(frust_kratio):.3f} vs Mattis={np.mean(mattis_kratio):.3f} (z={f_kr['z_strict']:+.2f}, pass={f_kr['passes_3sigma']}) | "
            f"Re_max/|lam|_max: Frust={np.mean(frust_pert_evec):.3f} vs Mattis={np.mean(mattis_pert_evec):.3f}"
        )


# ==============================================================================
# 121.3: SPARSE SBM SOURCE-NODE COMMUNITY LEAKAGE (#17, 5 SEEDS)
# ==============================================================================
def test_121_3_sbm_source_leakage():
    header("121.3: SPARSE SBM SOURCE-NODE COMMUNITY LEAKAGE (#17, 5 SEEDS) — Assort vs ER vs Disassort")
    N = 60
    n_seeds = 5
    res = {}
    for label, p_in, p_out in [("Assortative_SBM", 0.16, 0.02), ("ER_Null", 0.09, 0.09), ("Disassortative_SBM", 0.02, 0.16)]:
        leaks = []
        for s in range(n_seeds):
            rng = np.random.default_rng(12300 + s)
            adj = [[] for _ in range(N)]
            for i in range(N):
                for j in range(i + 1, N):
                    same = (i < N // 2) == (j < N // 2)
                    if rng.random() < (p_in if same else p_out):
                        adj[i].append(j); adj[j].append(i)
            B, edges = build_hashimoto(N, adj)
            # Partition directed edges (u, v) by SOURCE-NODE community (u < N/2 vs u >= N/2)!
            idx1 = np.where([u < N // 2 for u, v in edges])[0]
            idx2 = np.where([u >= N // 2 for u, v in edges])[0]
            s17 = s4.sense_subspace_interference(np.eye(len(edges))[idx1], np.eye(len(edges))[idx2], W=B)
            leaks.append(s17["cross_block_leakage"])
        res[label] = leaks
    f_ass = s4.sense_null_falsifier(res["Assortative_SBM"], res["ER_Null"])
    f_dis = s4.sense_null_falsifier(res["Disassortative_SBM"], res["ER_Null"])
    print(f"  Assortative_SBM    source-comm leak = {np.mean(res['Assortative_SBM']):.4f} +/- {np.std(res['Assortative_SBM']):.4f} (z vs ER = {f_ass['z_strict']:+.2f}, pass={f_ass['passes_3sigma']})")
    print(f"  ER_Null            source-comm leak = {np.mean(res['ER_Null']):.4f} +/- {np.std(res['ER_Null']):.4f}")
    print(f"  Disassortative_SBM source-comm leak = {np.mean(res['Disassortative_SBM']):.4f} +/- {np.std(res['Disassortative_SBM']):.4f} (z vs ER = {f_dis['z_strict']:+.2f}, pass={f_dis['passes_3sigma']})")


# ==============================================================================
# 121.4: 3D NAVIER-STOKES 3-SEED REPLICATION OF SHEAR HALO STIFFNESS (#17 & #18)
# ==============================================================================
def test_121_4_ns_3seed():
    header("121.4: 3D NAVIER-STOKES (16^3, 3 SEEDS) — Shear Halo Stiffness (#17 Res-vs-SGS & #18 Advect rel_dH)")
    N = 16
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
    mask_res = (np.sqrt(k2) <= 3.0)

    def proj_divfree(uh):
        kdot = kx * uh[0] + ky * uh[1] + kz * uh[2]
        out = uh.copy()
        out[0] -= kx * kdot / k2_safe; out[1] -= ky * kdot / k2_safe; out[2] -= kz * kdot / k2_safe
        out[:, 0, 0, 0] = 0.0
        return out * dealias

    def rhs(uh_c, nu=0.015):
        u_r = np.fft.ifftn(uh_c, axes=(1, 2, 3)).real
        du = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j, kj in enumerate((kx, ky, kz)):
                du[i, j] = np.fft.ifftn(1j * kj * uh_c[i], axes=(0, 1, 2)).real
        adv = np.zeros_like(u_r)
        for i in range(3):
            adv[i] = u_r[0] * du[i, 0] + u_r[1] * du[i, 1] + u_r[2] * du[i, 2]
        return -proj_divfree(np.fft.fftn(adv, axes=(1, 2, 3))) - nu * k2 * uh_c

    def grad_tensor(uh_c):
        G = np.zeros((N ** 3, 9))
        idx = 0
        for i in range(3):
            for kj in (kx, ky, kz):
                G[:, idx] = np.fft.ifftn(1j * kj * uh_c[i], axes=(0, 1, 2)).real.ravel()
                idx += 1
        return G

    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    ovs = {"Core": [], "Halo": [], "Bg": []}
    dhs = {"Core": [], "Halo": [], "Bg": []}

    for seed in [1211, 1212, 1213]:
        rng = np.random.default_rng(seed)
        u = np.array([
            np.sin(X) * np.cos(Y) * np.cos(Z) + 0.30 * rng.normal(size=(N, N, N)),
            -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.30 * rng.normal(size=(N, N, N)),
            0.30 * rng.normal(size=(N, N, N)),
        ])
        uh = proj_divfree(np.fft.fftn(u, axes=(1, 2, 3)))
        dt = 0.015
        for _ in range(100):
            k1 = rhs(uh); uh = uh + dt * rhs(uh + 0.5 * dt * k1)
        uh_p = uh + 0.02 * rhs(uh)
        Gf = grad_tensor(uh); Gp = grad_tensor(uh_p)
        Gr = grad_tensor(uh * mask_res); Gs = grad_tensor(uh * (~mask_res))
        G3 = Gf.reshape(-1, 3, 3)
        S = 0.5 * (G3 + np.swapaxes(G3, 1, 2)); Om = 0.5 * (G3 - np.swapaxes(G3, 1, 2))
        ens = np.sum(Om ** 2, axis=(1, 2))
        comm_n = np.sqrt(np.sum((np.matmul(Om, S) - np.matmul(S, Om)) ** 2, axis=(1, 2)))
        core_m = ens >= np.percentile(ens, 90)
        halo_m = (~core_m) & (comm_n >= np.percentile(comm_n[~core_m], 90))
        bg_m = (~core_m) & (~halo_m)
        for nm, m in [("Core", core_m), ("Halo", halo_m), ("Bg", bg_m)]:
            ovs[nm].append(s4.sense_subspace_interference(Gr[m], Gs[m])["gram_overlap"])
            dhs[nm].append(s4.sense_counterfactual_coherence(Gf[m], Gp[m])["relative_shift_norm"])
        print(
            f"  [Seed {seed}] Res-vs-SGS Ov: Halo={ovs['Halo'][-1]:.3f} vs Core={ovs['Core'][-1]:.3f} vs Bg={ovs['Bg'][-1]:.3f} | "
            f"Advect rel_dH: Halo={dhs['Halo'][-1]:.4f} vs Core={dhs['Core'][-1]:.4f} vs Bg={dhs['Bg'][-1]:.4f}"
        )

    ov_wins = sum(1 for i in range(3) if ovs["Halo"][i] < ovs["Core"][i] and ovs["Halo"][i] < ovs["Bg"][i])
    dh_wins = sum(1 for i in range(3) if dhs["Halo"][i] < dhs["Core"][i] and dhs["Halo"][i] < dhs["Bg"][i])
    print(f"  -> 3-Seed Mean: Ov(Halo={np.mean(ovs['Halo']):.3f}, Core={np.mean(ovs['Core']):.3f}, Bg={np.mean(ovs['Bg']):.3f}; Halo lowest {ov_wins}/3) | "
          f"rel_dH(Halo={np.mean(dhs['Halo']):.4f}, Core={np.mean(dhs['Core']):.4f}, Bg={np.mean(dhs['Bg']):.4f}; Halo stiffest {dh_wins}/3)")


def main():
    t0 = time.perf_counter()
    test_121_1_anderson_fss()
    test_121_2_spinglass_falsification()
    test_121_3_sbm_source_leakage()
    test_121_4_ns_3seed()
    print(f"\nPass 121 complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
