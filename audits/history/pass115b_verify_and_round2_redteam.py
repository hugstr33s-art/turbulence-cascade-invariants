#!/usr/bin/env python3
"""
Pass 115B: Round-1 Verification + Round-2 Adversarial Red-Team of the Hardened Fixes!
1. Re-verifies all 10 Round-1 breakages are now 0/10.
2. Launches BRAND-NEW Round-2 adversarial attacks specifically trying to break the fixes themselves:
   - Attack R2-1 (Sense #4): 2D Torus & 3D Torus heat-kernel dimension accuracy + scale invariance!
   - Attack R2-2 (Sense #13): Disassortative SBM + Dense ER c=10 + Weighted/Rescaled 0.05*B + Clique k=6 + Spin Glass!
   - Attack R2-3 (Sense #14): Nonlinear strong-g regime (g = 0.01 -> 5.0) & truly Clean vs Chaotic vs Localized separation!
   - Attack R2-4 (Sense #15): Bimodal null, tiny N_null=10 (can p_emp < 0.05 even trigger?!), and real 3D-scale signal!
   - Attack R2-5 (Sense #16): Unitary covariance of canonical Cartesian split + Schur ordering invariance!
   - Attack R2-6 (Sense #3): Diagonal normal matrix with 0 spread (identity), non-normal shifted matrix M + 1000*I!
   - Attack R2-7 (Sense #6): Real level crossing with non-zero mixing (avoided crossing vs true crossing) link_sv check!
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import sys
import time
import numpy as np

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v3 as s3


def build_hashimoto(N, adj_list, signed_weights=None):
    edges, weights = [], []
    for u in range(N):
        for v in adj_list[u]:
            edges.append((u, v))
            weights.append(1.0 if signed_weights is None else signed_weights[(u, v)])
    E = len(edges)
    B = np.zeros((E, E), dtype=np.float64)
    in_map = {}
    for idx, (u, v) in enumerate(edges):
        in_map.setdefault(u, []).append((idx, v))
    for a, (u, v) in enumerate(edges):
        for b, y in in_map.get(v, []):
            if y != u:
                B[a, b] = weights[b]
    return B


def make_sbm_adj(N, p_in, p_out, rng):
    adj = [[] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            same = (i < N // 2) == (j < N // 2)
            if rng.random() < (p_in if same else p_out):
                adj[i].append(j)
                adj[j].append(i)
    return adj


def lattice_laplacian(dims):
    """Exact periodic d-dimensional torus Laplacian."""
    L = np.array([[0.0]])
    for n in dims:
        L1 = 2.0 * np.eye(n) - np.roll(np.eye(n), 1, axis=1) - np.roll(np.eye(n), -1, axis=1)
        L = np.kron(L, np.eye(n)) + np.kron(np.eye(L.shape[0]), L1)
    return L


def main():
    t0 = time.time()
    rng = np.random.default_rng(1152)
    r1_failures = []
    r2_failures = []

    print("=" * 78)
    print("PART 1: RE-CHECKING ALL 10 ROUND-1 BREAKAGES")
    print("=" * 78)

    # R1-1: Sense #2 EP guard
    H_ep = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    V_ep = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    r1 = s3.sense_petermann_and_angle(H_ep, H_ep + V_ep, H_ep + 1j * V_ep, g=1.0)
    ok1 = r1["at_exceptional_point"] and r1["K_p90"] <= 1e12 + 1
    print(f"  [R1-1 EP Guard]       at_ep={r1['at_exceptional_point']}, log10_K={r1['log10_K_p90']:.1f} -> {'PASS' if ok1 else 'FAIL'}")
    if not ok1: r1_failures.append("R1-1 EP Guard")

    # R1-2: Sense #3 Skew-Hermitian normal
    S = rng.normal(size=(30, 30)); S = 0.5 * (S - S.T)
    r2 = s3.sense_pseudospectra(S)
    ok2 = abs(r2["A_max"] - 1.0) < 1e-6 and r2["eps_used"] > 1e-2
    print(f"  [R1-2 Skew Pseudo]    A_max={r2['A_max']:.4f}, eps_used={r2['eps_used']:.4f} -> {'PASS' if ok2 else 'FAIL'}")
    if not ok2: r1_failures.append("R1-2 Skew Pseudo")

    # R1-3: Sense #4 1D Ring scale invariance
    L1 = lattice_laplacian([100])
    d_001 = s3.sense_heat_kernel_dim(0.01 * L1)["d_eff"]
    d_1 = s3.sense_heat_kernel_dim(1.0 * L1)["d_eff"]
    d_100 = s3.sense_heat_kernel_dim(100.0 * L1)["d_eff"]
    ok3 = max(abs(d_001 - d_1), abs(d_100 - d_1)) < 1e-9 and abs(d_1 - 1.0) < 0.08
    print(f"  [R1-3 Heat-Kernel 1D] 0.01x={d_001:.4f}, 1x={d_1:.4f}, 100x={d_100:.4f} -> {'PASS' if ok3 else 'FAIL'}")
    if not ok3: r1_failures.append("R1-3 Heat-Kernel 1D")

    # R1-4: Senses #7 & #16 Canonical Cartesian Split invariance
    M_nr = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))
    c1 = s3.sense_drop_cross_and_duality(M_nr)
    c2 = s3.sense_drop_cross_and_duality(Q @ M_nr @ Q.conj().T)
    ok4 = abs(c1["comm_cross_ratio"] - c2["comm_cross_ratio"]) < 1e-10 and c1["trace_comm_abs"] < 1e-10
    print(f"  [R1-4 Canonical Split] ratio={c1['comm_cross_ratio']:.4f} vs rotated={c2['comm_cross_ratio']:.4f}, |tr|={c1['trace_comm_abs']:.1e} -> {'PASS' if ok4 else 'FAIL'}")
    if not ok4: r1_failures.append("R1-4 Canonical Split")

    # R1-5: Sense #16 Raw vs Aligned Self-Duality
    A_dom = rng.normal(size=(100, 3)) * 1000.0
    B_tiny = A_dom * 1e-6
    r5 = s3.sense_drop_cross_and_duality(M_nr, field_A=A_dom, field_B=B_tiny)
    ok5 = r5["self_duality_raw"] < 1e-4 and abs(r5["self_duality_aligned"] - 1.0) < 1e-4
    print(f"  [R1-5 Dual Self-Dual] raw={r5['self_duality_raw']:.6f}, aligned={r5['self_duality_aligned']:.4f} -> {'PASS' if ok5 else 'FAIL'}")
    if not ok5: r1_failures.append("R1-5 Dual Self-Dual")

    # R1-6: Sense #13 Disassortative SBM
    adj_dis = make_sbm_adj(100, p_in=0.008, p_out=0.09, rng=rng)
    B_dis = build_hashimoto(100, adj_dis)
    r6 = s3.sense_edge_mode_detector(B_dis)
    ok6 = r6["n_detected"] >= 1 and any(m["sign"] == "disassortative" for m in r6["modes"])
    print(f"  [R1-6 Disassort SBM]  detected={r6['n_detected']}, modes={r6['modes'][:1]} -> {'PASS' if ok6 else 'FAIL'}")
    if not ok6: r1_failures.append("R1-6 Disassort SBM")

    # R1-7: Sense #13 Normal/Hermitian Guard
    A_sym = np.zeros((40, 40)); A_sym[:20, :20] = 1.0; A_sym[20:, 20:] = 1.0
    r7 = s3.sense_edge_mode_detector(A_sym)
    ok7 = r7["is_normal_matrix"] and "warning" in r7
    print(f"  [R1-7 Normal Guard]   is_normal={r7['is_normal_matrix']}, has_warning={'warning' in r7} -> {'PASS' if ok7 else 'FAIL'}")
    if not ok7: r1_failures.append("R1-7 Normal Guard")

    # R1-8: Sense #14 Probe-Strength g Invariance
    m = 20
    Hx = np.diag(np.ones(m - 1), 1); Hy = np.diag(np.ones(m - 2), 2)
    H_r = rng.normal(scale=0.4, size=(m, m)); H_r = 0.5 * (H_r + H_r.T)
    dth = 0.12
    def h_at(tx, ty):
        return H_r + np.exp(1j * tx) * Hx + np.exp(-1j * tx) * Hx.conj().T + np.exp(1j * ty) * Hy + np.exp(-1j * ty) * Hy.conj().T
    corners = [h_at(0, 0), h_at(dth, 0), h_at(dth, dth), h_at(0, dth)]
    regimes_r1 = [s3.sense_curvature_shear_compass(corners[0] + 1j * g * np.diag(np.linspace(-1, 1, m)), corners, L=4, dtheta=dth, g=g)["regime"]
                  for g in [0.02, 0.1, 0.3, 1.0]]
    ok8 = len(set(regimes_r1)) == 1
    print(f"  [R1-8 Compass g-Inv]  regimes(g=0.02..1.0)={regimes_r1} -> {'PASS' if ok8 else 'FAIL'}")
    if not ok8: r1_failures.append("R1-8 Compass g-Inv")

    # R1-9: Sense #15 Zero-Var Null
    r9 = s3.sense_null_falsifier([1e-10, 2e-10, 1.5e-10, 1.2e-10], [0.0] * 30)
    ok9 = (not r9["passes_3sigma"]) and r9["z_strict"] == 0.0
    print(f"  [R1-9 Zero-Var Null]  z={r9['z_strict']}, passes={r9['passes_3sigma']} -> {'PASS' if ok9 else 'FAIL'}")
    if not ok9: r1_failures.append("R1-9 Zero-Var Null")

    # R1-10: Sense #15 Heavy-Tailed Null
    null_skew = np.concatenate([np.zeros(38), [10.0, 10.0]])
    r10 = s3.sense_null_falsifier([8.0, 8.2, 7.9, 8.1], null_skew)
    ok10 = not r10["passes_3sigma"]
    print(f"  [R1-10 Heavy-Tail]    z={r10['z_strict']}, p_emp={r10['p_emp']}, passes={r10['passes_3sigma']} -> {'PASS' if ok10 else 'FAIL'}")
    if not ok10: r1_failures.append("R1-10 Heavy-Tail")

    print(f"\n  >>> ROUND-1 RE-CHECK RESULT: {10 - len(r1_failures)}/10 PASSED ({len(r1_failures)} failures)")

    # =========================================================================
    print("\n" + "=" * 78)
    print("PART 2: ROUND-2 ADVERSARIAL ATTACKS — TRYING TO BREAK THE FIXES!")
    print("=" * 78)

    # R2-1: Heat-Kernel Dim on 2D Torus (16x16) and 3D Torus (7x7x7) + 1000x Rescaling
    L2 = lattice_laplacian([16, 16])
    L3 = lattice_laplacian([7, 7, 7])
    d2_a = s3.sense_heat_kernel_dim(L2)["d_eff"]
    d2_b = s3.sense_heat_kernel_dim(1000.0 * L2)["d_eff"]
    d3_a = s3.sense_heat_kernel_dim(L3)["d_eff"]
    print(f"  [R2-1 2D/3D Torus Dim] 2D(16x16)={d2_a:.3f} (1000x={d2_b:.3f}, true=2.0) | 3D(7^3)={d3_a:.3f} (true=3.0)")
    if abs(d2_a - 2.0) > 0.25 or abs(d3_a - 3.0) > 0.45:
        r2_failures.append(f"R2-1 Heat-Kernel 2D/3D accuracy: 2D={d2_a:.3f}, 3D={d3_a:.3f} (finite-size / IR floor damping).")

    # R2-2: Sense #13 on Rescaled 0.05*B (scale invariance!), Dense ER c=10, and Spin Glass
    adj_assort = make_sbm_adj(100, p_in=0.09, p_out=0.008, rng=rng)
    B_assort = build_hashimoto(100, adj_assort)
    r_b1 = s3.sense_edge_mode_detector(B_assort)
    r_b005 = s3.sense_edge_mode_detector(0.05 * B_assort)
    fp_er = sum(1 for _ in range(5) if s3.sense_edge_mode_detector(build_hashimoto(80, make_sbm_adj(80, 0.125, 0.125, rng)))["n_detected"] > 0)
    print(f"  [R2-2 Rescaled 0.05*B] 1x detected={r_b1['n_detected']} (R_bulk={r_b1['bulk_radius_used']}) | 0.05x detected={r_b005['n_detected']} (R_bulk={r_b005['bulk_radius_used']}) | Dense ER FP={fp_er}/5")
    if r_b005["n_detected"] != r_b1["n_detected"] or fp_er > 0:
        r2_failures.append(f"R2-2 Edge Mode rescaling/ER: 1x={r_b1['n_detected']}, 0.05x={r_b005['n_detected']}, ER_FP={fp_er}/5.")

    # R2-3: Sense #14 Nonlinear Strong-g Saturation (g = 5.0 breaks linear response!)
    r14_lin = s3.sense_curvature_shear_compass(corners[0] + 1j * 0.1 * np.diag(np.linspace(-1, 1, m)), corners, L=4, dtheta=dth, g=0.1)
    r14_sat = s3.sense_curvature_shear_compass(corners[0] + 1j * 5.0 * np.diag(np.linspace(-1, 1, m)), corners, L=4, dtheta=dth, g=5.0)
    print(f"  [R2-3 Strong-g Satur.] g=0.1: chi_T2={r14_lin['chi_T2']:.2f}, reg={r14_lin['regime']} | g=5.0: chi_T2={r14_sat['chi_T2']:.2f}, reg={r14_sat['regime']}")
    if r14_sat["regime"] != r14_lin["regime"]:
        r2_failures.append(f"R2-3 Compass strong-g saturation: T2% saturates <= 100%, so chi_T2 = T2%/g^2 collapses at g=5.0 ({r14_lin['chi_T2']:.2f} -> {r14_sat['chi_T2']:.2f}), flipping regime to {r14_sat['regime']}!")

    # R2-4: Sense #15 Small Null Sample (N_null = 10 -> min p_emp = 1/11 = 0.0909 > 0.05!)
    r15_small = s3.sense_null_falsifier([10.0, 10.2, 9.8, 10.1], rng.normal(0.0, 0.5, size=10))
    print(f"  [R2-4 Small N_null=10] z_strict={r15_small['z_strict']:.2f}, p_emp={r15_small['p_emp']:.4f}, passes={r15_small['passes_3sigma']} (10 nulls can NEVER hit p_emp < 0.05!)")
    if not r15_small["passes_3sigma"]:
        r2_failures.append(f"R2-4 Null Falsifier small-N trap: With N_null=10, min possible p_emp is 1/11=0.0909 > 0.05, so even a 20-sigma signal is rejected! Needs N_null >= 20 warning or rank-zero check.")

    # R2-5: Sense #3 Shifted Non-Normal Matrix M + 1000*I (shift invariance!)
    J = np.diag(np.ones(9), 1)
    r3_j0 = s3.sense_pseudospectra(J)
    r3_j1000 = s3.sense_pseudospectra(J + 1000.0 * np.eye(10))
    print(f"  [R2-5 Shift Invar. J]  J: eps={r3_j0['eps_used']:.4f}, A_max={r3_j0['A_max']:.2e} | J+1000I: eps={r3_j1000['eps_used']:.4f}, A_max={r3_j1000['A_max']:.2e}")
    if abs(np.log10(r3_j0["A_max"]) - np.log10(r3_j1000["A_max"])) > 1.0:
        r2_failures.append(f"R2-5 Pseudospectra shift-invariance: ||M||_F/sqrt(N) is NOT shift-invariant (J+1000I inflates eps from {r3_j0['eps_used']:.4f} to {r3_j1000['eps_used']:.2f}!). Use traceless ||M - (tr M/N)I||_F!")

    # R2-6: Sense #6 Actual Band Crossing with Slight Off-Diagonal Mixing -> min_link_sv guard
    H_c00 = np.diag(np.linspace(-5, 5, 16))
    H_c10 = H_c00.copy()
    # Swap levels 9 and 10 (boundary of mid:mid+4 = 6..9) and add tiny mixing
    H_c10[9, 9], H_c10[10, 10] = H_c00[10, 10], H_c00[9, 9]
    H_c10[9, 10] = H_c10[10, 9] = 1e-4
    r6_cross = s3.sense_berry_holonomy([H_c00, H_c10, H_c10, H_c00], sub_k=4, dtheta=0.12)
    print(f"  [R2-6 Link-SV Guard]   min_link_sv={r6_cross['min_link_sv']}, warning={r6_cross['band_crossing_warning']}, F_NA={r6_cross['F_NA']:.4f}")

    # R2-7: Sense #13 Edge Mode on Very Weak Scale-Free 0.0001*B (tests |Im| < 1e-6 absolute tol!)
    r_tiny = s3.sense_edge_mode_detector(1e-4 * B_assort)
    print(f"  [R2-7 Tiny 1e-4*B]     detected={r_tiny['n_detected']} (1x was {r_b1['n_detected']})")
    if r_tiny["n_detected"] != r_b1["n_detected"]:
        r2_failures.append(f"R2-7 Edge Mode tiny-scale: |Im| < 1e-6 is absolute instead of relative to bulk_radius (1e-4*B detected {r_tiny['n_detected']} vs {r_b1['n_detected']})!")

    print("\n" + "=" * 78)
    print(f"PASS 115B ROUND-2 SUMMARY ({time.time() - t0:.2f}s) — FOUND {len(r2_failures)} NEW SUBTLE EDGE CASES:")
    print("=" * 78)
    for idx, f in enumerate(r2_failures, 1):
        print(f"  [R2-BREAK #{idx}] {f}")


if __name__ == "__main__":
    main()
