"""
Pass 150 Public Standalone Verification:
  - Sense #56: sense_woodbury_block_transfer_entropy_graph
      (Coherence-Signed Woodbury Block Multivariate Transfer Entropy + Skew-Oriented Lag-0
       Residual Precision Skeleton + Max-Min 2-Hop Bottleneck Transitive Pruning)

Zero-HPC, CPU-only, deterministic (< 0.3s total runtime).
Repository: https://github.com/hugstr33s-art/turbulence-cascade-invariants
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import time
import numpy as np
import operator_senses_v5 as os5


def main():
    t0 = time.perf_counter()
    results = []

    def check(name, passed, detail):
        results.append((name, bool(passed), detail))
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:42s} | {detail}")

    print("=" * 78)
    print("PASS 150 PUBLIC VERIFICATION: SENSE #56 (WOODBURY BLOCK TRANSFER ENTROPY)")
    print("=" * 78)

    # 1. Dispersed multi-lag advection-diffusion chain + basin-wide rain confounder
    rng1 = np.random.default_rng(1501)
    N1, T1 = 8, 800
    A1 = np.zeros((N1, N1))
    for i in range(N1 - 1):
        A1[i + 1, i] = 1.0
    X1 = np.zeros((T1, N1))
    for t in range(4, T1):
        rain = 0.25 * rng1.standard_normal()
        eps = rng1.standard_normal(N1) * 0.45 + rain
        X1[t, 0] = 0.55 * X1[t - 1, 0] + eps[0]
        for i in range(1, N1):
            X1[t, i] = (
                0.45 * X1[t - 1, i]
                + 0.22 * X1[t - 1, i - 1]
                + 0.28 * X1[t - 2, i - 1]
                + 0.20 * X1[t - 3, i - 1]
                + 0.10 * X1[t - 4, i - 1]
                + eps[i]
            )
    r1 = os5.sense_woodbury_block_transfer_entropy_graph(A1, X1)
    check(
        "1_Sense56_Dispersed_Advection_Chain",
        r1["regime"] == "Woodbury_Block_TE_Directed_Causal_Graph" and r1["auroc_fwd"] >= 0.95,
        f"fwd={r1['auroc_fwd']}, rev={r1['auroc_rev']}, asym={r1['causal_asym']}, z={r1['z_null']}",
    )

    # 2. Reverse-arrow rejection
    r2 = os5.sense_woodbury_block_transfer_entropy_graph(A1.T, X1)
    check(
        "2_Sense56_Reverse_Arrow_Rejection",
        r2["regime"] == "No_Block_TE_Causal_Alignment" and r2["auroc_fwd"] < 0.20,
        f"rev_fwd={r2['auroc_fwd']}, reg={r2['regime']}",
    )

    # 3. 2-hop transitive shortcut demotion
    A_2hop = (A1 @ A1 > 0).astype(np.float64)
    r3 = os5.sense_woodbury_block_transfer_entropy_graph(A_2hop, X1)
    check(
        "3_Sense56_2Hop_Transitive_Demotion",
        r3["auroc_fwd"] < r1["auroc_fwd"] - 0.15,
        f"direct={r1['auroc_fwd']} vs 2hop={r3['auroc_fwd']}",
    )

    # 4. Per-node 10^{+-3} scale invariance
    sc = 10.0 ** np.random.default_rng(1506).uniform(-3.0, 3.0, size=(1, N1))
    r4 = os5.sense_woodbury_block_transfer_entropy_graph(A1, X1 * sc)
    check(
        "4_Sense56_PerNode_Scale_Invariance_1e6",
        abs(r4["auroc_fwd"] - r1["auroc_fwd"]) < 1e-4 and abs(r4["causal_asym"] - r1["causal_asym"]) < 1e-4,
        f"orig=({r1['auroc_fwd']},{r1['causal_asym']}) vs sc=({r4['auroc_fwd']},{r4['causal_asym']})",
    )

    # 5. 50-sigma impulse shock storm survival
    X5 = X1.copy()
    rng5 = np.random.default_rng(1507)
    for _ in range(15):
        X5[rng5.integers(10, 790), rng5.integers(0, N1)] += 50.0 * rng5.choice([-1.0, 1.0])
    r5 = os5.sense_woodbury_block_transfer_entropy_graph(A1, X5, robust=True)
    check(
        "5_Sense56_50Sigma_Shock_Storm_Survival",
        r5["regime"] == "Woodbury_Block_TE_Directed_Causal_Graph" and r5["auroc_fwd"] >= 0.90,
        f"fwd={r5['auroc_fwd']}, asym={r5['causal_asym']}, z={r5['z_null']}",
    )

    # 6. 20-seed White Noise + 20-seed AR(1) Zero-FP
    rng6 = np.random.default_rng(1508)
    fp_wn = fp_ar = 0
    for _ in range(20):
        if os5.sense_woodbury_block_transfer_entropy_graph(A1, rng6.standard_normal((500, N1)))["regime"] != "No_Block_TE_Causal_Alignment":
            fp_wn += 1
        Xa = np.zeros((500, N1))
        for t in range(1, 500):
            Xa[t] = 0.80 * Xa[t - 1] + rng6.standard_normal(N1)
        if os5.sense_woodbury_block_transfer_entropy_graph(A1, Xa)["regime"] != "No_Block_TE_Causal_Alignment":
            fp_ar += 1
    check("6_Sense56_20Seed_WN_and_AR1_ZeroFP", fp_wn == 0 and fp_ar == 0, f"WN_FP={fp_wn}/20, AR1_FP={fp_ar}/20")

    dt = time.perf_counter() - t0
    n_pass = sum(1 for _, p, _ in results if p)
    print(f"\nPASS 150 PUBLIC VERIFICATION: {n_pass}/{len(results)} PASS in {dt:.2f}s")
    assert n_pass == len(results), "One or more public verification checks failed!"


if __name__ == "__main__":
    main()
