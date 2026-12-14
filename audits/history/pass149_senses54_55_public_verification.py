"""
Pass 149 Public Standalone Verification:
  - Sense #55: sense_mahalanobis_covariance_tensor_changepoint
      (Multi-scale log-radial residual covariance-tensor contrast with PR-adaptive Mahalanobis whitening)
  - Sense #54 (v3 upgrade): sense_vif_partialed_skew_causal_graph
      (Sample-size-invariant partial correlation + skew-oriented lag-0 residual precision skeleton)
  - Sense #36 (hardening): sense_burst_gated_operator_coupling
      (Zero false positives on stationary correlated i.i.d. streams)

Zero-HPC, CPU-only, deterministic (< 0.5s total runtime).
Repository: https://github.com/hugstr33s-art/turbulence-cascade-invariants
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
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
    print("PASS 149 PUBLIC VERIFICATION: SENSES #55, #54 (v3), AND #36 HARDENING")
    print("=" * 78)

    # 1. Sense #55: Pure zero-mean, constant-variance cross-sensor correlation flip at t=320/600
    rng1 = np.random.default_rng(1491)
    X_cov = np.zeros((600, 8))
    for t in range(600):
        z = rng1.standard_normal(8)
        rho = 0.85 if t < 320 else -0.85
        sr = np.sqrt(1.0 - rho * rho)
        for p in range(0, 8, 2):
            X_cov[t, p] = z[p]
            X_cov[t, p + 1] = rho * z[p] + sr * z[p + 1]
    r1 = os5.sense_mahalanobis_covariance_tensor_changepoint(None, X_cov)
    check(
        "1_Sense55_ZeroMean_ConstVar_CovFlip",
        r1["regime"] == "Mahalanobis_Covariance_Tensor_Changepoint" and abs(r1["changepoint_frac"] - (320.0 / 600.0)) <= 0.06,
        f"z={r1['peak_cov_z']}, r={r1['peak_cov_ratio']}, frac={r1['changepoint_frac']}",
    )

    # 2. Sense #55: 12-decade scale invariance
    r2_lo = os5.sense_mahalanobis_covariance_tensor_changepoint(None, X_cov * 1e-6)
    r2_hi = os5.sense_mahalanobis_covariance_tensor_changepoint(None, X_cov * 1e+6)
    check(
        "2_Sense55_12Decade_Scale_Invariance",
        r2_lo["regime"] == r2_hi["regime"] == "Mahalanobis_Covariance_Tensor_Changepoint"
        and abs(r2_lo["peak_cov_z"] - r2_hi["peak_cov_z"]) < 0.05,
        f"lo={r2_lo['peak_cov_z']} vs hi={r2_hi['peak_cov_z']}",
    )

    # 3. Sense #55: +100 sigma linear thermal ramp immunity (0 FP)
    rng3 = np.random.default_rng(1493)
    ramp = np.linspace(0.0, 100.0, 900)[:, None] * np.array([[1.0, 0.4, -0.3, 0.8, 0.0, 0.2, 0.5, -0.6]])
    r3 = os5.sense_mahalanobis_covariance_tensor_changepoint(None, ramp + rng3.standard_normal((900, 8)))
    check(
        "3_Sense55_Plus100Sigma_Ramp_ZeroFP",
        r3["regime"] == "No_Covariance_Changepoint",
        f"z={r3['peak_cov_z']}, reg={r3['regime']}",
    )

    # 4. Sense #55: 50-sigma impulse shock storm immunity (0 FP)
    rng4 = np.random.default_rng(1494)
    X_shk = rng4.standard_normal((600, 12))
    for _ in range(15):
        X_shk[rng4.integers(20, 580), rng4.integers(0, 12)] += 50.0 * rng4.choice([-1.0, 1.0])
    r4 = os5.sense_mahalanobis_covariance_tensor_changepoint(None, X_shk, robust=True)
    check(
        "4_Sense55_50Sigma_Shock_Storm_ZeroFP",
        r4["regime"] == "No_Covariance_Changepoint",
        f"z={r4['peak_cov_z']}, reg={r4['regime']}",
    )

    # 5. Sense #55: High-dim D=32 coupled cluster break
    rng5 = np.random.default_rng(1497)
    X_d32 = rng5.standard_normal((600, 32))
    f_lat = rng5.standard_normal(270)
    X_d32[330:, :12] = 0.65 * f_lat[:, None] + 0.76 * X_d32[330:, :12]
    r5 = os5.sense_mahalanobis_covariance_tensor_changepoint(None, X_d32)
    check(
        "5_Sense55_HighDim_D32_CovBreak",
        r5["regime"] == "Mahalanobis_Covariance_Tensor_Changepoint",
        f"z={r5['peak_cov_z']}, r={r5['peak_cov_ratio']}, frac={r5['changepoint_frac']}",
    )

    # 6. Sense #54 v3: Sub-sample lag-0 + weak lag-1 directed chain via skew-oriented precision skeleton
    rng6 = np.random.default_rng(1498)
    N6, T6 = 8, 800
    A6 = np.zeros((N6, N6))
    for i in range(N6 - 1):
        A6[i + 1, i] = 1.0
    X6 = np.zeros((T6, N6))
    for t in range(1, T6):
        eps = rng6.standard_normal(N6) * 0.5
        X6[t, 0] = 0.5 * X6[t - 1, 0] + eps[0]
        for i in range(1, N6):
            X6[t, i] = 0.5 * X6[t - 1, i] + 0.70 * X6[t, i - 1] + 0.12 * X6[t - 1, i - 1] + eps[i]
    r6_f = os5.sense_vif_partialed_skew_causal_graph(A6, X6)
    r6_r = os5.sense_vif_partialed_skew_causal_graph(A6.T, X6)
    check(
        "6_Sense54v3_SubSample_Lag0_Directed",
        r6_f["regime"] == "VIF_Partialed_Directed_Causal_Graph"
        and r6_f["auroc_fwd"] >= 0.90
        and r6_r["regime"] == "No_VIF_Causal_Graph_Alignment",
        f"fwd={r6_f['auroc_fwd']}, asym={r6_f['causal_asym']}, rev_reg={r6_r['regime']}",
    )

    # 7. Sense #36 hardening: 20-seed stationary rank-2 correlated i.i.d. Zero-FP
    rng7 = np.random.default_rng(7200)
    L24 = np.zeros((24, 24))
    for i in range(24):
        L24[i, i] = -2.0
        L24[i, (i - 1) % 24] = 1.0
        L24[i, (i + 1) % 24] = 1.0
    fp36 = fp55 = 0
    for _ in range(20):
        Xc = 0.7 * (rng7.standard_normal((500, 2)) @ rng7.standard_normal((2, 24))) + 0.5 * rng7.standard_normal((500, 24))
        if os5.sense_burst_gated_operator_coupling(L24, Xc)["regime"] != "Uncoupled_Even_In_Bursts":
            fp36 += 1
        if os5.sense_mahalanobis_covariance_tensor_changepoint(L24, Xc)["regime"] != "No_Covariance_Changepoint":
            fp55 += 1
    check(
        "7_Sense36_and_55_CorrIID_20Seed_ZeroFP",
        fp36 == 0 and fp55 == 0,
        f"Sense36_FP={fp36}/20, Sense55_FP={fp55}/20",
    )

    dt = time.perf_counter() - t0
    n_pass = sum(1 for _, p, _ in results if p)
    print(f"\nPASS 149 PUBLIC VERIFICATION: {n_pass}/{len(results)} PASS in {dt:.2f}s")
    assert n_pass == len(results), "One or more public verification checks failed!"


if __name__ == "__main__":
    main()
