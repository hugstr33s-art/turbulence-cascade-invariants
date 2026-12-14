#!/usr/bin/env python3
"""
Pass 128: Round-5 Adversarial Red-Team Suite on Upgraded operator_senses_v5.py (v5.2)
Tests 8 brutal traps specifically targeting:
  - Sense #19 warm-started 4-vector block power iteration (Jordan shift lock, complex
    non-normal accuracy, 4-fold degenerate top singular values, and N=256 speedup)
  - Sense #21 degree-3 cubic synergy tier (R(th)v vs R(2th)v vs 3D SO(3), pure
    self-quadratic Z=X^2+Y^2 false-alarm trap, 12D pure noise, and Falsification #13
    noisy 16D so(3,1) guard).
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from operator_senses_v5 import (
    sense_transient_growth,
    sense_higher_order_synergy,
)


def quat_rot(q, v):
    w = q[:, 0:1]
    u = q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def main():
    t0 = time.time()
    rng = np.random.default_rng(1280)
    passed = 0
    total = 8

    print("=" * 78)
    print("PASS 128: ROUND-5 ADVERSARIAL RED-TEAM SUITE (8 TRAPS ON operator_senses_v5.py)")
    print("=" * 78)

    # Trap 5.1: Rank-1 Nilpotent Jordan Shift embedded in 64x64 (orthogonal lock trap!)
    N1 = 64
    M_j = np.zeros((N1, N1))
    for i in range(16):
        M_j[i, i] = 0.70
        if i < 15:
            M_j[i, i + 1] = 2.5
    Q64, _ = np.linalg.qr(rng.normal(0, 1, (N1, N1)))
    M_j = Q64 @ M_j @ Q64.T
    r_fast = sense_transient_growth(M_j, k_max=20, exact=False)
    r_ex = sense_transient_growth(M_j, k_max=20, exact=True)
    rel_err_1 = abs(r_fast["normalized_peak_growth"] - r_ex["normalized_peak_growth"]) / max(r_ex["normalized_peak_growth"], 1e-12)
    ok1 = (rel_err_1 < 0.005) and (r_fast["regime"] == r_ex["regime"] == "Deep_Cascade_Amplifier")
    passed += int(ok1)
    print(f"  [5.1] 64x64 Jordan Cascade Lock Trap : fast={r_fast['normalized_peak_growth']:.2e} vs exact={r_ex['normalized_peak_growth']:.2e} (err={rel_err_1:.2e}) -> {'PASS' if ok1 else 'FAIL'}")

    # Trap 5.2: Complex Non-Normal 96x96 Matrix Accuracy
    M_c = (rng.normal(0, 1, (96, 96)) + 1j * rng.normal(0, 1, (96, 96))) / np.sqrt(192)
    rc_fast = sense_transient_growth(M_c, k_max=20, exact=False)
    rc_ex = sense_transient_growth(M_c, k_max=20, exact=True)
    rel_err_2 = abs(rc_fast["normalized_peak_growth"] - rc_ex["normalized_peak_growth"]) / max(rc_ex["normalized_peak_growth"], 1e-12)
    ok2 = rel_err_2 < 0.005
    passed += int(ok2)
    print(f"  [5.2] 96x96 Complex Non-Normal Trap  : fast={rc_fast['normalized_peak_growth']:.4f} vs exact={rc_ex['normalized_peak_growth']:.4f} (err={rel_err_2:.2e}) -> {'PASS' if ok2 else 'FAIL'}")

    # Trap 5.3: 4-Fold Degenerate Top Singular Value 80x80
    U80, _ = np.linalg.qr(rng.normal(0, 1, (80, 80)))
    V80, _ = np.linalg.qr(rng.normal(0, 1, (80, 80)))
    sv = np.concatenate([[3.5, 3.5, 3.5, 3.5], np.linspace(2.0, 0.2, 76)])
    M_deg = (U80 * sv) @ V80.T
    rd_fast = sense_transient_growth(M_deg, k_max=15, exact=False)
    rd_ex = sense_transient_growth(M_deg, k_max=15, exact=True)
    rel_err_3 = abs(rd_fast["normalized_peak_growth"] - rd_ex["normalized_peak_growth"]) / max(rd_ex["normalized_peak_growth"], 1e-12)
    ok3 = rel_err_3 < 0.005
    passed += int(ok3)
    print(f"  [5.3] 80x80 4-Fold Degenerate Trap   : fast={rd_fast['normalized_peak_growth']:.4f} vs exact={rd_ex['normalized_peak_growth']:.4f} (err={rel_err_3:.2e}) -> {'PASS' if ok3 else 'FAIL'}")

    # Trap 5.4: Degree-2 vs Degree-3 Synergy Separation (R(th)v vs R(2th)v vs 3D SO(3))
    N = 800
    v2 = rng.normal(0, 1, (N, 2))
    th = rng.uniform(-np.pi, np.pi, N)
    ct, st, c2t, s2t = np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)
    th_v = np.column_stack([ct, st])
    r1 = np.column_stack([ct * v2[:, 0] - st * v2[:, 1], st * v2[:, 0] + ct * v2[:, 1]])
    r2 = np.column_stack([c2t * v2[:, 0] - s2t * v2[:, 1], s2t * v2[:, 0] + c2t * v2[:, 1]])
    v3 = rng.normal(0, 1, (N, 3))
    q = rng.normal(0, 1, (N, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    so3 = quat_rot(q, v3)

    s_r1 = sense_higher_order_synergy(v2, th_v, r1, check_cubic=True)
    s_r2 = sense_higher_order_synergy(v2, th_v, r2, check_cubic=True)
    s_so3 = sense_higher_order_synergy(v3, q, so3, check_cubic=True)
    ok4 = (
        s_r1["synergy_S3"] > 0.95 and s_r1["synergy_S3_higher"] < 0.05
        and s_r2["synergy_S3"] < 0.05 and s_r2["synergy_S3_higher"] > 0.95 and s_r2["regime"] == "Strong_Cubic_or_Higher_Synergy"
        and s_so3["synergy_S3"] < 0.05 and s_so3["synergy_S3_higher"] > 0.95 and s_so3["regime"] == "Strong_Cubic_or_Higher_Synergy"
    )
    passed += int(ok4)
    print(f"  [5.4] Deg-2 vs Deg-3 Synergy Split   : R1=({s_r1['synergy_S3']},{s_r1['synergy_S3_higher']}) R2=({s_r2['synergy_S3']},{s_r2['synergy_S3_higher']}) SO3=({s_so3['synergy_S3']},{s_so3['synergy_S3_higher']}) -> {'PASS' if ok4 else 'FAIL'}")

    # Trap 5.5: Pure Self-Quadratic Additive Trap Z = X^2 + Y^2 (NO cross-term!)
    X5 = rng.normal(0, 1, (N, 3))
    Y5 = rng.normal(0, 1, (N, 3))
    Z_sq = np.sum(X5 ** 2, axis=1, keepdims=True) + np.sum(Y5 ** 2, axis=1, keepdims=True)
    s_sq = sense_higher_order_synergy(X5, Y5, Z_sq, check_cubic=True)
    ok5 = (s_sq["synergy_S3"] < 0.05) and (s_sq["synergy_S3_higher"] < 0.05)
    passed += int(ok5)
    print(f"  [5.5] Self-Quadratic Z=X^2+Y^2 Trap  : S3={s_sq['synergy_S3']}, S3_higher={s_sq['synergy_S3_higher']} ({s_sq['regime']}) -> {'PASS' if ok5 else 'FAIL'}")

    # Trap 5.6: 12D Pure Noise with check_cubic=True
    s_n = sense_higher_order_synergy(rng.normal(0, 1, (N, 12)), rng.normal(0, 1, (N, 12)), rng.normal(0, 1, (N, 3)), check_cubic=True)
    ok6 = (s_n["synergy_S3"] == 0.0) and (s_n["synergy_S3_higher"] == 0.0)
    passed += int(ok6)
    print(f"  [5.6] 12D Pure Noise Cubic Guard     : S3={s_n['synergy_S3']}, S3_higher={s_n['synergy_S3_higher']} ({s_n['regime']}) -> {'PASS' if ok6 else 'FAIL'}")

    # Trap 5.7: Falsification #13 Guard — Noisy 16D so(3,1) at 35% noise (must NOT collapse!)
    M1, M2 = rng.normal(0, 1, (N, 4, 4)), rng.normal(0, 1, (N, 4, 4))
    F4, G4 = 0.5 * (M1 - np.swapaxes(M1, 1, 2)), 0.5 * (M2 - np.swapaxes(M2, 1, 2))
    C4 = np.einsum("nij,njk->nik", F4, G4) - np.einsum("nij,njk->nik", G4, F4)
    add_n = lambda a: a + rng.normal(0, 0.35 * float(np.std(a)), a.shape)
    s_so31 = sense_higher_order_synergy(add_n(F4.reshape(N, 16)), add_n(G4.reshape(N, 16)), add_n(C4.reshape(N, 16)), var_thresh=0.90)
    ok7 = (s_so31["synergy_S3"] > 0.50) and (s_so31["regime"] == "Strong_3Way_Synergy")
    passed += int(ok7)
    print(f"  [5.7] Falsif.#13 Noisy 16D so(3,1)   : S3={s_so31['synergy_S3']} d={s_so31['d_used']} ({s_so31['regime']}) -> {'PASS' if ok7 else 'FAIL'}")

    # Trap 5.8: N=256 Speedup & Accuracy Verification for Sense #19
    M256 = rng.normal(0, 1.0 / 16.0, (256, 256))
    t_ex0 = time.perf_counter()
    res_ex = sense_transient_growth(M256, k_max=20, exact=True)
    ms_ex = 1000.0 * (time.perf_counter() - t_ex0)

    t_fa0 = time.perf_counter()
    res_fa = sense_transient_growth(M256, k_max=20, exact=False)
    ms_fa = 1000.0 * (time.perf_counter() - t_fa0)

    speedup = ms_ex / max(ms_fa, 1e-6)
    rel_err_8 = abs(res_fa["normalized_peak_growth"] - res_ex["normalized_peak_growth"]) / max(res_ex["normalized_peak_growth"], 1e-12)
    ok8 = (speedup >= 3.0) and (rel_err_8 < 0.005)
    passed += int(ok8)
    print(f"  [5.8] N=256 Sense #19 Speedup Trap   : exact={ms_ex:.1f}ms -> fast={ms_fa:.1f}ms ({speedup:.2f}x faster, err={rel_err_8:.2e}) -> {'PASS' if ok8 else 'FAIL'}")

    print("-" * 78)
    print(f"ROUND-5 RED-TEAM SUMMARY: {passed}/{total} TRAPS PASSED (Cumulative: {31 + passed}/{31 + total}) in {time.time() - t0:.2f}s.")
    assert passed == total, "Some Round-5 traps failed!"


if __name__ == "__main__":
    main()
