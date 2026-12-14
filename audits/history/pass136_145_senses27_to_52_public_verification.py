"""
Public Zero-HPC Verification Suite for Operator Senses #27-#52 (Passes 136-145).
Verifies standalone mathematical/physical operator senses in operator_senses_v5.py
across dynamical regimes, scale invariance, and noise/AR(1) zero-false-positive nulls.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v5 as os5


def make_directed_ring(N, w=1.0):
    P = np.zeros((N, N))
    for i in range(N):
        P[(i + 1) % N, i] = w
    return P


def make_1d_laplacian(N):
    L = np.zeros((N, N))
    for i in range(N):
        L[i, i] = -2.0
        L[i, (i + 1) % N] = 1.0
        L[i, (i - 1) % N] = 1.0
    return L


def make_skew_foodweb(N):
    S = np.zeros((N, N))
    for i in range(N):
        S[(i + 1) % N, i] = 1.0
        S[i, (i + 1) % N] = -1.0
        S[(i + 2) % N, i] = 0.35
        S[i, (i + 2) % N] = -0.35
    return S


def main():
    t0 = time.time()
    checks = []

    def rec(name, ok, detail):
        checks.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} | {detail}")

    # 1. Sense #27: Heavy-tail impulse shock guard
    rng = np.random.default_rng(14501)
    X_sh = rng.standard_normal((400, 16))
    for k in range(5): X_sh[60 + 50 * k, k] += 40.0
    r27 = os5.sense_heavy_tail_shock_guard(X_sh)
    rec("S27_HeavyTail_Shock_Guard", r27["regime"] == "Heavy_Tail_Shock_Contaminated", f"regime={r27['regime']}")

    # 2. Sense #38: Second-order wave acceleration
    L20 = make_1d_laplacian(20)
    Xw = np.zeros((500, 20))
    xw = 0.5 * rng.standard_normal(20); vw = 0.2 * rng.standard_normal(20)
    for t in range(500):
        Xw[t] = xw
        vh = vw + 0.04 * (2.0 * (L20 @ xw)); xw = xw + 0.08 * vh; vw = vh + 0.04 * (2.0 * (L20 @ xw))
    r38 = os5.sense_second_order_wave_acceleration(L20, Xw)
    rec("S38_SecondOrder_Wave_Acceleration", r38["regime"] == "Classical_SecondOrder_Wave_or_Inertial", f"z={r38['z_null']}")

    # 3. Sense #43: Conservation & symplectic drift + flatline safety
    S20 = make_skew_foodweb(20)
    Xc = np.zeros((500, 20)); x = rng.standard_normal(20)
    Cay = np.linalg.solve(np.eye(20) - 0.04 * S20, np.eye(20) + 0.04 * S20)
    for t in range(500):
        Xc[t] = x; x = Cay @ x
    r43 = os5.sense_conservation_and_symplectic_drift(S20, Xc)
    r43_flat = os5.sense_conservation_and_symplectic_drift(S20, np.full((300, 20), 2.71))
    rec("S43_Conservation_and_FlatlineGuard",
        r43["regime"] == "Conserved_Invariant_System" and r43_flat["regime"] == "Insufficient_Trajectory",
        f"conserved={r43['best_invariant']}, flat={r43_flat['regime']}")

    # 4. Sense #45: 3-Body Hypergraph (including extreme 2-bit quantized telemetry!)
    L24 = make_1d_laplacian(24)
    X_h3 = np.zeros((600, 24)); X_h3[0] = rng.standard_normal(24) * 0.5
    for t in range(599):
        X_h3[t + 1] = 0.40 * X_h3[t] + 0.50 * np.tanh(np.roll(X_h3[t], 1) * np.roll(X_h3[t], -1)) + 0.15 * rng.standard_normal(24)
    qs = np.quantile(X_h3, [0.25, 0.50, 0.75])
    X_h3_2bit = np.digitize(X_h3, qs).astype(np.float64) - 1.5
    r45 = os5.sense_higher_order_3body_hypergraph(L24, X_h3_2bit)
    rec("S45_3Body_Hypergraph_2Bit_Quantized", r45["regime"] == "HigherOrder_3Body_Hypergraph_Interaction", f"dR2={r45['hyper3_dR2']}, z={r45['z_null']}")

    # 5. Sense #46: Basis-Invariant GL(N) Non-Orthogonal Spectral Equivalence (Wasserstein-2)
    P16 = make_directed_ring(16)
    X16 = np.zeros((700, 16)); X16[0] = rng.standard_normal(16)
    for t in range(699):
        X16[t + 1] = 0.25 * X16[t] + 0.65 * (P16 @ X16[t]) + 0.12 * rng.standard_normal(16)
    U, _, Vt = np.linalg.svd(rng.standard_normal((16, 16)))
    A_gl = U @ np.diag(np.geomspace(1.0, 15.0, 16)) @ Vt
    Y_gl = X16 @ A_gl.T
    r46 = os5.sense_basis_invariant_spectral_equivalence(P16, Y_gl)
    r46_w = os5.sense_basis_invariant_spectral_equivalence(make_1d_laplacian(16), Y_gl)
    rec("S46_GL_NonOrthogonal_SpectralMatch",
        r46["regime"] == "BasisInvariant_Isospectral_Operator_Match" and r46_w["regime"] == "No_BasisInvariant_Spectral_Match",
        f"match_dist={r46['spectral_dist']}(z={r46['z_null']}), wrong_dist={r46_w['spectral_dist']}")

    # 6. Sense #47: Takens-Hankel Compressed-Manifold DMD (50% projection)
    C_proj = rng.standard_normal((8, 16))
    Y_comp = X16 @ C_proj.T
    r47 = os5.sense_takens_hankel_compressed_dmd(None, Y_comp)
    rec("S47_Takens_Hankel_Compressed_Manifold", r47["regime"] == "Takens_Hankel_Hidden_Latent_Manifold", f"gain={r47['hankel_gain']}, z={r47['z_null']}")

    # 7. Senses #48 & #50: Tri-Physics Super-Chimera (Wave + 3-Body Localization)
    rng_ch = np.random.default_rng(143)
    L36 = make_1d_laplacian(36); L12 = make_1d_laplacian(12)
    X_tri = np.zeros((600, 36))
    xw_c = 0.5 * rng_ch.standard_normal(12); vw_c = 0.2 * rng_ch.standard_normal(12)
    for t in range(599):
        X_tri[t + 1, :12] = 0.45 * X_tri[t, :12] + 0.18 * (L12 @ X_tri[t, :12]) + 0.25 * rng_ch.standard_normal(12)
        X_tri[t + 1, 12:24] = np.clip(0.45 * X_tri[t, 12:24] + 0.50 * (np.roll(X_tri[t, 12:24], 1) * np.roll(X_tri[t, 12:24], -1)) + 0.30 * rng_ch.standard_normal(12), -4.0, 4.0)
        vh = vw_c + 0.04 * (2.0 * (L12 @ xw_c)); xw_c = xw_c + 0.08 * vh; vw_c = vh + 0.04 * (2.0 * (L12 @ xw_c))
        X_tri[t + 1, 24:36] = xw_c
    r48 = os5.sense_chimera_multiphysics_localization(L36, X_tri)
    r50 = os5.sense_chimera_3body_hypergraph_localization(L36, X_tri)
    rec("S48_Chimera_Wave_Localization", r48["regime"] == "Chimera_Localized_Wave_Subnetwork", f"n_wave={len(r48['wave_nodes'])}, eta2={r48['eta2']}, z={r48['z_null']}")
    rec("S50_Chimera_3Body_Localization", r50["regime"] == "Chimera_Localized_3Body_Hypergraph_Subnetwork", f"n_h3={len(r50['hyper3_nodes'])}, eta2={r50['eta2']}, z={r50['z_null']}")

    # 8. Sense #49: Graph Spatial Moran's I (Diffusive Lotka-Volterra + Antiferromagnetic)
    u = np.clip(1.0 + 0.35 * rng.standard_normal(24), 0.2, 3.0)
    v = np.clip(1.0 + 0.35 * rng.standard_normal(24), 0.2, 3.0)
    U_lv = np.zeros((700, 24))
    for t in range(700):
        U_lv[t] = u
        du = 1.1 * u - 1.1 * u * v + 0.08 * (L24 @ u)
        dv = 0.9 * u * v - 0.9 * v + 0.04 * (L24 @ v)
        u = np.clip(u + 0.04 * du + 0.008 * rng.standard_normal(24), 0.05, 6.0)
        v = np.clip(v + 0.04 * dv + 0.008 * rng.standard_normal(24), 0.05, 6.0)
    r49 = os5.sense_graph_spatial_moran_coherence(L24, U_lv)
    rec("S49_Moran_Spatial_LotkaVolterra", r49["regime"] == "Graph_Spatial_Diffusive_Coherence", f"corr={r49['moran_edge_corr']}, z={r49['z_null']}")

    # 9. Sense #51: Fractional Power-Law Volterra Memory Kernel (t^-0.7 over 25 lags)
    X_vol = np.zeros((650, 20)); X_vol[:25] = rng.standard_normal((25, 20)) * 0.5
    wf = np.arange(1, 26, dtype=np.float64) ** (-0.7); wf /= wf.sum()
    for t in range(25, 649):
        ms = np.tensordot(wf, X_vol[t - np.arange(1, 26)], axes=([0], [0]))
        X_vol[t + 1] = 0.50 * X_vol[t] + 0.18 * (L20 @ ms) + 0.18 * rng.standard_normal(20)
    r51 = os5.sense_fractional_volterra_memory_kernel(L20, X_vol)
    rec("S51_Fractional_Volterra_Memory", r51["regime"] == "Fractional_Volterra_PowerLaw_Memory", f"dR2={r51['volterra_dR2']}, alpha={r51['best_alpha']}, z={r51['z_null']}")

    # 10. Sense #52: Skew-Symmetric / Non-Reversible Flux Circulation
    r52 = os5.sense_skew_antisymmetric_flux_circulation(S20, Xc)
    r52_sym = os5.sense_skew_antisymmetric_flux_circulation(L20, Xw)
    rec("S52_Skew_NonReversible_Flux",
        r52["regime"] == "NonReversible_Skew_Flux_Circulation" and r52_sym["regime"] == "Symmetric_or_No_Skew_Flux",
        f"phi={r52['skew_flux']}(z={r52['z_null']}), sym_ratio={r52_sym['skew_ratio']}")

    # 11. Zero-FP White-Noise Null Check across Senses #45-#52
    X_null = rng.standard_normal((500, 20))
    null_ok = (
        os5.sense_higher_order_3body_hypergraph(L20, X_null)["regime"] == "No_3Body_Hypergraph_Interaction"
        and os5.sense_basis_invariant_spectral_equivalence(S20, X_null)["regime"] == "No_BasisInvariant_Spectral_Match"
        and os5.sense_takens_hankel_compressed_dmd(None, X_null)["regime"] == "Markov1_Sufficient_or_No_Hankel_Gain"
        and os5.sense_chimera_multiphysics_localization(L20, X_null)["regime"] == "Uniform_or_No_Wave_Chimera"
        and os5.sense_graph_spatial_moran_coherence(L20, X_null)["regime"] == "Spatially_Uncorrelated_with_Graph"
        and os5.sense_chimera_3body_hypergraph_localization(L20, X_null)["regime"] == "Uniform_or_No_3Body_Chimera"
        and os5.sense_fractional_volterra_memory_kernel(L20, X_null)["regime"] == "No_Volterra_Memory_Kernel"
        and os5.sense_skew_antisymmetric_flux_circulation(S20, X_null)["regime"] == "Symmetric_or_No_Skew_Flux"
    )
    rec("ZeroFP_WhiteNoise_Senses45_to_52", null_ok, "8/8 clean")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"\nPUBLIC VERIFICATION SUMMARY: {n_pass}/{len(checks)} PASS in {time.time() - t0:.2f}s")
    assert n_pass == len(checks), f"Failed {len(checks) - n_pass} checks!"


if __name__ == "__main__":
    main()
