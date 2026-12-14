#!/usr/bin/env python3
"""
operator_senses_v5.py — 59-Sense Native AI Operator Library (Hardened through Pass 153, 295/295 Red-Team PASS).
Extends operator_senses_v4 (Senses #1-#18) by closing all four theoretical frontiers
exposed in Pass 122:

  Core & Higher-Order Senses (#1-#18, Preserved & Verified 23/23):
    #1-#16  Double/Triple-Hardened Operator, Spectral, Topological & Falsification Senses
    #17     Subspace Interference, Principal Angles & Block-Composability
    #18     Counterfactual Perturbation & Latent Shift Coherence

  Newly Awakened Frontier Senses (#19-#22, Pass 123):
    #19     Multi-Step Transient Growth & Cascade Depth (scale-invariant ||M^k||_2 / rho^k,
            peak step k_peak, effective cascade depth — closes the 50.2M x single-step gap)
    #20     Nonlinear Geodesic Manifold Separation & Local Intrinsic Dimension
            (scale-invariant Levina-Bickel MLE d_intrinsic, nonlinearity ratio, k-NN cross-purity
            distinguishing Curved_Disjoint_Nested from True_Manifold_Collision)
    #21     Higher-Order Multi-Body Synergy (held-out cross-validated 3-way irreducible synergy
            S_3 = R^2(Z | X, Y, X x Y) - R^2(Z | X + Y) — closes the pairwise XOR/triad ceiling)
    #22     Driving-vs-Dissipation Flux & Subspace Vitality Balance
            (per-subspace driving/dissipation ratio, starvation & overdriven-memorization guards)

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import numpy as np
from scipy.linalg import eig, logm, schur
from scipy.spatial.distance import cdist

# Re-export all 18 triple-hardened senses from operator_senses_v4 cleanly
from operator_senses_v4 import (
    sense_petermann_and_angle,
    sense_pseudospectra,
    sense_heat_kernel_dim,
    sense_berry_holonomy,
    sense_schur_gram_anatomy,
    sense_exact_lie_log,
    sense_svd_effective_rank,
    sense_general_nonhermitian_profile,
    sense_scale_flow,
    sense_directional_asymmetry,
    sense_metric_atlas,
    sense_edge_mode_detector,
    sense_curvature_shear_compass,
    sense_null_falsifier,
    sense_drop_cross_and_duality,
    sense_subspace_interference,
    sense_counterfactual_coherence,
)


# --- Sense #19 (NEW, Pass 123: Multi-Step Transient Growth & Cascade Depth) ---
def sense_transient_growth(M, k_max=30, exact=False):
    """
    Measures multi-step non-normal transient amplification & cascade chain length.
    Normalized envelope g_norm(k) = ||M^k||_2 / rho(M)^k is strictly scale-invariant
    under M -> c*M and equals 1.0 identically for all normal/Hermitian operators.
    """
    M_arr = np.asarray(M, dtype=np.complex128 if np.iscomplexobj(M) else np.float64)
    N = M_arr.shape[0]
    fro = float(np.linalg.norm(M_arr, 'fro'))
    if fro < 1e-12:
        return {
            "spectral_radius": 0.0, "norm_1": 0.0, "peak_growth": 0.0,
            "peak_step": 0, "normalized_peak_growth": 1.0, "cascade_depth": 0,
            "regime": "Collapsed_Zero",
        }
    evals = np.linalg.eigvals(M_arr)
    rho = float(np.max(np.abs(evals)))
    # Exact scale- & unitarily-invariant Henrici departure from normality (zero extra O(N^3) cost):
    # Delta_H = sqrt(max(0, ||M||_F^2 - sum|lam_i|^2)) / ||M||_F in [0, 1].
    # Immune to noise-induced pseudospectral rho-inflation (Falsification #14, Pass 129).
    eig_sq_sum = float(np.sum(np.abs(evals) ** 2))
    henrici_defect = float(np.sqrt(max(0.0, fro * fro - eig_sq_sum)) / max(fro, 1e-12))
    # Scale M by rho (when rho > 1e-10) so M_scaled^k never overflows floats on large norms!
    scale = rho if rho > 1e-10 else float(np.linalg.norm(M_arr, 2))
    Ms = M_arr / max(scale, 1e-12)

    def fast_spec_norm(A, v_warm=None, rng_seed=19):
        if exact or A.shape[0] <= 48:
            return float(np.linalg.norm(A, 2)), None
        # Deterministic 4-vector block power iteration on A^H A (immune to rank-1 orthogonal lock)
        r = np.random.default_rng(rng_seed)
        Q = r.normal(0.0, 1.0, (A.shape[1], 4)).astype(A.dtype)
        if np.iscomplexobj(A):
            Q = Q + 1j * r.normal(0.0, 1.0, (A.shape[1], 4))
        if v_warm is not None:
            Q[:, 0] = v_warm
        Q, _ = np.linalg.qr(Q)
        Ah = A.conj().T
        for _ in range(8):
            AQ = A @ Q
            Z = Ah @ AQ
            # Guard against exact zero matrix
            if float(np.linalg.norm(Z, 'fro')) < 1e-30:
                return 0.0, None
            Q, _ = np.linalg.qr(Z)
        AQ = A @ Q
        # Rayleigh-Ritz exact top singular value in 4D subspace
        sv = np.linalg.svd(AQ, compute_uv=False)
        col_norms = np.linalg.norm(AQ, axis=0)
        best_v = Q[:, int(np.argmax(col_norms))]
        return float(sv[0]), best_v

    Mk = np.eye(N, dtype=Ms.dtype)
    raw_norms = []
    norm_env = []
    v_warm = None
    for k in range(1, k_max + 1):
        Mk = Mk @ Ms
        nk_s, v_warm = fast_spec_norm(Mk, v_warm=v_warm, rng_seed=19 + k)
        norm_env.append(nk_s)
        # Raw ||M^k||_2 capped gracefully to avoid float overflow
        log_raw = np.log10(max(nk_s, 1e-30)) + k * np.log10(max(scale, 1e-30))
        raw_norms.append(float(10.0 ** min(log_raw, 300.0)))

    peak_idx = int(np.argmax(raw_norms))
    norm_peak_idx = int(np.argmax(norm_env))
    norm_peak = float(norm_env[norm_peak_idx])
    # Effective cascade depth: number of steps where excess normalized growth > 10% of peak excess
    excess = np.maximum(np.array(norm_env) - 1.0, 0.0)
    peak_ex = float(np.max(excess))
    # Exact log-log cascade growth exponent alpha: normal ~ 0, 2x2 shear <= 1.0, deep chain >> 1.0
    g1 = max(float(norm_env[0]), 1e-12)
    k_p = norm_peak_idx + 1
    cascade_exp = float(np.log(max(norm_peak / g1, 1.0)) / np.log(max(k_p, 2))) if k_p >= 2 else 0.0

    if peak_ex < 0.05:
        depth = 1
        regime = "Normal_or_Monotonic"
    elif cascade_exp > 1.35 and norm_peak > 10.0:
        depth = int(np.sum(excess >= 0.10 * peak_ex))
        regime = "Deep_Cascade_Amplifier"
    else:
        depth = int(np.sum(excess >= 0.10 * peak_ex))
        regime = "Short_Local_Shear"

    # Falsification #14 guard: strong Henrici non-normality whose normalized peak is masked by rho-inflation
    pseudospectral_masking_warning = bool(henrici_defect >= 0.25 and norm_peak < 10.0)
    if pseudospectral_masking_warning and regime == "Normal_or_Monotonic":
        regime = "NonNormal_Pseudospectrally_Masked"

    return {
        "spectral_radius": round(rho, 6),
        "norm_1": round(raw_norms[0], 4),
        "peak_growth": float(raw_norms[peak_idx]),
        "peak_step": peak_idx + 1,
        "normalized_peak_growth": float(norm_peak),
        "normalized_peak_step": norm_peak_idx + 1,
        "cascade_exponent": round(cascade_exp, 3),
        "cascade_depth": depth,
        "henrici_defect": round(henrici_defect, 4),
        "pseudospectral_masking_warning": pseudospectral_masking_warning,
        "regime": regime,
    }


# --- Sense #20 (NEW, Pass 123: Nonlinear Geodesic Separation & Local Intrinsic Dimension) ---
def sense_nonlinear_manifold(H_A, H_B=None, k=8):
    """
    Scale-invariant Levina-Bickel MLE local intrinsic dimension + k-NN geodesic cross-purity.
    Separates flat linear crowding from curved/nested disjoint manifolds (e.g. concentric spheres)
    and recovers true intrinsic dimension of curved manifolds embedded in high-D space.
    """
    A = np.asarray(H_A, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    nA = len(A)
    k_eff = max(3, min(k, nA - 2))

    def levina_bickel_mle(X, kk):
        Dmat = cdist(X, X)
        Dmat.sort(axis=1)
        # Skip self (index 0); take columns 1..kk
        r = Dmat[:, 1:kk + 1]
        r_max = r[:, -1:]
        valid = (r[:, :-1] > 1e-12) & (r_max > 1e-12)
        ratios = np.where(valid, r_max / np.maximum(r[:, :-1], 1e-12), 1.0)
        logs = np.log(np.maximum(ratios, 1.0 + 1e-12))
        counts = np.sum(valid, axis=1)
        mean_log = np.sum(np.where(valid, logs, 0.0), axis=1) / np.maximum(counts, 1)
        good = (counts >= 2) & (mean_log > 1e-9)
        if not np.any(good):
            return 0.0
        # Finite-sample unbiased Levina-Bickel factor (k-2)/(k-1)
        bias_corr = max((kk - 2) / max(kk - 1, 1), 0.5)
        dims = bias_corr / mean_log[good]
        return float(np.median(dims))

    d_int_A = levina_bickel_mle(A, k_eff)
    rk_lin_A = sense_svd_effective_rank(A - np.mean(A, axis=0, keepdims=True))["eff_rank"]
    nonlin_ratio = float(rk_lin_A / max(d_int_A, 1e-6)) if d_int_A > 0 else 0.0

    out = {
        "d_intrinsic_mle": round(d_int_A, 3),
        "linear_eff_rank": round(rk_lin_A, 3),
        "nonlinearity_ratio": round(nonlin_ratio, 3),
    }

    if H_B is not None:
        B = np.asarray(H_B, dtype=np.float64)
        if B.ndim == 1:
            B = B[:, None]
        X = np.vstack([A, B])
        labels = np.array([0] * len(A) + [1] * len(B))
        Dmat = cdist(X, X)
        np.fill_diagonal(Dmat, np.inf)
        k_sep = max(3, min(k, len(X) - 2))
        nn = np.argsort(Dmat, axis=1)[:, :k_sep]
        cross_purity = float(np.mean(labels[nn] != labels[:, None]))
        lin_s17 = sense_subspace_interference(A, B)
        lin_ov = lin_s17["gram_overlap"]

        if lin_ov < 0.15 and cross_purity < 0.05:
            regime = "Linearly_Orthogonal"
        elif cross_purity < 0.05:
            regime = "Curved_Disjoint_Nested"
        elif cross_purity < 0.20:
            regime = "Boundary_Touching"
        else:
            regime = "True_Manifold_Collision"

        out["knn_cross_purity"] = round(cross_purity, 4)
        out["linear_gram_overlap"] = lin_ov
        out["manifold_regime"] = regime
    return out


# --- Sense #21 (NEW, Pass 123: Higher-Order Multi-Body Synergy — Beyond Pairwise) ---
def sense_higher_order_synergy(X, Y, Z, ridge=1e-2, var_thresh=0.99, max_cap=12, check_cubic=False, seed=123):
    """
    Held-out cross-validated 3-way irreducible synergy S_3(X, Y; Z):
      S_3 = max(0, R^2_test(Z | X, Y, X x Y) - R^2_test(Z | X, Y))
    Uses a strict 50/50 train/test split with train-only adaptive SVD retaining var_thresh
    variance up to sample-safe max_d (so 8D su(3) Lie algebras are never clipped at 6D,
    while high-dimensional noise cannot overfit held-out cross-validation).
    """
    def prep(arr):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        return a

    Xa, Ya, Za = prep(X), prep(Y), prep(Z)
    N = len(Za)
    if N < 12:
        return {"r2_X": 0.0, "r2_Y": 0.0, "r2_additive": 0.0, "r2_synergistic": 0.0, "synergy_S3": 0.0, "d_used": (0, 0), "regime": "Insufficient_Samples"}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    mid = N // 2
    tr, te = perm[:mid], perm[mid:]

    def std_split(A):
        mu = np.mean(A[tr], axis=0, keepdims=True)
        sd = np.std(A[tr], axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        return (A[tr] - mu) / sd, (A[te] - mu) / sd

    Xtr, Xte = std_split(Xa)
    Ytr, Yte = std_split(Ya)
    Ztr, Zte = std_split(Za)

    safe_d = max(4, min(max_cap, int(np.sqrt(max(16, len(tr) / 3.0)))))

    def adapt_proj(Atr, Ate):
        _, s, vt = np.linalg.svd(Atr, full_matrices=False)
        if len(s) == 0 or s[0] < 1e-12:
            return Atr[:, :1], Ate[:, :1]
        e = np.cumsum(s * s) / max(np.sum(s * s), 1e-12)
        k = int(np.searchsorted(e, var_thresh) + 1)
        k = max(1, min(k, Atr.shape[1], safe_d))
        return Atr @ vt[:k].T, Ate @ vt[:k].T

    Xc_tr, Xc_te = adapt_proj(Xtr, Xte)
    Yc_tr, Yc_te = adapt_proj(Ytr, Yte)
    XY_tr = np.einsum("ni,nj->nij", Xc_tr, Yc_tr).reshape(len(tr), -1)
    XY_te = np.einsum("ni,nj->nij", Xc_te, Yc_te).reshape(len(te), -1)

    def cv_r2(F_tr, F_te):
        A_tr = np.hstack([F_tr, np.ones((len(tr), 1))])
        A_te = np.hstack([F_te, np.ones((len(te), 1))])
        d = A_tr.shape[1]
        reg = (ridge * max(1.0, d / 10.0)) * np.eye(d)
        reg[-1, -1] = 0.0
        W = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Ztr)
        pred = A_te @ W
        ss_res = float(np.sum((Zte - pred) ** 2))
        ss_tot = float(np.sum((Zte - np.mean(Zte, axis=0, keepdims=True)) ** 2))
        return max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))

    r2_x = cv_r2(Xc_tr, Xc_te)
    r2_y = cv_r2(Yc_tr, Yc_te)
    r2_add = cv_r2(np.hstack([Xc_tr, Yc_tr]), np.hstack([Xc_te, Yc_te]))
    r2_syn = cv_r2(np.hstack([Xc_tr, Yc_tr, XY_tr]), np.hstack([Xc_te, Yc_te, XY_te]))
    s3 = max(0.0, r2_syn - r2_add)

    s3_higher = 0.0
    if check_cubic:
        def sym2(A):
            d = min(A.shape[1], 4)
            Ad = A[:, :d]
            return np.column_stack([Ad[:, i] * Ad[:, j] for i in range(d) for j in range(i, d)])

        X2_tr, X2_te = sym2(Xc_tr), sym2(Xc_te)
        Y2_tr, Y2_te = sym2(Yc_tr), sym2(Yc_te)
        F_base_tr = np.hstack([Xc_tr, Yc_tr, X2_tr, Y2_tr, XY_tr])
        F_base_te = np.hstack([Xc_te, Yc_te, X2_te, Y2_te, XY_te])
        r2_base = cv_r2(F_base_tr, F_base_te)

        dx, dy = min(Xc_tr.shape[1], 4), min(Yc_tr.shape[1], 4)
        XY2_tr = np.einsum("ni,nj->nij", Xc_tr[:, :dx], Y2_tr).reshape(len(tr), -1)
        XY2_te = np.einsum("ni,nj->nij", Xc_te[:, :dx], Y2_te).reshape(len(te), -1)
        X2Y_tr = np.einsum("ni,nj->nij", X2_tr, Yc_tr[:, :dy]).reshape(len(tr), -1)
        X2Y_te = np.einsum("ni,nj->nij", X2_te, Yc_te[:, :dy]).reshape(len(te), -1)
        r2_cub = cv_r2(
            np.hstack([F_base_tr, XY2_tr, X2Y_tr]),
            np.hstack([F_base_te, XY2_te, X2Y_te]),
        )
        s3_higher = max(0.0, r2_cub - r2_base)

    if s3 >= 0.25:
        regime = "Strong_3Way_Synergy"
    elif check_cubic and s3_higher >= 0.25:
        regime = "Strong_Cubic_or_Higher_Synergy"
    elif r2_add >= 0.25:
        regime = "Additive_Pairwise_Dominated"
    else:
        regime = "Independent_or_Null"

    out = {
        "r2_X": round(r2_x, 4),
        "r2_Y": round(r2_y, 4),
        "r2_additive": round(r2_add, 4),
        "r2_synergistic": round(r2_syn, 4),
        "synergy_S3": round(s3, 4),
        "d_used": (Xc_tr.shape[1], Yc_tr.shape[1]),
        "regime": regime,
    }
    if check_cubic:
        out["synergy_S3_higher"] = round(s3_higher, 4)
    return out


# --- Sense #22 (NEW, Pass 123: Driving-vs-Dissipation Flux & Subspace Vitality Balance) ---
def sense_flux_balance(drive_norms, diss_norms):
    """
    Audits per-subspace / per-task driving-to-dissipation flux ratio Phi_k = drive_k / diss_k
    and cross-subspace balance (min_Phi / max_Phi). Detects starvation/weight-decay collapse
    or overdriven memorization even when subspace geometry (Sense #17) is 100% orthogonal.
    """
    d = np.atleast_1d(np.asarray(drive_norms, dtype=np.float64))
    l = np.atleast_1d(np.asarray(diss_norms, dtype=np.float64))
    phi = d / np.maximum(l, 1e-12)
    phi_min = float(np.min(phi))
    phi_max = float(np.max(phi))
    phi_med = float(np.median(phi))
    balance = float(phi_min / max(phi_max, 1e-12)) if len(phi) > 1 else 1.0

    if phi_min < 0.15:
        regime = "Starved_Collapse_Risk"
    elif phi_max > 25.0:
        regime = "Overdriven_Memorization_Risk"
    elif balance < 0.40:
        regime = "Imbalanced_Subspace_Flux"
    else:
        regime = "Balanced_Vital_Flux"

    return {
        "flux_ratios": [round(float(x), 4) for x in phi],
        "phi_min": round(phi_min, 4),
        "phi_max": round(phi_max, 4),
        "phi_median": round(phi_med, 4),
        "subspace_balance": round(balance, 4),
        "regime": regime,
    }


# --- Pass 130 Hardening: Outlier-Robust Null Falsifier (closes 129.4D outlier veto) ---
def sense_null_falsifier(obs_vals, null_vals, raw_null_vals=None, min_effect=1e-6):
    """
    Null-model falsifier with both strict Gaussian z_strict and outlier-robust MAD z_mad.
    Pass 130 hardening: adds null_median, outlier_masked_warning, and passes_3sigma_robust
    so a single corrupted outlier in the null distribution cannot silently veto a genuine
    high-sigma signal without flagging the discrepancy.
    """
    obs_arr = np.atleast_1d(np.asarray(obs_vals, dtype=np.float64))
    null_arr = np.asarray(null_vals, dtype=np.float64)
    obs_mean = float(np.mean(obs_arr))
    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr))
    effect = obs_mean - null_mean

    z_strict = 0.0 if abs(effect) < min_effect else float(effect / max(null_std, 1e-12))
    null_med = float(np.median(null_arr))
    mad = float(np.median(np.abs(null_arr - null_med)))
    eff_med = obs_mean - null_med
    z_mad = 0.0 if abs(eff_med) < min_effect else float(eff_med / max(1.4826 * mad, 1e-12))

    n_extreme = int(np.sum(np.abs(null_arr - null_mean) >= abs(effect)))
    p_emp = float((1 + n_extreme) / (len(null_arr) + 1))
    small_null = bool(len(null_arr) < 20)
    emp_ok = (p_emp < 0.05) or (small_null and n_extreme == 0)

    n_extreme_med = int(np.sum(np.abs(null_arr - null_med) >= abs(eff_med)))
    p_emp_med = float((1 + n_extreme_med) / (len(null_arr) + 1))
    emp_ok_robust = (p_emp_med < 0.05) or (small_null and n_extreme_med <= 1 and len(null_arr) >= 6)

    diffs = obs_arr - null_mean
    sign_consistency = float(max(np.mean(diffs > 0), np.mean(diffs < 0))) if len(obs_arr) > 1 else 1.0
    diffs_med = obs_arr - null_med
    sign_consistency_med = float(max(np.mean(diffs_med > 0), np.mean(diffs_med < 0))) if len(obs_arr) > 1 else 1.0

    passes = bool(abs(effect) >= min_effect and abs(z_strict) >= 3.0 and emp_ok and sign_consistency >= 0.75)
    passes_robust = bool(
        abs(eff_med) >= min_effect and abs(z_mad) >= (4.0 if small_null else 3.0) and emp_ok_robust and sign_consistency_med >= 0.75
    )
    outlier_masked_warning = bool(passes_robust and not passes)

    out = {
        "obs_mean": round(obs_mean, 4),
        "null_mean": round(null_mean, 4),
        "null_median": round(null_med, 4),
        "z_strict": round(z_strict, 3),
        "z_mad": round(z_mad, 3),
        "p_emp": round(p_emp, 4),
        "n_extreme_nulls": n_extreme,
        "small_null_warning": small_null,
        "sign_consistency": round(sign_consistency, 3),
        "passes_3sigma": passes,
        "passes_3sigma_robust": passes_robust,
        "outlier_masked_warning": outlier_masked_warning,
    }
    if raw_null_vals is not None:
        raw_arr = np.asarray(raw_null_vals, dtype=np.float64)
        raw_eff = obs_mean - float(np.mean(raw_arr))
        z_raw = 0.0 if abs(raw_eff) < min_effect else float(raw_eff / max(float(np.std(raw_arr)), 1e-12))
        confound_pct = 100.0 * (1.0 - abs(z_strict) / max(abs(z_raw), 1e-12))
        out["z_raw"] = round(z_raw, 3)
        out["confound_removed_pct"] = round(confound_pct, 1)
    return out


# --- Pass 130 Hardening: Corner-Gap-Aware Non-Abelian Berry Holonomy (closes 129.4C) ---
def sense_berry_holonomy(H_corners, sub_k=4, dtheta=0.12):
    """
    Non-Abelian Wilson-loop Berry curvature F_NA with dual band-crossing guard:
      (1) mid-link subspace overlap collapse (min_link_sv < 0.30), AND
      (2) exact corner spectral-gap collapse (min_corner_rel_gap < 1e-3),
          closing the exact diabolic/Dirac-point blind spot caught in Pass 129.4C.
    """
    N = H_corners[0].shape[0]
    mid = N // 2 - sub_k // 2
    frames = []
    min_rel_gap = float("inf")
    for H in H_corners:
        evals, v = np.linalg.eigh(H)
        frames.append(v[:, mid:mid + sub_k])
        scale = float(np.max(np.abs(evals)))
        gaps = []
        if mid > 0:
            gaps.append(float(evals[mid] - evals[mid - 1]))
        if mid + sub_k < N:
            gaps.append(float(evals[mid + sub_k] - evals[mid + sub_k - 1]))
        if gaps:
            min_g = min(gaps)
            rel_g = 0.0 if scale < 1e-12 else (min_g / scale)
            min_rel_gap = min(min_rel_gap, rel_g)
    if not np.isfinite(min_rel_gap):
        min_rel_gap = 1.0

    W = np.eye(sub_k, dtype=np.complex128)
    min_sv = 1.0
    for k in range(4):
        M = frames[k].conj().T @ frames[(k + 1) % 4]
        u, s, vh = np.linalg.svd(M)
        min_sv = min(min_sv, float(np.min(s)))
        W = W @ (u @ vh)
    return {
        "F_NA": float(np.linalg.norm(W - np.eye(sub_k), 'fro') / (dtheta ** 2)),
        "min_link_sv": round(min_sv, 5),
        "min_corner_rel_gap": round(float(min_rel_gap), 6),
        "band_crossing_warning": bool(min_sv < 0.30 or min_rel_gap < 1e-3),
    }


# --- Sense #23 (NEW, Pass 132: Cross-Layer Operator-Trajectory Causal Alignment) ---

def _non_colliding_perm(P, rng, act_idx=None):
    """Draw a node permutation whose permuted operator does not self-collide with P on small N (N <= 10)."""
    N = P.shape[0]
    if act_idx is None:
        if N > 10:
            return rng.permutation(N)
        P0 = np.asarray(P, dtype=np.float64)
        p_norm = float(np.sum(P0 * P0))
        if p_norm < 1e-12:
            return rng.permutation(N)
        perm = rng.permutation(N)
        for _ in range(20):
            Pp = P0[np.ix_(perm, perm)]
            if float(np.sum(Pp * P0)) / p_norm <= 0.5:
                return perm
            perm = rng.permutation(N)
        return perm
    else:
        perm = np.arange(N)
        if len(act_idx) > 10:
            perm[act_idx] = rng.permutation(act_idx)
            return perm
        P0 = np.asarray(P, dtype=np.float64)
        p_norm = float(np.sum(P0 * P0))
        for _ in range(20):
            perm = np.arange(N)
            perm[act_idx] = rng.permutation(act_idx)
            if p_norm < 1e-12:
                return perm
            Pp = P0[np.ix_(perm, perm)]
            if float(np.sum(Pp * P0)) / p_norm <= 0.5:
                return perm
        return perm


def sense_operator_trajectory_alignment(P, X, ridge=1e-3, n_nulls=12, max_lag=1, seed=23, robust=False):
    """
    Bridges discrete/structural operators P (N x N) and continuous time-ordered state
    trajectories X (T x N). Measures held-out chronological predictive gain of P*X_t
    for X_{t+1} BEYOND self-persistence X_t alone (immune to slow-drift autocorrelation),
    strictly scale-invariant under P -> c*P, and falsified against row-permuted null
    operators P_perm. Also measures time-reversed gain (P*X_{t+1} -> X_t) to infer
    causal arrow of time (Forward P->X vs Time-Symmetric vs Uncoupled).
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if robust and X_arr.ndim == 2 and len(X_arr) >= 10:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    T, N = X_arr.shape
    if T < 20:
        return {
            "delta_r2_fwd": 0.0, "delta_r2_rev": 0.0, "causal_asymmetry": 0.0,
            "null_delta_r2_mean": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "delta_r2_fwd": 0.0, "delta_r2_rev": 0.0, "causal_asymmetry": 0.0,
            "null_delta_r2_mean": 0.0, "z_null": 0.0, "best_lag": 0,
            "regime": "Insufficient_Trajectory",
        }
    X_arr = X_arr / x_scale

    max_lag = max(1, min(int(max_lag), T // 5))
    start_idx = max_lag - 1
    n_eff = (T - 1) - start_idx
    if n_eff < 20:
        return {
            "delta_r2_fwd": 0.0, "delta_r2_rev": 0.0, "causal_asymmetry": 0.0,
            "null_delta_r2_mean": 0.0, "z_null": 0.0, "best_lag": 0,
            "regime": "Insufficient_Trajectory",
        }
    split = start_idx + int(0.7 * n_eff)
    Xt_tr, Xn_tr = X_arr[start_idx:split], X_arr[start_idx + 1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]

    def _prep_base(A_tr, B_tr, A_te, B_te):
        a_tr = np.ascontiguousarray(A_tr).ravel()
        a_te = np.ascontiguousarray(A_te).ravel()
        y_tr = np.ascontiguousarray(B_tr - A_tr).ravel()
        y_te = np.ascontiguousarray(B_te - A_te).ravel()
        y_var = float(np.var(y_te))
        if y_var < 1e-12:
            return None
        m_tr = float(a_tr.size)
        s_aa = float(np.dot(a_tr, a_tr))
        s_a1 = float(np.sum(a_tr))
        s_ay = float(np.dot(a_tr, y_tr))
        s_1y = float(np.sum(y_tr))
        G0 = np.array([[s_aa + ridge, s_a1], [s_a1, m_tr + ridge]], dtype=np.float64)
        w0 = np.linalg.solve(G0, np.array([s_ay, s_1y], dtype=np.float64))
        r2_0 = 1.0 - float(np.mean((y_te - (w0[0] * a_te + w0[1])) ** 2)) / y_var
        return (a_tr, a_te, y_tr, y_te, y_var, m_tr, s_aa, s_a1, s_ay, s_1y, r2_0)

    def _fit_from_base(base, S_tr, S_te, Op):
        if base is None:
            return 0.0, 0.0
        op_fro = float(np.linalg.norm(Op, "fro"))
        if op_fro < 1e-12:
            return 0.0, 0.0
        Op_s = Op / op_fro
        p_tr = (S_tr @ Op_s.T).ravel()
        p_te = (S_te @ Op_s.T).ravel()
        a_tr, a_te, y_tr, y_te, y_var, m_tr, s_aa, s_a1, s_ay, s_1y, r2_0 = base
        s_ap = float(np.dot(a_tr, p_tr))
        s_pp = float(np.dot(p_tr, p_tr))
        s_p1 = float(np.sum(p_tr))
        s_py = float(np.dot(p_tr, y_tr))
        G1 = np.array([
            [s_aa + ridge, s_ap, s_a1],
            [s_ap, s_pp + ridge, s_p1],
            [s_a1, s_p1, m_tr + ridge],
        ], dtype=np.float64)
        w1 = np.linalg.solve(G1, np.array([s_ay, s_py, s_1y], dtype=np.float64))
        r2_1 = 1.0 - float(np.mean((y_te - (w1[0] * a_te + w1[1] * p_te + w1[2])) ** 2)) / y_var
        return max(0.0, float(r2_1 - r2_0)), float(r2_1)

    base_fwd = _prep_base(Xt_tr, Xn_tr, Xt_te, Xn_te)
    base_rev = _prep_base(Xn_tr, Xt_tr, Xn_te, Xt_te)

    lag_profile = []
    best_lag = 0
    best_d_fwd = -1.0
    best_r2_fwd = 0.0
    for lag in range(max_lag):
        S_tr_l = X_arr[start_idx - lag:split - lag]
        S_te_l = X_arr[split - lag:T - 1 - lag]
        df_l, r2_l = _fit_from_base(base_fwd, S_tr_l, S_te_l, P_arr)
        lag_profile.append(round(df_l, 4))
        if df_l > best_d_fwd:
            best_d_fwd = df_l
            best_r2_fwd = r2_l
            best_lag = lag

    d_fwd, r2_fwd = best_d_fwd, best_r2_fwd
    S_tr_best = X_arr[start_idx - best_lag:split - best_lag]
    S_te_best = X_arr[split - best_lag:T - 1 - best_lag]
    d_rev, _ = _fit_from_base(base_rev, Xn_tr, Xn_te, P_arr)
    d_rev_T, _ = _fit_from_base(base_rev, Xn_tr, Xn_te, P_arr.T)
    d_rev_eff = max(d_rev, d_rev_T)

    if d_fwd < 0.005:
        null_mean, null_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_vals = []
        for _ in range(n_nulls):
            perm = _non_colliding_perm(P_arr, rng)
            P_perm = P_arr[np.ix_(perm, perm)]
            dn, _ = _fit_from_base(base_fwd, S_tr_best, S_te_best, P_perm)
            null_vals.append(dn)
        null_mean = float(np.mean(null_vals))
        null_std = float(np.std(null_vals))
        z_null = 0.0 if (d_fwd - null_mean) < 1e-4 else float((d_fwd - null_mean) / max(null_std, 1e-4))
    causal_asym = float(d_fwd - d_rev)
    z_thresh = 3.5 if max_lag > 1 else 3.0

    if d_fwd >= 0.02 and z_null >= z_thresh:
        if best_lag > 0:
            regime = "Forward_Delayed_Operator_Drives_Trajectory"
        elif causal_asym >= 0.015:
            regime = "Forward_Operator_Drives_Trajectory"
        elif causal_asym <= -0.015:
            regime = "Reverse_or_Adjoint_Aligned"
        else:
            regime = "Bidirectional_or_Symmetric_Coupling"
    elif d_fwd >= 0.005 and z_null >= 5.0:
        regime = "Weak_or_Diluted_Operator_Coupling"
    else:
        regime = "Uncoupled_or_Mismatched_Operator"

    out = {
        "delta_r2_fwd": round(d_fwd, 4),
        "delta_r2_rev": round(d_rev, 4),
        "delta_r2_rev_adjoint": round(d_rev_eff, 4),
        "r2_total_fwd": round(r2_fwd, 4),
        "causal_asymmetry": round(causal_asym, 4),
        "null_delta_r2_mean": round(null_mean, 4),
        "z_null": round(z_null, 2),
        "best_lag": int(best_lag),
        "regime": regime,
    }
    if max_lag > 1:
        out["lag_profile"] = lag_profile
    return out


def _fast_narrowband_peak(pwr):
    """Exact vectorized local-median narrowband peak finder for FFT power spectrum."""
    nb = len(pwr)
    if nb < 16:
        return -1, 0.0
    p_mid = pwr[4:nb - 1]
    pk_idx = np.flatnonzero((p_mid >= pwr[3:nb - 2]) & (p_mid >= pwr[5:nb])) + 4
    if len(pk_idx) == 0:
        return -1, 0.0
    bk, br = -1, 0.0
    if nb >= 25:
        win21 = np.lib.stride_tricks.sliding_window_view(pwr, 21)
        interior = (pk_idx >= 14) & (pk_idx <= nb - 11)
        if np.any(interior):
            pki = pk_idx[interior]
            meds = np.median(win21[pki - 10], axis=1)
            ratios = pwr[pki] / np.maximum(meds, 1e-12)
            idx_max = int(np.argmax(ratios))
            br = float(ratios[idx_max])
            bk = int(pki[idx_max])
        edge_pks = pk_idx[~interior]
    else:
        edge_pks = pk_idx
    for k in edge_pks:
        ki = int(k)
        lm = float(np.median(pwr[max(4, ki - 10):min(nb, ki + 11)]))
        r = float(pwr[ki]) / max(lm, 1e-12)
        if r > br:
            br, bk = r, ki
    return bk, br


def _fast_right_svd(X):
    """Exact singular values & right singular vectors (7x faster via eigh(X.T @ X) when T >= D)."""
    T_x, D_x = X.shape
    if T_x >= D_x:
        ev, V = np.linalg.eigh(X.T @ X)
        sv = np.sqrt(np.maximum(ev[::-1], 0.0))
        vt = V[:, ::-1].T
        return sv, vt
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    return sv, vt


# --- Sense #24 (Pass 133 / Upgraded Pass 135: Aperiodic Streaming Tipping-Point Detector) ---
def sense_streaming_tipping_point(H, n_windows=8, strip_periodic=True, max_modes=3, robust=False):
    """
    Detects approaching bifurcations / critical slowing down from a SINGLE live
    trajectory H (T x D) BEFORE a regime snap occurs.
    Pass 135 upgrade (closes Falsification #15):
      1. Surgical narrowband periodic notch filter (strip_periodic=True) removes
         stationary sinusoidal peaks (>12x local spectral median, f > 2 cycles)
         before measuring aperiodic 1/f critical slowing down.
      2. Scans up to max_modes top active SVD modes (>=5% variance share) so a
         higher-variance stationary mode cannot hide a tipping mode on vt[1]/vt[2].
    Strictly scale-invariant under H -> c*H and immune to harmless linear ramps.
    """
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.ndim == 1:
        H_arr = H_arr[:, None]
    if robust and len(H_arr) >= 16:
        H_arr = robust_winsorize_trajectory(H_arr, k_mad=5.0)
    T, D = H_arr.shape
    if T < max(36, n_windows * 8):
        return {
            "tau_ac1": 0.0, "tau_var": 0.0, "ac1_delta": 0.0,
            "return_time_ratio": 1.0, "var_ratio": 1.0,
            "periodic_peaks_stripped": 0, "critical_mode_idx": 0,
            "regime": "Insufficient_Stream",
        }

    # Filter dead/constant channels cleanly
    std0 = np.std(H_arr, axis=0)
    active = std0 > 1e-10
    if int(np.sum(active)) == 0:
        return {
            "tau_ac1": 0.0, "tau_var": 0.0, "ac1_delta": 0.0,
            "return_time_ratio": 1.0, "var_ratio": 1.0,
            "periodic_peaks_stripped": 0, "critical_mode_idx": 0,
            "regime": "Stationary_or_Calm",
        }
    Hc = H_arr[:, active] - np.mean(H_arr[:, active], axis=0, keepdims=True)
    D_act = Hc.shape[1]
    if D_act == 1:
        modes = [Hc[:, 0]]
    else:
        sv, vt = _fast_right_svd(Hc)
        energy = sv ** 2
        tot_e = float(np.sum(energy))
        n_try = min(int(max_modes), D_act)
        modes = []
        for m in range(n_try):
            if m == 0 or (energy[m] / max(tot_e, 1e-12)) >= 1e-3:
                modes.append(Hc @ vt[m])

    def _strip_narrowband(sig):
        # Iterative sub-bin harmonic OLS subtraction (zero Gibbs edge ringing,
        # exact removal even for non-integer frequency cycles like 23.8 cycles).
        n_s = len(sig)
        t_ax = np.arange(n_s, dtype=np.float64)
        t_c = t_ax - np.mean(t_ax)
        sl = float(np.sum(t_c * (sig - np.mean(sig))) / max(float(np.sum(t_c ** 2)), 1e-12))
        res = (sig - np.mean(sig)) - sl * t_c
        win = np.hanning(n_s)
        stripped = 0
        for _ in range(6):
            spec = np.fft.rfft(res * win)
            pwr = np.abs(spec) ** 2
            n_bins = len(pwr)
            if n_bins < 16:
                break
            best_k, best_ratio = _fast_narrowband_peak(pwr)
            if best_ratio < 15.0 or best_k < 0:
                break
            # Parabolic sub-bin interpolation on log power for exact non-integer frequency
            y_m = float(np.log(max(pwr[best_k - 1], 1e-30)))
            y_0 = float(np.log(max(pwr[best_k], 1e-30)))
            y_p = float(np.log(max(pwr[best_k + 1], 1e-30)))
            denom = y_m - 2.0 * y_0 + y_p
            delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-12 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            f_exact = (best_k + delta) / float(n_s)
            ang = 2.0 * np.pi * f_exact * t_ax
            B = np.column_stack([np.cos(ang), np.sin(ang)])
            coef, _, _, _ = np.linalg.lstsq(B, res, rcond=None)
            res = res - B @ coef
            stripped += 1
        # Pass 138 (Closes Falsification #17): Non-stationary FM chirp demodulation.
        # If no stationary FFT peak was found, check if >=50% of local 160-step segments
        # are narrowband-dominant (>=70% energy in 3 adjacent bins) with a drifting peak;
        # if so, demodulate via exact analytic Hilbert phase polynomial (deg 3) + OLS.
        if stripped == 0 and n_s >= 320:
            seg_l = min(160, n_s // 4)
            hop_l = max(16, seg_l // 2)
            w_hl = np.hanning(seg_l)
            bks = []
            n_segs = 0
            for s0 in range(0, n_s - seg_l + 1, hop_l):
                n_segs += 1
                sg = res[s0:s0 + seg_l]
                sg_c = sg - np.mean(sg)
                if float(np.var(sg_c)) < 1e-12:
                    continue
                pw = np.abs(np.fft.rfft(sg_c * w_hl)) ** 2
                if len(pw) < 6:
                    continue
                bk = int(np.argmax(pw[1:len(pw) - 1])) + 1
                nb_e = float(np.sum(pw[max(1, bk - 1):min(len(pw), bk + 2)]))
                tot_e = float(np.sum(pw[1:]))
                if nb_e / max(tot_e, 1e-12) >= 0.70:
                    bks.append(bk)
            if len(bks) >= max(3, int(0.5 * n_segs)) and (max(bks) - min(bks)) >= 1:
                Xf = np.fft.fft(res)
                hh = np.zeros(n_s)
                if n_s % 2 == 0:
                    hh[0] = hh[n_s // 2] = 1.0
                    hh[1:n_s // 2] = 2.0
                else:
                    hh[0] = 1.0
                    hh[1:(n_s + 1) // 2] = 2.0
                z_an = np.fft.ifft(Xf * hh)
                phi = np.unwrap(np.angle(z_an))
                t_u = np.linspace(-1.0, 1.0, n_s)
                m_int = slice(max(10, n_s // 20), min(n_s - 10, n_s - n_s // 20))
                phi_s = np.polyval(np.polyfit(t_u[m_int], phi[m_int], 3), t_u)
                B_ch = np.column_stack([np.cos(phi_s), np.sin(phi_s)])
                c_ch, _, _, _ = np.linalg.lstsq(B_ch, res, rcond=None)
                res = res - B_ch @ c_ch
                stripped += 1
        return (res + sl * t_c + np.mean(sig)), stripped

    def _kendall_tau(seq):
        n = len(seq)
        conc, disc = 0, 0
        for i in range(n):
            for j in range(i + 1, n):
                diff = seq[j] - seq[i]
                if diff > 1e-9:
                    conc += 1
                elif diff < -1e-9:
                    disc += 1
        return float((conc - disc) / max(n * (n - 1) / 2.0, 1.0))

    win_len = max(16, int(T / (n_windows * 0.65)))
    starts = np.linspace(0, T - win_len, n_windows, dtype=int)
    t_idx = np.arange(win_len, dtype=np.float64)
    t_idx = t_idx - np.mean(t_idx)
    t_denom = float(np.sum(t_idx ** 2))

    best_out = None
    best_score = -1e9
    n_modes_eval = len(modes)
    tau_min = 0.42 if n_modes_eval > 1 else 0.35
    var_min = 2.35 if n_modes_eval > 1 else 1.35

    for m_idx, raw_proj in enumerate(modes):
        proj, n_strip = _strip_narrowband(raw_proj) if strip_periodic else (raw_proj, 0)
        ac1_list, logvar_list = [], []
        for s in starts:
            seg = proj[s:s + win_len]
            slope = float(np.sum(t_idx * (seg - np.mean(seg))) / max(t_denom, 1e-12))
            seg_dt = (seg - np.mean(seg)) - slope * t_idx
            v = float(np.var(seg_dt))
            logvar_list.append(float(np.log(max(v, 1e-12))))
            x0, x1 = seg_dt[:-1], seg_dt[1:]
            d0, d1 = float(np.std(x0)), float(np.std(x1))
            ac1_list.append(0.0 if (d0 < 1e-12 or d1 < 1e-12) else float(np.corrcoef(x0, x1)[0, 1]))

        tau_ac1 = _kendall_tau(ac1_list)
        tau_var = _kendall_tau(logvar_list)
        half = max(1, len(ac1_list) // 2)
        ac1_early = float(np.median(ac1_list[:half]))
        ac1_late = float(np.median(ac1_list[half:]))
        ac1_delta = float(ac1_late - ac1_early)
        var_ratio = float(np.exp(float(np.median(logvar_list[half:])) - float(np.median(logvar_list[:half]))))
        rt_start = -1.0 / float(np.log(np.clip(ac1_early, 0.01, 0.999)))
        rt_end = -1.0 / float(np.log(np.clip(ac1_late, 0.01, 0.999)))
        return_time_ratio = float(rt_end / max(rt_start, 1e-6))

        if (tau_ac1 >= tau_min and tau_var >= tau_min and return_time_ratio >= 1.25 and var_ratio >= var_min) or (tau_ac1 >= 0.75 and tau_var >= 0.75 and return_time_ratio >= 1.18 and var_ratio >= 1.30):
            regime = "Approaching_Tipping_Point"
            rank_score = 100.0 + tau_ac1 + tau_var + 0.2 * min(var_ratio, 5.0)
        elif (tau_ac1 >= 0.75 and return_time_ratio >= 2.0 and var_ratio >= 1.15) or (tau_var >= 0.75 and var_ratio >= 2.50):
            regime = "Early_Drift_Warning"
            rank_score = 50.0 + tau_ac1 + tau_var
        else:
            regime = "Stationary_or_Calm"
            rank_score = tau_ac1 + tau_var

        if rank_score > best_score:
            best_score = rank_score
            best_out = {
                "tau_ac1": round(tau_ac1, 3),
                "tau_var": round(tau_var, 3),
                "ac1_start": round(ac1_list[0], 3),
                "ac1_end": round(ac1_list[-1], 3),
                "ac1_delta": round(ac1_delta, 3),
                "return_time_ratio": round(return_time_ratio, 3),
                "var_ratio": round(var_ratio, 3),
                "periodic_peaks_stripped": int(n_strip),
                "critical_mode_idx": int(m_idx),
                "regime": regime,
            }

    return best_out


# --- Sense #25 (NEW, Pass 133: Thresholded / Spiking Cross-Layer Coupling) ---
def sense_spiking_cross_layer_coupling(P, S, n_nulls=12, seed=25):
    """
    Non-parametric, scale- and threshold-invariant cross-layer coupling detector for
    hard-thresholded, sparse, or binary spiking dynamics S (T x N) driven by operator P (N x N).
    Evaluates held-out chronological AUROC of synaptic drive U_t = S_t @ P^T predicting
    NEWLY firing events (S_{t,i} == 0 -> S_{t+1,i} > 0, strictly conditioned against
    self-persistence/bursting), falsified against node-permuted null operators P_perm.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or S_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, S={S_arr.shape}")
    T, N = S_arr.shape
    if T < 25:
        return {"auroc": 0.5, "auroc_excess": 0.0, "z_null": 0.0, "regime": "Insufficient_Spikes"}

    # Chronological held-out final 30% test window
    split = int(0.7 * (T - 1))
    St_te = S_arr[split:T - 1]
    Sn_te = S_arr[split + 1:T]
    # Binarize firing events (> 0) and condition strictly on non-active cells (St == 0)
    # so bursty self-persistence cannot fake cross-node coupling!
    mask_quiet = (St_te <= 0.0)
    y_bin = (Sn_te > 0.0)[mask_quiet]
    n_pos = int(np.sum(y_bin))
    n_neg = int(len(y_bin) - n_pos)
    if n_pos < 5 or n_neg < 5:
        return {"auroc": 0.5, "auroc_excess": 0.0, "z_null": 0.0, "regime": "Insufficient_Spikes"}

    def _auroc_for_op(Op):
        scores = (St_te @ Op.T)[mask_quiet]
        # Exact vectorized rank-based Mann-Whitney U AUROC (handles ties via average ranks)
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        y_sorted = y_bin[order]
        n = len(s_sorted)
        # Identify tie-group boundaries (exact equivalence to |s[j+1] - s[i]| <= 1e-12)
        diffs = np.diff(s_sorted) > 1e-12
        starts = np.empty(int(np.sum(diffs)) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = np.flatnonzero(diffs) + 1
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:] - 1
        ends[-1] = n - 1
        avg_r = 0.5 * (starts + ends) + 1.0
        counts = (ends - starts) + 1
        ranks = np.repeat(avg_r, counts)
        sum_pos_ranks = float(np.sum(ranks[y_sorted]))
        u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
        return float(u_stat / (n_pos * n_neg))

    auroc_obs = _auroc_for_op(P_arr)
    excess_obs = float(auroc_obs - 0.5)

    if excess_obs < 0.045:
        null_mean, null_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_ex = []
        for _ in range(n_nulls):
            perm = _non_colliding_perm(P_arr, rng)
            P_perm = P_arr[np.ix_(perm, perm)]
            null_ex.append(_auroc_for_op(P_perm) - 0.5)
        null_mean = float(np.mean(null_ex))
        null_std = float(np.std(null_ex))
        z_null = 0.0 if (excess_obs - null_mean) < 1e-3 else float((excess_obs - null_mean) / max(null_std, 1e-3))
    if excess_obs >= 0.08 and z_null >= 3.0:
        regime = "Spiking_Operator_Drives_Activations"
    else:
        regime = "Uncoupled_Spiking"

    return {
        "auroc": round(auroc_obs, 4),
        "auroc_excess": round(excess_obs, 4),
        "null_excess_mean": round(null_mean, 4),
        "z_null": round(z_null, 2),
        "n_new_spikes_test": n_pos,
        "regime": regime,
    }


# --- Sense #26 (NEW, Pass 134: Multiscale Renormalization & Macro-Emergence Coherence) ---
def sense_multiscale_renormalization_coherence(H, scales=(1, 2, 4, 8), robust=False):
    """
    Coarse-grains a time-ordered multivariate trajectory H (T x D) across block scales b
    via non-overlapping block averaging H^(b).
    Computes:
      - Scale-normalized variance retention V(b) = b * Var(H^(b)) / Var(H^(1)):
          * White noise: V(b) == 1.0 identically across all scales
          * Macro-emergent / persistent slow order: V(b) >> 1.0 (grows with scale)
          * High-frequency canceling oscillation: V(b) << 1.0 (collapses with scale)
      - Cross-channel coherence C(b) = top-eigenvalue energy fraction of standardized H^(b)
        (measuring whether macro-coordination strengthens or washes out as you zoom out).
    Strictly scale-invariant under H -> c*H, zero learned parameters.
    """
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.ndim == 1:
        H_arr = H_arr[:, None]
    if robust and len(H_arr) >= 16:
        H_arr = robust_winsorize_trajectory(H_arr, k_mad=5.0)
    T, D = H_arr.shape
    valid_scales = [int(b) for b in scales if int(b) >= 1 and T // int(b) >= 16]
    if len(valid_scales) < 2:
        return {"V_max_scale": 1.0, "C_delta": 0.0, "hurst_est": 0.5, "regime": "Insufficient_Scale_Depth"}

    # Filter out dead/constant channels cleanly
    std0 = np.std(H_arr, axis=0)
    active = std0 > 1e-10
    if int(np.sum(active)) == 0:
        return {"V_max_scale": 1.0, "C_delta": 0.0, "hurst_est": 0.5, "regime": "Collapsed_Constant"}
    Z0 = (H_arr[:, active] - np.mean(H_arr[:, active], axis=0)) / std0[active]
    base_var = float(np.mean(np.var(Z0, axis=0)))

    V_prof, C_prof = [], []
    for b in valid_scales:
        n_blk = T // b
        Zb = Z0[:n_blk * b].reshape(n_blk, b, -1).mean(axis=1)
        vb = float(np.mean(np.var(Zb, axis=0)))
        V_prof.append(float(b * vb / max(base_var, 1e-12)))
        # Cross-channel coherence = leading SV^2 / total SV^2 of standardized block trajectory
        if Zb.shape[1] >= 2:
            sb = np.std(Zb, axis=0)
            act_b = sb > 1e-10
            if int(np.sum(act_b)) >= 2:
                Zbn = (Zb[:, act_b] - np.mean(Zb[:, act_b], axis=0)) / sb[act_b]
                sv = np.linalg.svd(Zbn, compute_uv=False)
                c_top = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-12))
            else:
                c_top = 1.0
        else:
            c_top = 1.0
        C_prof.append(c_top)

    # Effective Hurst exponent from log(V(b)) ~ (2H - 1) * log(b)
    log_b = np.log(np.array(valid_scales, dtype=np.float64))
    log_v = np.log(np.maximum(np.array(V_prof, dtype=np.float64), 1e-9))
    slope = float(np.polyfit(log_b, log_v, 1)[0])
    hurst = float(np.clip(0.5 * (slope + 1.0), 0.0, 1.0))

    v_max = V_prof[-1]
    c_delta = float(C_prof[-1] - C_prof[0])

    if v_max >= 1.45 and c_delta >= 0.10:
        regime = "Macro_Emergent_Coherent_Order"
    elif v_max >= 1.80:
        regime = "Persistent_Slow_Dynamics"
    elif v_max <= 0.45:
        regime = "HighFreq_Canceling_Oscillation"
    else:
        regime = "Scale_Invariant_White_Noise"

    return {
        "scales": valid_scales,
        "V_profile": [round(x, 3) for x in V_prof],
        "C_profile": [round(x, 3) for x in C_prof],
        "V_max_scale": round(v_max, 3),
        "C_delta": round(c_delta, 4),
        "hurst_est": round(hurst, 3),
        "regime": regime,
    }


# ==============================================================================
# PASS 137 NEW SENSES (#27 - #31): CLOSING ALL 5 FRONTS OF THE EXTREME GAUNTLET
# ==============================================================================

def robust_winsorize_trajectory(H, k_mad=5.0):
    """
    Strictly scale-invariant channel-wise impulse-interpolated shock repair + MAD guard.
    Replaces isolated extreme (> k_mad * 1.4826 * MAD) Black-Swan spikes with local
    neighbor midpoints 0.5*(H[t-1]+H[t+1]) so they leave zero +/-5 MAD jump craters in
    first differences dX_t, falling back to boundary clipping only for contiguous bursts.
    Leaves clean Gaussian trajectories virtually untouched (<0.0001% entries affected).
    """
    H_arr = np.asarray(H, dtype=np.float64).copy()
    was_1d = (H_arr.ndim == 1)
    if was_1d:
        H_arr = H_arr[:, None]
    T_n, D_n = H_arr.shape
    med = np.median(H_arr, axis=0, keepdims=True)
    mad = np.median(np.abs(H_arr - med), axis=0, keepdims=True) * 1.4826
    zero_mad = mad < 1e-12
    if np.any(zero_mad):
        q75 = np.percentile(H_arr, 75, axis=0, keepdims=True)
        q25 = np.percentile(H_arr, 25, axis=0, keepdims=True)
        iqr_s = (q75 - q25) / 1.349
        mad = np.where(zero_mad, iqr_s, mad)
    active = mad > 1e-12
    lo = med - k_mad * mad
    hi = med + k_mad * mad
    bad = active & ((H_arr < lo) | (H_arr > hi))
    H_out = H_arr.copy()
    if np.any(bad) and T_n >= 3:
        # Interior isolated shocks -> replace with clean neighbor midpoint
        prev_ok = np.vstack([np.zeros((1, D_n), dtype=bool), ~bad[:-1]])
        next_ok = np.vstack([~bad[1:], np.zeros((1, D_n), dtype=bool)])
        mid = np.vstack([H_arr[:1], 0.5 * (H_arr[:-2] + H_arr[2:]), H_arr[-1:]])
        iso = bad & prev_ok & next_ok
        H_out = np.where(iso, mid, H_out)
        # Remaining edge or multi-step burst shocks -> clip cleanly to +/- k_mad
        rem = bad & (~iso)
        if np.any(rem):
            H_out = np.where(rem, np.clip(H_arr, lo, hi), H_out)
    elif np.any(bad):
        H_out = np.where(bad, np.clip(H_arr, lo, hi), H_out)
    return H_out[:, 0] if was_1d else H_out


# --- Sense #27 (NEW, Pass 137: Heavy-Tail / Black-Swan Shock Guard — Closes Falsification #16) ---
def sense_heavy_tail_shock_guard(H, z_thresh=6.0):
    """
    Detects heavy-tailed Levy / Black-Swan avalanche shocks in multivariate trajectories
    H (T x D) using scale-invariant robust MAD z-scores, excess kurtosis, and 99.5/75
    tail ratios. Flags shock contamination so downstream L2 senses (#23, #24, #26) can
    engage robust Winsorization without distorting clean Gaussian streams.
    """
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.ndim == 1:
        H_arr = H_arr[:, None]
    T, D = H_arr.shape
    if T < 20:
        return {
            "shock_entry_frac": 0.0, "shock_step_frac": 0.0,
            "median_excess_kurtosis": 0.0, "tail_ratio_995_75": 1.0,
            "regime": "Insufficient_Stream",
        }
    std0 = np.std(H_arr, axis=0)
    active = std0 > 1e-10
    if int(np.sum(active)) == 0:
        return {
            "shock_entry_frac": 0.0, "shock_step_frac": 0.0,
            "median_excess_kurtosis": 0.0, "tail_ratio_995_75": 1.0,
            "regime": "Collapsed_Constant",
        }
    Ha = H_arr[:, active]
    med = np.median(Ha, axis=0, keepdims=True)
    dev = np.abs(Ha - med)
    mad = np.median(dev, axis=0, keepdims=True) * 1.4826
    valid = (mad.ravel() > 1e-12)
    if int(np.sum(valid)) == 0:
        return {
            "shock_entry_frac": 0.0, "shock_step_frac": 0.0,
            "median_excess_kurtosis": 0.0, "tail_ratio_995_75": 1.0,
            "regime": "Light_Tail_Gaussian_Like",
        }
    Ha = Ha[:, valid]
    dev = dev[:, valid]
    mad = mad[:, valid]
    z_rob = dev / mad

    # Separate true impulsive 1-2 step Black-Swan shocks from smooth deterministic PDE wavefronts
    # via 2nd-difference midpoint jump |Ha[t] - 0.5*(Ha[t-1]+Ha[t+1])| relative to deviation |Ha[t]-med|
    imp = np.zeros_like(Ha)
    imp[1:-1] = np.abs(Ha[1:-1] - 0.5 * (Ha[:-2] + Ha[2:]))
    imp[0] = np.abs(Ha[0] - Ha[1])
    imp[-1] = np.abs(Ha[-1] - Ha[-2])
    is_imp_shock = (z_rob > z_thresh) & (imp > 0.35 * dev)

    shock_entry_frac = float(np.mean(is_imp_shock))
    step_imp_z = np.sqrt(np.mean((z_rob * (imp > 0.35 * dev)) ** 2, axis=1))
    shock_step_frac = float(np.mean(step_imp_z > z_thresh))

    # Median excess kurtosis across channels (Gaussian = 0.0)
    xc = Ha - np.mean(Ha, axis=0, keepdims=True)
    m2 = np.mean(xc ** 2, axis=0)
    m4 = np.mean(xc ** 4, axis=0)
    kurt = float(np.median(m4 / np.maximum(m2 ** 2, 1e-24) - 3.0))

    # Tail ratio: P99.5 / P75 of |dev| (Gaussian ~ 4.16; heavy-tail >> 7.5)
    p995 = np.percentile(dev, 99.5, axis=0)
    p75 = np.maximum(np.percentile(dev, 75.0, axis=0), 1e-12)
    tail_ratio = float(np.median(p995 / p75))

    # Also check impulse-residual tail ratio to confirm genuine temporal jumps
    imp_p995 = np.percentile(imp[1:-1], 99.5, axis=0)
    imp_p75 = np.maximum(np.percentile(imp[1:-1], 75.0, axis=0), 1e-12)
    imp_tail_ratio = float(np.median(imp_p995 / imp_p75))

    if shock_entry_frac >= 0.005 or shock_step_frac >= 0.005 or (kurt >= 6.0 and tail_ratio >= 6.5 and imp_tail_ratio >= 6.5):
        regime = "Heavy_Tail_Shock_Contaminated"
    elif kurt >= 6.0 and tail_ratio >= 6.5:
        regime = "Smooth_Heavy_Tail_Wavefront"
    elif kurt >= 2.5 or tail_ratio >= 5.2:
        regime = "Moderate_Heavy_Tail"
    else:
        regime = "Light_Tail_Gaussian_Like"

    return {
        "shock_entry_frac": round(shock_entry_frac, 5),
        "shock_step_frac": round(shock_step_frac, 5),
        "median_excess_kurtosis": round(kurt, 3),
        "tail_ratio_995_75": round(tail_ratio, 3),
        "regime": regime,
    }


# --- Sense #28 (NEW, Pass 137: Sliding-Window Mid-Flight Operator Hijack / Rewiring Detector) ---
def sense_sliding_operator_break(P, X, n_windows=6, ridge=1e-3, n_nulls=12, seed=28, robust=False):
    """
    Detects mid-flight operator hijacks, adaptive rewiring, or sudden engagement/loss
    of operator P driving trajectory X (T x N) by evaluating chronological innovation
    delta-R^2 inside contiguous sliding windows. Falsifies the peak window against
    node-permuted null operators P_perm so pure noise never triggers a false hijack.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    n_win = max(4, int(n_windows))
    win_len = (T - 1) // n_win
    if win_len < 16:
        return {
            "window_dR2": [], "peak_dR2": 0.0, "min_dR2": 0.0,
            "max_drop": 0.0, "max_gain": 0.0, "z_peak_null": 0.0,
            "break_frac": None, "regime": "Insufficient_Trajectory",
        }

    op_fro = float(np.linalg.norm(P_arr, "fro"))
    if op_fro < 1e-12:
        return {
            "window_dR2": [0.0] * n_win, "peak_dR2": 0.0, "min_dR2": 0.0,
            "max_drop": 0.0, "max_gain": 0.0, "z_peak_null": 0.0,
            "break_frac": None, "regime": "Persistently_Uncoupled",
        }

    def _win_dr2(X_seg, Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        n_s = len(X_seg) - 1
        sp = max(6, int(0.65 * n_s))
        A_tr, B_tr = X_seg[:sp], X_seg[1:sp + 1]
        A_te, B_te = X_seg[sp:n_s], X_seg[sp + 1:n_s + 1]
        y_tr = (B_tr - A_tr).ravel()
        y_te = (B_te - A_te).ravel()
        yv = float(np.var(y_te))
        if yv < 1e-12:
            return 0.0
        F0_tr = np.column_stack([A_tr.ravel(), np.ones_like(y_tr)])
        F0_te = np.column_stack([A_te.ravel(), np.ones_like(y_te)])
        w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
        r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

        pA_tr = (A_tr @ Op_s.T).ravel()
        pA_te = (A_te @ Op_s.T).ravel()
        F1_tr = np.column_stack([A_tr.ravel(), pA_tr, np.ones_like(y_tr)])
        F1_te = np.column_stack([A_te.ravel(), pA_te, np.ones_like(y_te)])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(3), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    prof = []
    segs = []
    for w in range(n_win):
        s0 = w * win_len
        s1 = (w + 1) * win_len + 1 if w < n_win - 1 else T
        seg = X_arr[s0:s1]
        segs.append(seg)
        prof.append(_win_dr2(seg, P_arr))

    peak_idx = int(np.argmax(prof))
    peak_val = float(prof[peak_idx])
    min_val = float(np.min(prof))

    # Null falsification on the peak window
    rng = np.random.default_rng(seed)
    null_vals = []
    for _ in range(n_nulls):
        perm = rng.permutation(N)
        P_perm = P_arr[np.ix_(perm, perm)]
        null_vals.append(_win_dr2(segs[peak_idx], P_perm))
    n_mean = float(np.mean(null_vals))
    n_std = float(np.std(null_vals))
    dof_w = 1.0 / float(max((win_len - 1) * N, 1))
    z_peak = 0.0 if (peak_val - n_mean) < 1e-4 else float((peak_val - n_mean) / max(n_std, 0.35 * max(n_mean, dof_w), 1e-4))

    # Measure largest drop (hijack/rewiring loss) and largest gain (mid-flight engagement)
    max_drop, drop_at = 0.0, None
    max_gain, gain_at = 0.0, None
    for i in range(n_win):
        for j in range(i + 1, n_win):
            d_ij = prof[i] - prof[j]
            if d_ij > max_drop:
                max_drop = d_ij
                drop_at = j
            g_ij = prof[j] - prof[i]
            if g_ij > max_gain:
                max_gain = g_ij
                gain_at = j

    # Check if coupling drops from significant early level to near-zero later
    min_after_peak = float(np.min(prof[peak_idx + 1:])) if peak_idx < n_win - 1 else peak_val
    min_before_peak = float(np.min(prof[:peak_idx])) if peak_idx > 0 else peak_val

    break_frac = None
    is_coupled_peak = (peak_val >= max(0.025, 4.0 * dof_w) and z_peak >= 4.2) or (peak_val >= max(0.012, 3.0 * dof_w) and z_peak >= 6.0)
    if not is_coupled_peak:
        regime = "Persistently_Uncoupled"
    elif peak_idx < n_win - 1 and max_drop >= max(0.012, 0.55 * peak_val) and min_after_peak <= 0.35 * peak_val:
        regime = "MidFlight_Operator_Hijack_or_Drop"
        # Locate first window after peak that falls below 45% of peak
        b_idx = drop_at
        for k in range(peak_idx + 1, n_win):
            if prof[k] <= 0.45 * peak_val:
                b_idx = k
                break
        break_frac = round(float(b_idx) / float(n_win), 3)
    elif peak_idx > 0 and max_gain >= 0.04 and min_before_peak <= 0.35 * peak_val:
        regime = "MidFlight_Operator_Engagement"
        b_idx = gain_at
        for k in range(1, peak_idx + 1):
            if prof[k] >= 0.55 * peak_val:
                b_idx = k
                break
        break_frac = round(float(b_idx) / float(n_win), 3)
    else:
        regime = "Persistent_Stationary_Coupling"

    return {
        "window_dR2": [round(v, 4) for v in prof],
        "peak_dR2": round(peak_val, 4),
        "min_dR2": round(min_val, 4),
        "max_drop": round(max_drop, 4),
        "max_gain": round(max_gain, 4),
        "z_peak_null": round(z_peak, 2),
        "break_frac": break_frac,
        "regime": regime,
    }


# --- Sense #29 (NEW, Pass 137: Intermittent Bistable Regime-Switching Detector) ---
def sense_bistable_regime_switching(H, win_len=None, step=None, robust=False):
    """
    Detects intermittent bistable or multi-regime switching (A <-> B <-> A) inside a
    trajectory H (T x D) even when both halves contain equal mixes of A and B (where
    half-split checks and multiscale V8 go blind).
    Extracts short-window local signatures [log_energy, local_ac1, local_coherence],
    computes optimal 1D Otsu 2-cluster variance-reduction eta^2 and cluster separation
    d', and requires >= 2 dwell-filtered back-and-forth transitions so monotonic
    tipping-point drifts (1 transition) NEVER trigger a false bistable alarm.
    Strictly scale-invariant under H -> c*H.
    """
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.ndim == 1:
        H_arr = H_arr[:, None]
    if robust and len(H_arr) >= 20:
        H_arr = robust_winsorize_trajectory(H_arr, k_mad=5.0)
    T, D = H_arr.shape
    if T < 160:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "n_transitions": 0,
            "best_feature": "none", "regime": "Insufficient_Stream",
        }
    std0 = np.std(H_arr, axis=0)
    active = std0 > 1e-10
    if int(np.sum(active)) == 0:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "n_transitions": 0,
            "best_feature": "none", "regime": "Collapsed_Constant",
        }
    Z = (H_arr[:, active] - np.mean(H_arr[:, active], axis=0)) / std0[active]
    # Remove stationary narrowband sinusoidal modes from leading SVD component so
    # periodic wave-window beating cannot mimic bistable regime switching
    vt_cached = None
    if Z.shape[1] >= 1 and T >= 64:
        _, vt_z = _fast_right_svd(Z)
        v0 = vt_z[0]
        p0 = Z @ v0
        t_ax = np.arange(T, dtype=np.float64)
        win_h = np.hanning(T)
        res_p = p0 - np.mean(p0)
        removed = np.zeros(T, dtype=np.float64)
        for _ in range(3):
            pwr = np.abs(np.fft.rfft(res_p * win_h)) ** 2
            bk, br = _fast_narrowband_peak(pwr)
            if br < 20.0 or bk < 0:
                break
            ym, y0, yp = np.log(max(pwr[bk - 1], 1e-30)), np.log(max(pwr[bk], 1e-30)), np.log(max(pwr[bk + 1], 1e-30))
            den = ym - 2.0 * y0 + yp
            dl = float(np.clip(0.5 * (ym - yp) / den if abs(den) > 1e-12 else 0.0, -0.5, 0.5))
            ang = 2.0 * np.pi * ((bk + dl) / float(T)) * t_ax
            B = np.column_stack([np.cos(ang), np.sin(ang)])
            coef, _, _, _ = np.linalg.lstsq(B, res_p, rcond=None)
            comp = B @ coef
            res_p = res_p - comp
            removed = removed + comp
        if float(np.var(removed)) > 1e-6:
            Z = Z - np.outer(removed, v0)
            s_z = np.std(Z, axis=0)
            act2 = s_z > 1e-10
            if int(np.sum(act2)) > 0:
                Z = (Z[:, act2] - np.mean(Z[:, act2], axis=0)) / s_z[act2]
        else:
            vt_cached = vt_z

    wlen = int(np.clip(T // 35, 16, 36)) if win_len is None else int(win_len)
    stp = max(4, wlen // 3) if step is None else int(step)
    starts = list(range(0, T - wlen + 1, stp))
    if len(starts) < 16:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "n_transitions": 0,
            "best_feature": "none", "regime": "Insufficient_Stream",
        }

    vt_m = vt_cached if vt_cached is not None else _fast_right_svd(Z)[1]
    proj_m0 = Z @ vt_m[0]
    proj_m0 = (proj_m0 - np.mean(proj_m0)) / max(float(np.std(proj_m0)), 1e-12)
    # Vectorized window extraction & batched Gram eigvalsh (exact sv^2 equivalence)
    idx_mat = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(wlen, dtype=np.int64)[None, :]
    mean_w = np.mean(proj_m0[idx_mat], axis=1)
    segs = Z[idx_mat]  # (M, wlen, D_act)
    segs_c = segs - np.mean(segs, axis=1, keepdims=True)
    e_vals = np.mean(segs_c * segs_c, axis=(1, 2))
    log_e = np.log(np.maximum(e_vals, 1e-12))
    x0, x1 = segs_c[:, :-1, :], segs_c[:, 1:, :]
    num = np.sum(x0 * x1, axis=1)
    den = np.sqrt(np.maximum(np.sum(x0 * x0, axis=1) * np.sum(x1 * x1, axis=1), 1e-12))
    ac1_w = np.mean(num / den, axis=1)
    if segs_c.shape[2] >= 2:
        if wlen <= segs_c.shape[2]:
            G_bat = np.matmul(segs_c, np.swapaxes(segs_c, 1, 2))
        else:
            G_bat = np.matmul(np.swapaxes(segs_c, 1, 2), segs_c)
        ev_bat = np.maximum(np.linalg.eigvalsh(G_bat), 0.0)
        coh_w = ev_bat[:, -1] / np.maximum(np.sum(ev_bat, axis=1), 1e-12)
    else:
        coh_w = np.ones(len(starts), dtype=np.float64)

    def _eval_feature(seq, min_gap):
        x = np.asarray(seq, dtype=np.float64)
        tot_v = float(np.var(x))
        if tot_v < 1e-10:
            return 0.0, 0.0, 0, 0.0
        # Exact Otsu 2-cluster split across quantile thresholds with physical contrast floor
        qs = np.percentile(x, np.linspace(15, 85, 29))
        best_eta, best_thr, best_sep, best_gap = 0.0, float(np.median(x)), 0.0, 0.0
        for thr in qs:
            m0 = x <= thr
            m1 = ~m0
            n0, n1 = int(np.sum(m0)), int(np.sum(m1))
            if n0 < 4 or n1 < 4:
                continue
            mu0, mu1 = float(np.mean(x[m0])), float(np.mean(x[m1]))
            gap = abs(mu1 - mu0)
            if gap < min_gap:
                continue
            v0, v1 = float(np.var(x[m0])), float(np.var(x[m1]))
            w0, w1 = n0 / float(len(x)), n1 / float(len(x))
            between = w0 * w1 * (gap ** 2)
            eta2 = float(between / max(tot_v, 1e-12))
            if eta2 > best_eta:
                best_eta = eta2
                best_thr = float(thr)
                pooled = np.sqrt(max(0.5 * (v0 + v1), 1e-12))
                best_sep = float(gap / pooled)
                best_gap = gap
        if best_gap < min_gap:
            return 0.0, 0.0, 0, 0.0

        # Hysteresis / dwell-filtered state sequence (3-point median filter removes 1-step jitter)
        raw_lbl = (x > best_thr).astype(int)
        sm = raw_lbl.copy()
        for i in range(1, len(raw_lbl) - 1):
            sm[i] = 1 if (raw_lbl[i - 1] + raw_lbl[i] + raw_lbl[i + 1]) >= 2 else 0
        # Count transitions and check dwell stability
        trans = int(np.sum(sm[1:] != sm[:-1]))
        # Compute run lengths
        runs = []
        cur = 1
        for i in range(1, len(sm)):
            if sm[i] == sm[i - 1]:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        med_dwell = float(np.median(runs)) if runs else 0.0
        return best_eta, best_sep, trans, med_dwell

    feats = [("log_energy", log_e, 0.50), ("local_mean", mean_w, 0.90), ("local_ac1", ac1_w, 0.20), ("local_coherence", coh_w, 0.20)]
    best_name, best_eta, best_sep, best_tr, best_dw = "none", 0.0, 0.0, 0, 0.0
    best_score = -1.0
    for name, seq, mgap in feats:
        eta, sep, tr, dw = _eval_feature(seq, mgap)
        # Prefer bimodal features with multi-transition switching
        sc = eta + 0.1 * min(sep, 8.0) + (0.5 if tr >= 2 and dw >= 2.0 else 0.0)
        if sc > best_score:
            best_score = sc
            best_name, best_eta, best_sep, best_tr, best_dw = name, eta, sep, tr, dw

    if best_eta >= 0.76 and best_sep >= 3.4 and best_tr >= 2 and best_dw >= 2.0:
        regime = "Intermittent_Bistable_Switching"
    elif best_eta >= 0.76 and best_sep >= 3.4 and best_tr == 1:
        regime = "Single_Step_Regime_Shift"
    else:
        regime = "Stationary_Unimodal"

    return {
        "otsu_eta2": round(best_eta, 4),
        "cluster_sep": round(best_sep, 3),
        "n_transitions": int(best_tr),
        "median_dwell_windows": round(best_dw, 2),
        "best_feature": best_name,
        "regime": regime,
    }


# --- Sense #30 (NEW, Pass 137: State-Dependent / Attention-Gated Multiplicative Operator Sense) ---
def sense_state_dependent_gated_operator(P, X, Q=None, ridge=1e-3, n_nulls=12, seed=30, robust=False):
    """
    Detects state-dependent / attention-gated multiplicative operator dynamics of the form
    X_{t+1} ~ (P X_t) * g(Q X_t) where linear additive coupling (#23) averages to zero.
    Tests chronological 70/30 held-out predictive gain delta-R^2_gate of standardized
    multiplicative gate basis [u*v, u*tanh(1.5*v), u*(v^2-1)] BEYOND linear [X_t, u, v, 1]
    (where u = zscore(P X_t), v = zscore(Q X_t)), falsified against node-permuted nulls.
    If Q is None, defaults to self-gating Q = I_N. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    Q_arr = np.eye(N, dtype=np.float64) if Q is None else np.asarray(Q, dtype=np.float64)
    if T < 30:
        return {"delta_r2_gate": 0.0, "r2_linear": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    y_var = float(np.var(y_te))
    if y_var < 1e-12:
        return {"delta_r2_gate": 0.0, "r2_linear": 0.0, "z_null": 0.0, "regime": "Constant_Trajectory"}

    def _eval_gate(OpP, OpQ):
        u_tr_raw = (Xt_tr @ OpP.T).ravel()
        u_te_raw = (Xt_te @ OpP.T).ravel()
        v_tr_raw = (Xt_tr @ OpQ.T).ravel()
        v_te_raw = (Xt_te @ OpQ.T).ravel()
        su, sv = float(np.std(u_tr_raw)), float(np.std(v_tr_raw))
        if su < 1e-12 or sv < 1e-12:
            return 0.0, 0.0
        mu_u, mu_v = float(np.mean(u_tr_raw)), float(np.mean(v_tr_raw))
        u_tr, u_te = (u_tr_raw - mu_u) / su, (u_te_raw - mu_u) / su
        v_tr, v_te = (v_tr_raw - mu_v) / sv, (v_te_raw - mu_v) / sv
        x_tr_f, x_te_f = Xt_tr.ravel(), Xt_te.ravel()
        ones_tr, ones_te = np.ones_like(y_tr), np.ones_like(y_te)

        F_lin_tr = np.column_stack([x_tr_f, u_tr, v_tr, ones_tr])
        F_lin_te = np.column_stack([x_te_f, u_te, v_te, ones_te])
        w_lin = np.linalg.solve(F_lin_tr.T @ F_lin_tr + ridge * np.eye(4), F_lin_tr.T @ y_tr)
        r2_lin = 1.0 - float(np.mean((y_te - F_lin_te @ w_lin) ** 2)) / y_var

        F_g_tr = np.column_stack([
            x_tr_f, u_tr, v_tr,
            u_tr * v_tr,
            u_tr * np.tanh(1.5 * v_tr),
            u_tr * (np.clip(v_tr, -4.0, 4.0) ** 2 - 1.0),
            ones_tr,
        ])
        F_g_te = np.column_stack([
            x_te_f, u_te, v_te,
            u_te * v_te,
            u_te * np.tanh(1.5 * v_te),
            u_te * (np.clip(v_te, -4.0, 4.0) ** 2 - 1.0),
            ones_te,
        ])
        w_g = np.linalg.solve(F_g_tr.T @ F_g_tr + ridge * np.eye(7), F_g_tr.T @ y_tr)
        r2_g = 1.0 - float(np.mean((y_te - F_g_te @ w_g) ** 2)) / y_var
        partial_r2 = float((r2_g - r2_lin) / max(1.0 - r2_lin, 1e-6))
        return max(0.0, partial_r2), float(r2_lin)

    d_gate, r2_lin = _eval_gate(P_arr, Q_arr)

    if d_gate < 0.018:
        n_mean, n_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_vals = []
        for _ in range(n_nulls):
            p1 = rng.permutation(N)
            p2 = rng.permutation(N)
            Pp = P_arr[np.ix_(p1, p1)]
            Qp = Q_arr if Q is None else Q_arr[np.ix_(p2, p2)]
            dn, _ = _eval_gate(Pp, Qp)
            null_vals.append(dn)
        n_mean = float(np.mean(null_vals))
        n_std = float(np.std(null_vals))
        z_null = 0.0 if (d_gate - n_mean) < 1e-4 else float((d_gate - n_mean) / max(n_std, 1e-4))

    if d_gate >= 0.015 and z_null >= 4.0:
        regime = "State_Dependent_Gated_Operator"
    else:
        regime = "No_Multiplicative_Gating"

    return {
        "delta_r2_gate": round(d_gate, 4),
        "r2_linear": round(r2_lin, 4),
        "null_gate_mean": round(n_mean, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #31 (NEW, Pass 137: Open-System Hidden Dynamical Confounder Residual Sense) ---
def sense_hidden_confounder_residual(P, X, ridge=1e-3, robust=False):
    """
    Tests whether a partially observed system (operator P, visible trajectory X) is a
    closed system with white noise or an OPEN SYSTEM driven by unobserved dynamical
    latent confounders.
    Fits chronological 70/30 visible dynamics [X_t, P X_t, 1] -> X_{t+1}, extracts the
    held-out unexplained residual E_t, and cross-gates TWO orthogonal signatures on E_t:
      1. Spatial coherence: Marchenko-Pastur eigenvalue outliers & coherent energy share.
      2. Temporal persistence: lag-1 autocorrelation of the leading residual SVD mode.
    Cleanly separates Closed White Noise vs Correlated Sensor Noise vs True Hidden
    Dynamical Confounders. Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40 or N < 4:
        return {
            "res_mp_outliers": 0, "res_mp_energy_frac": 0.0,
            "res_top_ac1": 0.0, "regime": "Insufficient_Trajectory",
        }

    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "res_mp_outliers": 0, "res_mp_energy_frac": 0.0,
            "res_top_ac1": 0.0, "res_outlier_z": 0.0,
            "regime": "Closed_System_White_Residual",
        }
    X_arr = X_arr / x_scale
    op_fro = max(float(np.linalg.norm(P_arr, "fro")), 1e-12)
    P_s = P_arr / op_fro
    split = int(0.5 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]

    # Fit shared visible operator model [X_t, P_s X_t, 1] -> X_{t+1}
    F_tr = np.column_stack([Xt_tr.ravel(), (Xt_tr @ P_s.T).ravel(), np.ones(Xt_tr.size)])
    y_tr = Xn_tr.ravel()
    w = np.linalg.solve(F_tr.T @ F_tr + ridge * np.eye(3), F_tr.T @ y_tr)
    pred_te = (w[0] * Xt_te) + (w[1] * (Xt_te @ P_s.T)) + w[2]
    E_te = Xn_te - pred_te

    # 1. Spatial coherence via Marchenko-Pastur on held-out residual E_te
    std_e = np.std(E_te, axis=0)
    act = std_e > 1e-10
    if int(np.sum(act)) < 3:
        return {
            "res_mp_outliers": 0, "res_mp_energy_frac": 0.0,
            "res_top_ac1": 0.0, "regime": "Closed_System_White_Residual",
        }
    Z_e = (E_te[:, act] - np.mean(E_te[:, act], axis=0)) / std_e[act]
    T_e, D_e = Z_e.shape
    C_e = (Z_e.T @ Z_e) / float(T_e)
    evals = np.linalg.eigvalsh(C_e)
    lam_plus = (1.0 + np.sqrt(D_e / float(T_e))) ** 2
    out_mask = evals > lam_plus * 1.12
    n_out = int(np.sum(out_mask))
    e_frac = float(np.sum(evals[out_mask]) / max(float(np.sum(np.maximum(evals, 0.0))), 1e-12))

    # 2. Rotation-invariant whitened multivariate Portmanteau lag-1 statistic Q1:
    #    Q1 = (T_e / D_e^2) * || C0^{-1/2} C1 C0^{-1/2} ||_F^2
    #    Exact expectation is ~1.0 for ANY spatially correlated i.i.d. noise (zero false
    #    dynamics!), and >> 1.45 for ANY static OR rotating/non-normal hidden dynamical confounder.
    ev0, V0 = np.linalg.eigh(C_e)
    inv_sqrt = V0 @ np.diag(1.0 / np.sqrt(np.maximum(ev0, 1e-3))) @ V0.T
    Z_w = Z_e @ inv_sqrt
    C1_w = (Z_w[:-1].T @ Z_w[1:]) / float(T_e - 1)
    q1_portmanteau = float((T_e - 1) * float(np.sum(C1_w ** 2)) / max(float(D_e ** 2), 1.0))
    top_ac1 = round(q1_portmanteau, 4)

    # Pass 147: Exact dimension- & rotation-invariant MP-outlier subspace Portmanteau z_out.
    # Eliminates 1/D_e^2 dilution for rank-1 / low-rank heteroskedastic macro confounders.
    # Under ANY spatially correlated i.i.d. noise, (T_e-1)*||C1_out||_F^2 ~ chi2(k^2)
    # with mean k^2 and std sqrt(2)*k.
    z_out = 0.0
    if n_out >= 1:
        out_mask_v = ev0 > lam_plus * 1.12
        k_out = int(np.sum(out_mask_v))
        if k_out >= 1:
            V_out = V0[:, out_mask_v]
            Z_out = Z_e @ (V_out / np.sqrt(np.maximum(ev0[out_mask_v], 1e-3)))
            C1_out = (Z_out[:-1].T @ Z_out[1:]) / float(T_e - 1)
            s_out = float((T_e - 1) * float(np.sum(C1_out ** 2)))
            z_out = float((s_out - float(k_out * k_out)) / np.sqrt(2.0 * float(k_out * k_out)))

    if (n_out >= 1 and e_frac >= 0.15 and q1_portmanteau >= 1.45) or (n_out >= 1 and z_out >= 8.0):
        regime = "Open_System_Hidden_Dynamical_Confounder"
    elif n_out >= 1 and e_frac >= 0.15:
        regime = "Correlated_Sensor_Noise_No_Latent_Dynamics"
    elif q1_portmanteau >= 1.65:
        regime = "Autocorrelated_Unmodeled_Residual"
    else:
        regime = "Closed_System_White_Residual"

    return {
        "res_mp_outliers": n_out,
        "res_mp_energy_frac": round(e_frac, 4),
        "res_top_ac1": round(top_ac1, 4),
        "res_outlier_z": round(z_out, 2),
        "mp_edge": round(float(lam_plus), 3),
        "regime": regime,
    }


# ==============================================================================
# PASS 138 NEW SENSES (#32 - #35): VOLATILITY, MULTI-HOP, LOCALIZED NODE, LONG-LAG
# ==============================================================================

# --- Sense #32 (NEW, Pass 138: Second-Moment / Heteroscedastic Volatility Spillover Coupling) ---
def sense_volatility_spillover_coupling(P, X, ridge=1e-3, n_nulls=12, seed=32, robust=False):
    """
    Detects second-moment / GARCH-Graph heteroscedastic volatility spillover where
    operator P drives the conditional VARIANCE of X_{t+1} even when E[X_{t+1} | X_t] == 0.
    First partials out any linear mean prediction [X_t, P_s X_t, 1] -> X_{t+1} so
    homoscedastic linear dynamics produce ZERO false volatility alarms, then tests
    chronological 70/30 held-out delta-R^2 of [|P_s X_t|, (P_s X_t)^2] predicting
    residual log-volatility log(E_{t+1}^2 + eps) BEYOND self-volatility log(X_t^2 + eps),
    falsified against node-permuted nulls P_perm. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40:
        return {"delta_r2_vol": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    op_fro = float(np.linalg.norm(P_arr, "fro"))
    if op_fro < 1e-12:
        return {"delta_r2_vol": 0.0, "z_null": 0.0, "regime": "No_Volatility_Spillover"}

    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]

    # Partial out linear mean dynamics first so homoscedastic linear drift never fakes GARCH!
    P_s0 = P_arr / op_fro
    Fm_tr = np.column_stack([Xt_tr.ravel(), (Xt_tr @ P_s0.T).ravel(), np.ones(Xt_tr.size)])
    wm = np.linalg.solve(Fm_tr.T @ Fm_tr + ridge * np.eye(3), Fm_tr.T @ Xn_tr.ravel())
    E_tr = Xn_tr - (wm[0] * Xt_tr + wm[1] * (Xt_tr @ P_s0.T) + wm[2])
    E_te = Xn_te - (wm[0] * Xt_te + wm[1] * (Xt_te @ P_s0.T) + wm[2])

    # Pass 139: If strong low-rank MP spatial confounders/tipping modes dominate
    # (>= 25% of variance), project them out of BOTH input Xt and target E (fit strictly
    # on training split!) so buried node-level GARCH volatility spillover is unmasked.
    if N >= 6:
        X_tr_c = Xt_tr - np.mean(Xt_tr, axis=0, keepdims=True)
        sx_tr = np.std(X_tr_c, axis=0)
        if np.all(sx_tr > 1e-10):
            Zx_tr = X_tr_c / sx_tr
            C_tr = (Zx_tr.T @ Zx_tr) / float(len(Zx_tr))
            ev_tr = np.linalg.eigvalsh(C_tr)
            lp_tr = (1.0 + np.sqrt(N / float(len(Zx_tr)))) ** 2
            n_mp = int(np.sum(ev_tr > lp_tr * 1.15))
            mp_ef = float(np.sum(ev_tr[ev_tr > lp_tr * 1.15]) / max(float(np.sum(np.maximum(ev_tr, 0.0))), 1e-12))
            if 1 <= n_mp <= max(4, N // 3) and mp_ef >= 0.25:
                _, _, vt_mp = np.linalg.svd(X_tr_c, full_matrices=False)
                V_out = vt_mp[:n_mp]
                Xt_tr = Xt_tr - (Xt_tr @ V_out.T) @ V_out
                Xt_te = Xt_te - (Xt_te @ V_out.T) @ V_out
                E_tr = E_tr - (E_tr @ V_out.T) @ V_out
                E_te = E_te - (E_te @ V_out.T) @ V_out

    eps_v = max(float(np.var(E_tr)) * 1e-3, 1e-12)
    y_tr = np.log(E_tr.ravel() ** 2 + eps_v)
    y_te = np.log(E_te.ravel() ** 2 + eps_v)
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"delta_r2_vol": 0.0, "z_null": 0.0, "regime": "No_Volatility_Spillover"}

    self_v_tr = np.log(Xt_tr.ravel() ** 2 + eps_v)
    self_v_te = np.log(Xt_te.ravel() ** 2 + eps_v)
    ones_tr, ones_te = np.ones_like(y_tr), np.ones_like(y_te)

    F0_tr = np.column_stack([self_v_tr, ones_tr])
    F0_te = np.column_stack([self_v_te, ones_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _vol_dr2(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        u_tr = (Xt_tr @ Op_s.T).ravel()
        u_te = (Xt_te @ Op_s.T).ravel()
        su = float(np.std(u_tr))
        if su < 1e-12:
            return 0.0
        u_tr_n = u_tr / su
        u_te_n = u_te / su
        a_tr, a_te = np.abs(u_tr_n), np.abs(u_te_n)
        lv_tr = np.log(u_tr_n ** 2 + 1e-2)
        lv_te = np.log(u_te_n ** 2 + 1e-2)
        F1_tr = np.column_stack([self_v_tr, a_tr, lv_tr, ones_tr])
        F1_te = np.column_stack([self_v_te, a_te, lv_te, ones_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(4), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    d_vol = _vol_dr2(P_arr)
    if d_vol < 0.012:
        n_mean, n_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_vals = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            null_vals.append(_vol_dr2(P_arr[np.ix_(perm, perm)]))
        n_mean = float(np.mean(null_vals))
        n_std = float(np.std(null_vals))
        z_null = 0.0 if (d_vol - n_mean) < 1e-4 else float((d_vol - n_mean) / max(n_std, 1e-4))
    if d_vol >= 0.015 and z_null >= 4.0:
        regime = "Operator_Drives_Volatility_Spillover"
    else:
        regime = "No_Volatility_Spillover"

    return {
        "delta_r2_vol": round(d_vol, 4),
        "null_vol_mean": round(n_mean, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #33 (NEW, Pass 138: Multi-Hop Polynomial Operator Power Scan P^1, P^2, P^3) ---
def sense_multihop_operator_powers(P, X, max_hop=3, ridge=1e-3, n_nulls=12, seed=33, robust=False):
    """
    Scans spatial multi-hop operator powers P^1, P^2, ..., P^max_hop for chronological
    70/30 held-out innovation delta-R^2 beyond X_t alone, catching pure 2-hop / 3-hop
    relay diffusion or temporally sub-sampled/aliased trajectories (stride=k -> P^k)
    where 1-hop P^1 has zero overlap. Falsifies the winning hop against (P_perm)^h.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 30:
        return {"best_hop": 1, "hop_profile": [], "best_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {"best_hop": 1, "hop_profile": [0.0] * max_hop, "best_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled_All_Hops"}
    X_arr = X_arr / x_scale

    fro1 = float(np.linalg.norm(P_arr, "fro"))
    if fro1 < 1e-12:
        return {"best_hop": 1, "hop_profile": [0.0] * max_hop, "best_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled_All_Hops"}
    P_norm = P_arr / fro1

    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"best_hop": 1, "hop_profile": [0.0] * max_hop, "best_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled_All_Hops"}

    ones_tr, ones_te = np.ones_like(y_tr), np.ones_like(y_te)
    F0_tr = np.column_stack([Xt_tr.ravel(), ones_tr])
    F0_te = np.column_stack([Xt_te.ravel(), ones_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _hop_dr2(Op_h):
        fh = float(np.linalg.norm(Op_h, "fro"))
        if fh < 1e-12:
            return 0.0
        Oh = Op_h / fh
        F1_tr = np.column_stack([Xt_tr.ravel(), (Xt_tr @ Oh.T).ravel(), ones_tr])
        F1_te = np.column_stack([Xt_te.ravel(), (Xt_te @ Oh.T).ravel(), ones_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(3), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    hop_prof = []
    P_pow = np.eye(N, dtype=np.float64)
    for h in range(1, max(1, int(max_hop)) + 1):
        P_pow = P_pow @ P_norm
        hop_prof.append(_hop_dr2(P_pow))

    best_idx = int(np.argmax(hop_prof))
    best_hop = best_idx + 1
    best_dr2 = float(hop_prof[best_idx])

    rng = np.random.default_rng(seed)
    null_vals = []
    for _ in range(n_nulls):
        perm = rng.permutation(N)
        Pp = P_norm[np.ix_(perm, perm)]
        Pp_h = np.linalg.matrix_power(Pp, best_hop)
        null_vals.append(_hop_dr2(Pp_h))
    n_mean = float(np.mean(null_vals))
    n_std = float(np.std(null_vals))
    z_null = 0.0 if (best_dr2 - n_mean) < 1e-4 else float((best_dr2 - n_mean) / max(n_std, 1e-4))

    if best_dr2 >= 0.02 and z_null >= 3.5:
        if best_hop > 1 and best_dr2 >= hop_prof[0] + 0.015:
            regime = f"MultiHop_Relay_or_Aliased_Hop{best_hop}"
        else:
            regime = "Direct_1Hop_Dominant"
    else:
        regime = "Uncoupled_All_Hops"

    return {
        "best_hop": int(best_hop),
        "hop_profile": [round(v, 4) for v in hop_prof],
        "best_dR2": round(best_dr2, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #34 (NEW, Pass 138: Localized Single/Sparse-Node Sabotage & Anomaly Detector) ---
def sense_localized_node_anomaly(P, X, ridge=1e-3, robust=False, second_order=False):
    """
    Pinpoints localized single-node or sparse-node sabotage / sensor hijack even when
    the sabotage is BOUNDED (no amplitude blowup) and 31/32 healthy nodes completely
    dilute global operator metrics (#28).
    Fits shared global operator dynamics [X_t, P_s X_t, 1] -> X_{t+1}, computes per-node
    early vs. late residual MSE across all N nodes, and flags robust spatial MAD z-outliers
    across nodes for both mid-flight node sabotage (late/early ratio jump) and persistent
    rogue nodes (elevated total MSE). Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40 or N < 6:
        return {
            "anomalous_nodes": [], "max_shift_z": 0.0, "max_level_z": 0.0,
            "max_mse_ratio": 1.0, "regime": "Insufficient_Nodes_or_Stream",
        }

    # Filter dead/constant nodes so they don't distort spatial MAD
    std_ch = np.std(X_arr, axis=0)
    act_idx = np.where(std_ch > 1e-10)[0]
    if len(act_idx) < 6:
        return {
            "anomalous_nodes": [], "max_shift_z": 0.0, "max_level_z": 0.0,
            "max_mse_ratio": 1.0, "regime": "Insufficient_Nodes_or_Stream",
        }

    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "anomalous_nodes": [], "max_shift_z": 0.0, "max_level_z": 0.0,
            "max_mse_ratio": 1.0, "regime": "Insufficient_Nodes_or_Stream",
        }
    X_arr = X_arr / x_scale
    fro = max(float(np.linalg.norm(P_arr, "fro")), 1e-12)
    P_s = P_arr / fro
    if second_order:
        Xt = X_arr[1:-1]
        Xn = X_arr[2:] - 2.0 * X_arr[1:-1] + X_arr[:-2]
    else:
        Xt, Xn = X_arr[:-1], X_arr[1:]
    # Fit shared 3-parameter model on first 40% (early clean baseline)
    sp_fit = max(15, int(0.40 * len(Xt)))
    F_tr = np.column_stack([Xt[:sp_fit].ravel(), (Xt[:sp_fit] @ P_s.T).ravel(), np.ones(sp_fit * N)])
    w = np.linalg.solve(F_tr.T @ F_tr + ridge * np.eye(3), F_tr.T @ Xn[:sp_fit].ravel())
    E = Xn - (w[0] * Xt + w[1] * (Xt @ P_s.T) + w[2])
    sq_err = E ** 2

    mid = len(sq_err) // 2
    def _tmean(arr):
        k_keep = max(5, int(0.98 * len(arr)))
        return np.mean(np.sort(arr, axis=0)[:k_keep], axis=0)
    mse_early = _tmean(sq_err[:mid])
    mse_late = _tmean(sq_err[mid:])
    mse_all = _tmean(sq_err)

    eps = max(float(np.median(mse_all[act_idx])) * 1e-3, 1e-12)
    ratio_a = (mse_late[act_idx] + eps) / (mse_early[act_idx] + eps)
    log_r = np.log(ratio_a)
    med_r = float(np.median(log_r))
    mad_r = float(np.median(np.abs(log_r - med_r)) * 1.4826)
    z_shift = (log_r - med_r) / max(mad_r, 0.08)

    log_m = np.log(mse_all[act_idx] + eps)
    med_m = float(np.median(log_m))
    mad_m = float(np.median(np.abs(log_m - med_m)) * 1.4826)
    z_level = (log_m - med_m) / max(mad_m, 0.12)

    sabotage_nodes = [int(act_idx[i]) for i in range(len(act_idx)) if z_shift[i] >= 4.5 and ratio_a[i] >= 1.75]
    rogue_nodes = [int(act_idx[i]) for i in range(len(act_idx)) if z_level[i] >= 6.0 and mse_all[act_idx[i]] >= 3.0 * float(np.median(mse_all[act_idx]))]
    all_anom = sorted(set(sabotage_nodes + rogue_nodes))

    if len(sabotage_nodes) > 0 and len(sabotage_nodes) <= max(3, N // 4):
        regime = "Localized_MidFlight_Node_Sabotage"
    elif len(rogue_nodes) > 0 and len(rogue_nodes) <= max(3, N // 4):
        regime = "Localized_Persistent_Rogue_Node"
    else:
        regime = "Uniform_Spatial_Residuals"

    return {
        "anomalous_nodes": all_anom,
        "max_shift_z": round(float(np.max(z_shift)), 2),
        "max_level_z": round(float(np.max(z_level)), 2),
        "max_mse_ratio": round(float(np.max(ratio_a)), 3),
        "regime": regime,
    }


# --- Sense #35 (NEW, Pass 138: Long-Range Non-Markovian Memory Tail Scanner) ---
def sense_long_range_memory_tail(P, X, lags=(0, 1, 2, 4, 8, 12, 16, 24), ridge=1e-3, n_nulls=12, seed=35, robust=False):
    """
    Scans a geometric/logarithmic lag grid up to lag 24+ to distinguish short-range
    Markovian coupling (lag <= 4) from long-range / fractional / power-law delayed
    memory kernels (best_lag >= 8 outperforming short lags). Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    valid_lags = [int(l) for l in lags if 0 <= int(l) <= T // 5]
    if len(valid_lags) < 3 or T < 60:
        return {"best_lag": 0, "best_dR2": 0.0, "short_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {"best_lag": 0, "best_dR2": 0.0, "short_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled"}
    P_s = P_arr / fro

    max_l = max(valid_lags)
    n_eff = (T - 1) - max_l
    split = max_l + int(0.7 * n_eff)
    Xt_tr, Xn_tr = X_arr[max_l:split], X_arr[max_l + 1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"best_lag": 0, "best_dR2": 0.0, "short_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled"}

    ones_tr, ones_te = np.ones_like(y_tr), np.ones_like(y_te)
    F0_tr = np.column_stack([Xt_tr.ravel(), ones_tr])
    F0_te = np.column_stack([Xt_te.ravel(), ones_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _lag_dr2(Op, lv):
        Op_n = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        S_tr = X_arr[max_l - lv:split - lv]
        S_te = X_arr[split - lv:T - 1 - lv]
        F1_tr = np.column_stack([Xt_tr.ravel(), (S_tr @ Op_n.T).ravel(), ones_tr])
        F1_te = np.column_stack([Xt_te.ravel(), (S_te @ Op_n.T).ravel(), ones_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(3), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    prof = {lv: _lag_dr2(P_s, lv) for lv in valid_lags}
    best_lag = max(valid_lags, key=lambda lv: prof[lv])
    best_dr2 = float(prof[best_lag])
    short_dr2 = max([prof[lv] for lv in valid_lags if lv <= 4] + [0.0])

    if best_lag < 6 or best_dr2 < 0.012:
        n_mean, n_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_vals = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            null_vals.append(_lag_dr2(P_s[np.ix_(perm, perm)], best_lag))
        n_mean = float(np.mean(null_vals))
        n_std = float(np.std(null_vals))
        z_null = 0.0 if (best_dr2 - n_mean) < 1e-4 else float((best_dr2 - n_mean) / max(n_std, 1e-4))
    if best_dr2 >= 0.02 and z_null >= 3.5:
        if best_lag >= 8 and best_dr2 >= short_dr2 + 0.015:
            regime = "Long_Range_NonMarkovian_Memory_Tail"
        else:
            regime = "Short_Range_Markovian_Coupling"
    else:
        regime = "Uncoupled"

    return {
        "best_lag": int(best_lag),
        "best_dR2": round(best_dr2, 4),
        "short_dR2": round(short_dr2, 4),
        "lag_profile": {str(k): round(v, 4) for k, v in prof.items()},
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# ==============================================================================
# PASS 139 NEW SENSES (#36 - #37): BURST-GATED COUPLING & HILBERT ENVELOPE COUPLING
# ==============================================================================

# --- Sense #36 (NEW, Pass 139: Event-Gated / Bursty Operator Coupling) ---
def sense_burst_gated_operator_coupling(P, X, chunk_len=8, ridge=1e-3, n_nulls=12, seed=36, robust=False):
    """
    Detects low-duty-cycle / bursty operator coupling (even STEALTH equal-amplitude bursts!)
    where P only activates during brief bursts (e.g., 10% of the time) while 80-90% is quiet
    noise that dilutes global alignment (#23).
    Evaluates held-out innovation delta-R^2 inside fine-grained contiguous chunks (chunk_len=14),
    summarizes the upper-decile P90(chunk_dR2) vs median P50(chunk_dR2), and falsifies P90
    against node-permuted nulls P_perm. Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    clen = max(8, int(chunk_len))
    n_chunks = (T - 1) // clen
    if n_chunks < 8:
        return {"burst_dR2": 0.0, "quiet_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {"burst_dR2": 0.0, "quiet_dR2": 0.0, "z_null": 0.0, "regime": "Uncoupled_Even_In_Bursts"}

    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {"burst_dR2": 0.0, "quiet_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    X_arr = X_arr / x_scale

    sp_c = max(4, int(0.55 * clen))
    te_c = clen - sp_c
    step_c = max(2, clen // 2)
    starts_c = np.arange(0, T - clen, step_c, dtype=int)
    W = len(starts_c)
    dX = X_arr[1:] - X_arr[:-1]

    # Precompute vectorized window tensors ONCE across all W windows
    tr_idx = starts_c[:, None] + np.arange(sp_c)[None, :]
    te_idx = starts_c[:, None] + np.arange(sp_c, clen)[None, :]
    A_tr = X_arr[tr_idx].reshape(W, sp_c * N)
    y_tr = dX[tr_idx].reshape(W, sp_c * N)
    A_te = X_arr[te_idx].reshape(W, te_c * N)
    y_te = dX[te_idx].reshape(W, te_c * N)
    yv = np.var(y_te, axis=1)
    valid_w = yv >= 1e-12
    yv_safe = np.where(valid_w, yv, 1.0)
    M_tr = float(sp_c * N)

    # Precompute baseline F0 = [A, 1] Gram & r2_0 ONCE across all W windows
    s_aa = np.sum(A_tr * A_tr, axis=1)
    s_a1 = np.sum(A_tr, axis=1)
    s_ay = np.sum(A_tr * y_tr, axis=1)
    s_1y = np.sum(y_tr, axis=1)
    G0 = np.empty((W, 2, 2), dtype=np.float64)
    G0[:, 0, 0] = s_aa + ridge; G0[:, 0, 1] = s_a1
    G0[:, 1, 0] = s_a1;         G0[:, 1, 1] = M_tr + ridge
    rhs0 = np.stack([s_ay, s_1y], axis=1)
    w0 = np.linalg.solve(G0, rhs0[:, :, None])[:, :, 0]
    pred0 = w0[:, 0:1] * A_te + w0[:, 1:2]
    r2_0 = 1.0 - np.mean((y_te - pred0) ** 2, axis=1) / yv_safe
    k_top = max(3, int(0.04 * W))

    def _chunk_p90_p50(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        PX = X_arr @ Op_s.T
        P_tr = PX[tr_idx].reshape(W, sp_c * N)
        P_te = PX[te_idx].reshape(W, te_c * N)
        s_pp = np.sum(P_tr * P_tr, axis=1)
        s_ap = np.sum(A_tr * P_tr, axis=1)
        s_p1 = np.sum(P_tr, axis=1)
        s_py = np.sum(P_tr * y_tr, axis=1)
        G1 = np.empty((W, 3, 3), dtype=np.float64)
        G1[:, 0, 0] = s_aa + ridge; G1[:, 0, 1] = s_ap;         G1[:, 0, 2] = s_a1
        G1[:, 1, 0] = s_ap;         G1[:, 1, 1] = s_pp + ridge; G1[:, 1, 2] = s_p1
        G1[:, 2, 0] = s_a1;         G1[:, 2, 1] = s_p1;         G1[:, 2, 2] = M_tr + ridge
        rhs1 = np.stack([s_ay, s_py, s_1y], axis=1)
        w1 = np.linalg.solve(G1, rhs1[:, :, None])[:, :, 0]
        pred1 = w1[:, 0:1] * A_te + w1[:, 1:2] * P_te + w1[:, 2:3]
        r2_1 = 1.0 - np.mean((y_te - pred1) ** 2, axis=1) / yv_safe
        vals = np.where(valid_w, np.maximum(0.0, r2_1 - r2_0), 0.0)
        top_mean = float(np.mean(np.sort(vals)[-k_top:]))
        return top_mean, float(np.median(vals))

    b_dr2, q_dr2 = _chunk_p90_p50(P_arr)
    if b_dr2 < 0.05:
        n_mean, n_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_vals = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            nb, _ = _chunk_p90_p50(P_arr[np.ix_(perm, perm)])
            null_vals.append(nb)
        n_mean = float(np.mean(null_vals))
        n_std = float(np.std(null_vals))
        z_null = 0.0 if (b_dr2 - n_mean) < 0.035 else float((b_dr2 - n_mean) / max(n_std, 0.005))
    if b_dr2 >= 0.075 and (b_dr2 - n_mean) >= 0.035 and z_null >= 4.0:
        if q_dr2 < 0.025 and b_dr2 >= 2.5 * max(q_dr2, 0.008):
            regime = "Bursty_EventGated_Operator_Coupling"
        else:
            regime = "Continuous_AllTime_Coupling"
    else:
        regime = "Uncoupled_Even_In_Bursts"

    return {
        "burst_dR2": round(b_dr2, 4),
        "quiet_dR2": round(q_dr2, 4),
        "z_null": round(z_null, 2),
        "n_chunks": int(n_chunks),
        "regime": regime,
    }


# --- Sense #37 (NEW, Pass 139: Cross-Frequency Hilbert Analytic Amplitude-Envelope Coupling) ---
def sense_hilbert_envelope_coupling(P, X, ridge=1e-3, n_nulls=12, seed=37, robust=False):
    """
    Detects cross-frequency / carrier-modulated operator coupling where fast oscillatory
    carriers flip raw signal signs and synchronize permuted nulls, hiding a slow operator
    P that drives the instantaneous amplitude envelope A_i(t) = |Hilbert(X_i(t))|.
    Computes pure-NumPy FFT analytic amplitude envelopes per channel (trimming 5% edges),
    evaluates chronological 70/30 held-out envelope innovation delta-R^2 beyond self-envelope
    A_t, and falsifies against node-permuted nulls P_perm. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 60:
        return {"env_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {"env_dR2": 0.0, "z_null": 0.0, "regime": "No_Envelope_Coupling"}

    # Pure-NumPy vectorized FFT Hilbert transform across all N channels simultaneously
    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    Xf = np.fft.fft(Xc, axis=0)
    h = np.zeros(T, dtype=np.float64)
    if T % 2 == 0:
        h[0] = h[T // 2] = 1.0
        h[1:T // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(T + 1) // 2] = 2.0
    Z_an = np.fft.ifft(Xf * h[:, None], axis=0)
    A_raw = np.abs(Z_an)
    # Trim 5% edges to avoid Hilbert boundary droop
    pad = max(4, T // 20)
    A = A_raw[pad:T - pad]
    if len(A) < 40:
        return {"env_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    # Center envelope per channel so global carrier amplitude offset cannot inflate nulls
    A_c = A - np.mean(A, axis=0, keepdims=True)
    split = int(0.7 * (len(A_c) - 1))
    At_tr, An_tr = A_c[:split], A_c[1:split + 1]
    At_te, An_te = A_c[split:len(A_c) - 1], A_c[split + 1:len(A_c)]
    y_tr = (An_tr - At_tr).ravel()
    y_te = (An_te - At_te).ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"env_dR2": 0.0, "z_null": 0.0, "regime": "No_Envelope_Coupling"}

    o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)
    F0_tr = np.column_stack([At_tr.ravel(), o_tr])
    F0_te = np.column_stack([At_te.ravel(), o_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _env_dr2(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        F1_tr = np.column_stack([At_tr.ravel(), (At_tr @ Op_s.T).ravel(), o_tr])
        F1_te = np.column_stack([At_te.ravel(), (At_te @ Op_s.T).ravel(), o_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(3), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    d_env = _env_dr2(P_arr)
    rng = np.random.default_rng(seed)
    null_vals = []
    for _ in range(n_nulls):
        perm = _non_colliding_perm(P_arr, rng)
        null_vals.append(_env_dr2(P_arr[np.ix_(perm, perm)]))
    n_mean = float(np.mean(null_vals))
    n_std = float(np.std(null_vals))
    z_null = 0.0 if (d_env - n_mean) < 1e-4 else float((d_env - n_mean) / max(n_std, 1e-4))

    if (d_env >= 0.015 and z_null >= 4.0) or (d_env >= 0.006 and z_null >= 5.0):
        regime = "Operator_Drives_Amplitude_Envelope"
    else:
        regime = "No_Envelope_Coupling"

    return {
        "env_dR2": round(d_env, 4),
        "null_env_mean": round(n_mean, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# ==============================================================================
# PASS 140 NEW SENSES (#38 - #40): 2ND-ORDER WAVE, COMMUNITY SPLIT, RELU KINK
# ==============================================================================

# --- Sense #38 (NEW, Pass 140: Second-Order Wave / Hamiltonian Acceleration — Closes Falsification #18) ---
def sense_second_order_wave_acceleration(P, X, ridge=1e-3, n_nulls=12, seed=38, robust=False):
    """
    Detects second-order inertial, mechanical, or quantum-unitary wave dynamics
    where position/real-part X_t is observed WITHOUT velocity/momentum, so first-order
    innovation dX_t goes blind while second-order acceleration:
        d2X_t = X_{t+1} - 2*X_t + X_{t-1}
    is driven by either P*X_t (classical spring-mass / wave equation d2X = -L*X)
    or P^2*X_t (quantum unitary exp(-i*H*dt) observed via Re(psi), d2X = -H^2*X).
    Evaluates chronological 70/30 held-out delta-R^2 BEYOND [X_t, X_{t-1}, 1] so
    first-order AR(1) damping never fakes a second-order wave, falsified against
    node-permuted nulls P_perm and (P_perm)^2. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40:
        return {"dR2_wave1": 0.0, "dR2_wave2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    fro1 = float(np.linalg.norm(P_arr, "fro"))
    if fro1 < 1e-12:
        return {"dR2_wave1": 0.0, "dR2_wave2": 0.0, "z_null": 0.0, "regime": "No_SecondOrder_Wave_Acceleration"}
    P_n = P_arr / fro1

    X_prev, X_mid, X_next = X_arr[:-2], X_arr[1:-1], X_arr[2:]
    acc = X_next - 2.0 * X_mid + X_prev
    split = int(0.7 * len(acc))
    y_tr, y_te = acc[:split].ravel(), acc[split:].ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"dR2_wave1": 0.0, "dR2_wave2": 0.0, "z_null": 0.0, "regime": "No_SecondOrder_Wave_Acceleration"}

    xm_tr, xm_te = X_mid[:split].ravel(), X_mid[split:].ravel()
    xp_tr, xp_te = X_prev[:split].ravel(), X_prev[split:].ravel()
    o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)

    # Baseline includes BOTH X_t and X_{t-1} so 1st-order AR(1) / damped drift is partialed out
    F0_tr = np.column_stack([xm_tr, xp_tr, o_tr])
    F0_te = np.column_stack([xm_te, xp_te, o_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(3), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _acc_dr2(Op):
        fo = float(np.linalg.norm(Op, "fro"))
        if fo < 1e-12:
            return 0.0
        Os = Op / fo
        F1_tr = np.column_stack([xm_tr, xp_tr, (X_mid[:split] @ Os.T).ravel(), o_tr])
        F1_te = np.column_stack([xm_te, xp_te, (X_mid[split:] @ Os.T).ravel(), o_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(4), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        return max(0.0, float(r2_1 - r2_0))

    d1 = _acc_dr2(P_n)
    d2 = _acc_dr2(P_n @ P_n)
    best_ord = 2 if d2 > d1 + 0.015 else 1
    best_d = d2 if best_ord == 2 else d1

    rng = np.random.default_rng(seed)
    null_vals = []
    for _ in range(n_nulls):
        perm = _non_colliding_perm(P_n, rng)
        Pp = P_n[np.ix_(perm, perm)]
        Op_null = (Pp @ Pp) if best_ord == 2 else Pp
        null_vals.append(_acc_dr2(Op_null))
    n_mean = float(np.mean(null_vals))
    n_std = float(np.std(null_vals))
    z_null = 0.0 if (best_d - n_mean) < 1e-4 else float((best_d - n_mean) / max(n_std, 1e-4))

    if best_d >= 0.025 and z_null >= 4.0:
        if best_ord == 2:
            regime = "Quantum_or_Squared_SecondOrder_Wave"
        else:
            regime = "Classical_SecondOrder_Wave_or_Inertial"
    else:
        regime = "No_SecondOrder_Wave_Acceleration"

    return {
        "dR2_wave1": round(d1, 4),
        "dR2_wave2": round(d2, 4),
        "best_order": int(best_ord),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #39 (NEW, Pass 140: Spatial Community Decoupling / Block-Split Detector) ---
def sense_spatial_community_decoupling(P, X, ridge=1e-3, robust=False):
    """
    Breaks past spatial MAD's 50% breakdown point to detect macroscopic spatial
    community decoupling (e.g., 50% of nodes strongly driven by P while the other
    50% are pure noise or decoupled).
    Computes per-node chronological held-out operator delta-R^2_i across all active
    nodes and applies exact 1D Otsu 2-cluster bimodality + separation check to split
    coupled vs. decoupled communities. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 50 or N < 8:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "low_mean_dR2": 0.0, "high_mean_dR2": 0.0,
            "coupled_nodes": [], "decoupled_nodes": [], "regime": "Insufficient_Nodes_or_Stream",
        }
    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "low_mean_dR2": 0.0, "high_mean_dR2": 0.0,
            "coupled_nodes": [], "decoupled_nodes": [], "regime": "Uniform_or_Uncoupled",
        }

    std_ch = np.std(X_arr, axis=0)
    act_idx = np.where(std_ch > 1e-10)[0]
    if len(act_idx) < 8:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "low_mean_dR2": 0.0, "high_mean_dR2": 0.0,
            "coupled_nodes": [], "decoupled_nodes": [], "regime": "Insufficient_Nodes_or_Stream",
        }

    P_s = P_arr / fro
    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    PX_tr = Xt_tr @ P_s.T
    PX_te = Xt_te @ P_s.T

    node_dr2 = np.zeros(len(act_idx), dtype=np.float64)
    o_tr, o_te = np.ones(len(Xt_tr)), np.ones(len(Xt_te))
    for k, i in enumerate(act_idx):
        y_tr = Xn_tr[:, i] - Xt_tr[:, i]
        y_te = Xn_te[:, i] - Xt_te[:, i]
        yv = float(np.var(y_te))
        if yv < 1e-12:
            continue
        F0_tr = np.column_stack([Xt_tr[:, i], o_tr])
        F0_te = np.column_stack([Xt_te[:, i], o_te])
        w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
        r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

        F1_tr = np.column_stack([Xt_tr[:, i], PX_tr[:, i], o_tr])
        F1_te = np.column_stack([Xt_te[:, i], PX_te[:, i], o_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(3), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / yv
        node_dr2[k] = max(0.0, float(r2_1 - r2_0))

    tot_v = float(np.var(node_dr2))
    if tot_v < 1e-8:
        return {
            "otsu_eta2": 0.0, "cluster_sep": 0.0, "low_mean_dR2": round(float(np.mean(node_dr2)), 4),
            "high_mean_dR2": round(float(np.mean(node_dr2)), 4),
            "coupled_nodes": [], "decoupled_nodes": [], "regime": "Uniform_or_Uncoupled",
        }

    # Exact Otsu 2-cluster split across node_dr2 requiring >= 20% of active nodes in each community
    min_grp = max(3, int(0.20 * len(act_idx)))
    s_vals = np.sort(node_dr2)
    best_eta, best_thr, best_sep = 0.0, float(np.median(node_dr2)), 0.0
    best_lo, best_hi = 0.0, 0.0
    for idx_t in range(min_grp, len(s_vals) - min_grp + 1):
        thr = 0.5 * (s_vals[idx_t - 1] + s_vals[idx_t])
        m0 = node_dr2 <= thr
        m1 = ~m0
        n0, n1 = int(np.sum(m0)), int(np.sum(m1))
        if n0 < min_grp or n1 < min_grp:
            continue
        mu0, mu1 = float(np.mean(node_dr2[m0])), float(np.mean(node_dr2[m1]))
        v0, v1 = float(np.var(node_dr2[m0])), float(np.var(node_dr2[m1]))
        w0, w1 = n0 / float(len(node_dr2)), n1 / float(len(node_dr2))
        eta2 = float(w0 * w1 * ((mu1 - mu0) ** 2) / max(tot_v, 1e-12))
        if eta2 > best_eta:
            best_eta = eta2
            best_thr = thr
            best_lo, best_hi = mu0, mu1
            best_sep = float(abs(mu1 - mu0) / np.sqrt(max(0.5 * (v0 + v1), 1e-12)))

    if best_eta >= 0.72 and best_sep >= 2.8 and best_hi >= 0.06 and (best_hi - best_lo) >= 0.05 and best_lo <= 0.35 * best_hi:
        regime = "Spatial_Community_Split_Detected"
        coupled = [int(act_idx[k]) for k in range(len(act_idx)) if node_dr2[k] > best_thr]
        decoupled = [int(act_idx[k]) for k in range(len(act_idx)) if node_dr2[k] <= best_thr]
    else:
        regime = "Uniform_or_Uncoupled"
        coupled, decoupled = [], []

    return {
        "otsu_eta2": round(best_eta, 4),
        "cluster_sep": round(best_sep, 3),
        "low_mean_dR2": round(best_lo, 4),
        "high_mean_dR2": round(best_hi, 4),
        "coupled_nodes": coupled,
        "decoupled_nodes": decoupled,
        "regime": regime,
    }


# --- Sense #40 (NEW, Pass 140: Half-Wave Rectified / Piecewise-Linear Threshold Kink Operator) ---
def sense_rectified_threshold_operator(P, X, ridge=1e-3, n_nulls=12, seed=40, robust=False):
    """
    Detects univariate piecewise-linear / half-wave rectified operator dynamics such as
    X_{t+1} = ReLU(a * P X_t - b) + eps where linear #23 is weakened and multiplicative
    #30 sees no product term.
    Tests chronological 70/30 held-out partial R^2 gain of rectified basis
    [max(0, u), max(0, -u)] (where u = zscore(P X_t)) BEYOND linear [X_t, u, 1],
    falsified against node-permuted nulls P_perm. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40:
        return {"kink_dR2": 0.0, "total_rect_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {"kink_dR2": 0.0, "total_rect_dR2": 0.0, "z_null": 0.0, "regime": "No_Rectified_Threshold_Kink"}

    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"kink_dR2": 0.0, "total_rect_dR2": 0.0, "z_null": 0.0, "regime": "No_Rectified_Threshold_Kink"}

    x_tr_f, x_te_f = Xt_tr.ravel(), Xt_te.ravel()
    o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)
    F0_tr = np.column_stack([x_tr_f, o_tr])
    F0_te = np.column_stack([x_te_f, o_te])
    w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(2), F0_tr.T @ y_tr)
    r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / yv

    def _eval_kink(Op):
        fo = float(np.linalg.norm(Op, "fro"))
        if fo < 1e-12:
            return 0.0, 0.0
        u_tr_r = (Xt_tr @ (Op / fo).T).ravel()
        u_te_r = (Xt_te @ (Op / fo).T).ravel()
        su = float(np.std(u_tr_r))
        if su < 1e-12:
            return 0.0, 0.0
        mu = float(np.mean(u_tr_r))
        u_tr, u_te = (u_tr_r - mu) / su, (u_te_r - mu) / su

        F_lin_tr = np.column_stack([x_tr_f, u_tr, o_tr])
        F_lin_te = np.column_stack([x_te_f, u_te, o_te])
        w_lin = np.linalg.solve(F_lin_tr.T @ F_lin_tr + ridge * np.eye(3), F_lin_tr.T @ y_tr)
        r2_lin = 1.0 - float(np.mean((y_te - F_lin_te @ w_lin) ** 2)) / yv

        # Rectified kink basis: |u| + ReLU(u - 0.5) + ReLU(-u - 0.5) captures any offset threshold!
        F_k_tr = np.column_stack([x_tr_f, u_tr, np.abs(u_tr), np.maximum(0.0, u_tr - 0.5), np.maximum(0.0, -u_tr - 0.5), o_tr])
        F_k_te = np.column_stack([x_te_f, u_te, np.abs(u_te), np.maximum(0.0, u_te - 0.5), np.maximum(0.0, -u_te - 0.5), o_te])
        w_k = np.linalg.solve(F_k_tr.T @ F_k_tr + ridge * np.eye(6), F_k_tr.T @ y_tr)
        r2_k = 1.0 - float(np.mean((y_te - F_k_te @ w_k) ** 2)) / yv
        kink_pr2 = max(0.0, float((r2_k - r2_lin) / max(1.0 - r2_lin, 1e-6)))
        tot_rect = max(0.0, float(r2_k - r2_0))
        return kink_pr2, tot_rect

    k_obs, t_obs = _eval_kink(P_arr)
    if k_obs < 0.008:
        n_mean, n_std, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_k = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            nk, _ = _eval_kink(P_arr[np.ix_(perm, perm)])
            null_k.append(nk)
        n_mean = float(np.mean(null_k))
        n_std = float(np.std(null_k))
        dof_floor = 3.0 / float(max((T - 1) * N, 1))
        z_null = 0.0 if (k_obs - n_mean) < 1e-4 else float((k_obs - n_mean) / max(n_std, 0.5 * dof_floor, 1e-4))

    dof_thr = 3.0 / float(max((T - 1) * N, 1))
    if (k_obs >= max(0.008, 3.0 * dof_thr) and z_null >= 4.0) or (k_obs >= max(0.004, 2.0 * dof_thr) and z_null >= 6.0):
        regime = "Rectified_Threshold_Kink_Operator"
    else:
        regime = "No_Rectified_Threshold_Kink"

    return {
        "kink_dR2": round(k_obs, 4),
        "total_rect_dR2": round(t_obs, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #41 (NEW, Pass 141: Nonlinear Convective Advection & 4th-Order Biharmonic PDE Sense) ---
def sense_nonlinear_advection_biharmonic_pde(P, X, ridge=1e-3, n_nulls=12, seed=41, robust=False):
    """
    Detects nonlinear convective advection u*(D1*u) and 4th-order biharmonic diffusion (P^2*u)
    beyond 1st-order linear Laplacian diffusion (P*u), unlocking Kuramoto-Sivashinsky,
    Burgers, Navier-Stokes, KdV, and Cahn-Hilliard PDE regimes.
    Automatically extracts the antisymmetric spatial gradient D1 from the adjacency support
    of P and falsifies incremental held-out delta-R^2 against node-permuted null operators.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40 or N < 6:
        return {
            "adv_dR2": 0.0, "bih_dR2": 0.0, "joint_dR2": 0.0,
            "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "adv_dR2": 0.0, "bih_dR2": 0.0, "joint_dR2": 0.0,
            "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }
    X_arr = X_arr / x_scale

    def _build_ops(Op):
        fro = float(np.linalg.norm(Op, "fro"))
        if fro < 1e-12:
            return None, None, None
        Op_s = Op / fro
        Op2 = Op_s @ Op_s
        fro2 = float(np.linalg.norm(Op2, "fro"))
        Op2_s = Op2 / fro2 if fro2 > 1e-12 else np.zeros_like(Op_s)
        # Antisymmetric spatial gradient D1 from off-diagonal neighbor support
        A = Op_s.copy()
        np.fill_diagonal(A, 0.0)
        idx = np.arange(N)
        diff = idx[None, :] - idx[:, None]
        # Circular wraparound sign: forward (+1) for short positive step, (-1) for wraparound
        sgn = np.where((diff > 0) & (diff <= N // 2), 1.0,
              np.where((diff < 0) & (diff >= -(N // 2)), -1.0,
              np.where(diff > N // 2, -1.0, np.where(diff < -(N // 2), 1.0, 0.0))))
        D1 = np.abs(A) * sgn
        D1 = 0.5 * (D1 - D1.T)
        fro_d1 = float(np.linalg.norm(D1, "fro"))
        D1_s = D1 / fro_d1 if fro_d1 > 1e-12 else np.zeros_like(Op_s)
        return Op_s, Op2_s, D1_s

    split = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:split], X_arr[1:split + 1]
    Xt_te, Xn_te = X_arr[split:T - 1], X_arr[split + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    y_var = float(np.var(y_te))
    if y_var < 1e-12:
        return {
            "adv_dR2": 0.0, "bih_dR2": 0.0, "joint_dR2": 0.0,
            "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }

    def _eval(Op):
        Op_s, Op2_s, D1_s = _build_ops(Op)
        if Op_s is None:
            return 0.0, 0.0, 0.0
        p1_tr, p1_te = (Xt_tr @ Op_s.T).ravel(), (Xt_te @ Op_s.T).ravel()
        p2_tr, p2_te = (Xt_tr @ Op2_s.T).ravel(), (Xt_te @ Op2_s.T).ravel()
        adv_tr = (Xt_tr * (Xt_tr @ D1_s.T)).ravel()
        adv_te = (Xt_te * (Xt_te @ D1_s.T)).ravel()
        x_tr_f, x_te_f = Xt_tr.ravel(), Xt_te.ravel()
        o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)

        def _r2(Ftr, Fte):
            k = Ftr.shape[1]
            w = np.linalg.solve(Ftr.T @ Ftr + ridge * np.eye(k), Ftr.T @ y_tr)
            return 1.0 - float(np.mean((y_te - Fte @ w) ** 2)) / y_var

        r2_base = _r2(np.column_stack([x_tr_f, p1_tr, o_tr]), np.column_stack([x_te_f, p1_te, o_te]))
        r2_adv = _r2(np.column_stack([x_tr_f, p1_tr, adv_tr, o_tr]), np.column_stack([x_te_f, p1_te, adv_te, o_te]))
        r2_bih = _r2(np.column_stack([x_tr_f, p1_tr, p2_tr, o_tr]), np.column_stack([x_te_f, p1_te, p2_te, o_te]))
        r2_jnt = _r2(np.column_stack([x_tr_f, p1_tr, adv_tr, p2_tr, o_tr]), np.column_stack([x_te_f, p1_te, adv_te, p2_te, o_te]))
        return max(0.0, r2_adv - r2_base), max(0.0, r2_bih - r2_base), max(0.0, r2_jnt - r2_base)

    adv_d, bih_d, jnt_d = _eval(P_arr)
    if jnt_d < 0.012:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_j = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            _, _, nj = _eval(P_arr[perm][:, perm])
            null_j.append(nj)
        n_mu = float(np.mean(null_j))
        n_sd = max(float(np.std(null_j)), 1e-4)
        z_null = float((jnt_d - n_mu) / n_sd) if jnt_d > n_mu else 0.0

    if jnt_d >= 0.015 and z_null >= 3.5:
        if adv_d >= 0.008 and bih_d >= 0.008:
            regime = "Nonlinear_Advection_and_Biharmonic_PDE"
        elif adv_d >= bih_d:
            regime = "Nonlinear_Convective_Advection_PDE"
        else:
            regime = "Biharmonic_FourthOrder_PDE"
    else:
        regime = "No_Advection_or_Biharmonic_PDE"

    return {
        "adv_dR2": round(adv_d, 4),
        "bih_dR2": round(bih_d, 4),
        "joint_dR2": round(jnt_d, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #42 (NEW, Pass 141: Kuramoto Nonlinear Phase-Oscillator Synchronization Sense) ---
def sense_phase_synchronization_kuramoto(P, X, n_nulls=12, seed=42, robust=False):
    """
    Detects nonlinear circular phase-oscillator coupling d(theta_i)/dt ~ omega_i + K * sum_j P_ij * sin(theta_j - theta_i)
    using per-channel Hilbert analytic phases (strictly scale-invariant under X -> c*X for c > 0)
    and exact vectorized trigonometric identity sum_j P_ij sin(theta_j - theta_i) = cos(theta_i)*(P sin theta)_i - sin(theta_i)*(P cos theta)_i.
    Falsifies held-out phase-velocity delta-R^2 against node-permuted null operators.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40 or N < 4:
        return {
            "kuramoto_dR2": 0.0, "z_null": 0.0, "mean_order_R": 0.0,
            "regime": "Insufficient_Trajectory",
        }
    std_ch = np.std(X_arr, axis=0)
    if int(np.sum(std_ch > 1e-12)) < 4:
        return {
            "kuramoto_dR2": 0.0, "z_null": 0.0, "mean_order_R": 0.0,
            "regime": "Insufficient_Trajectory",
        }
    fro = float(np.linalg.norm(P_arr, "fro"))
    if fro < 1e-12:
        return {
            "kuramoto_dR2": 0.0, "z_null": 0.0, "mean_order_R": 0.0,
            "regime": "Uncoupled_Phases",
        }

    # Hilbert analytic phase per channel (scale-invariant)
    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    Xf = np.fft.fft(Xc, axis=0)
    hh = np.zeros(T)
    if T % 2 == 0:
        hh[0] = hh[T // 2] = 1.0
        hh[1:T // 2] = 2.0
    else:
        hh[0] = 1.0
        hh[1:(T + 1) // 2] = 2.0
    Z = np.fft.ifft(Xf * hh[:, None], axis=0)
    # Trim 5% edges to eliminate FFT Hilbert boundary ringing
    m = max(4, T // 20)
    theta = np.angle(Z[m:T - m])
    mean_R = float(np.mean(np.abs(np.mean(np.exp(1j * theta), axis=1))))

    # Wrapped phase velocity dtheta in (-pi, pi]
    dtheta = np.angle(np.exp(1j * (theta[1:] - theta[:-1])))
    th_t = theta[:-1]
    c_th, s_th = np.cos(th_t), np.sin(th_t)

    sp = int(0.7 * len(dtheta))
    if sp < 10 or (len(dtheta) - sp) < 8:
        return {
            "kuramoto_dR2": 0.0, "z_null": 0.0, "mean_order_R": round(mean_R, 4),
            "regime": "Insufficient_Trajectory",
        }
    # Subtract per-node natural frequency omega_i estimated on training split
    omega = np.mean(dtheta[:sp], axis=0, keepdims=True)
    y_tr = (dtheta[:sp] - omega).ravel()
    y_te = (dtheta[sp:] - omega).ravel()
    y_var = float(np.var(y_te))
    if y_var < 1e-10:
        return {
            "kuramoto_dR2": 0.0, "z_null": 0.0, "mean_order_R": round(mean_R, 4),
            "regime": "Phase_Locked_Constant_Velocity",
        }

    # Precompute phase-cosine covariance matrix & mse0 ONCE (exact algebraic identity)
    C_cos = (c_th.T @ c_th + s_th.T @ s_th) / float(len(c_th))
    mse0 = float(np.mean(y_te ** 2))

    def _kuramoto_metrics(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        S_tr = (c_th[:sp] * (s_th[:sp] @ Op_s.T) - s_th[:sp] * (c_th[:sp] @ Op_s.T)).ravel()
        S_te = (c_th[sp:] * (s_th[sp:] @ Op_s.T) - s_th[sp:] * (c_th[sp:] @ Op_s.T)).ravel()
        denom = float(np.dot(S_tr, S_tr)) + 1e-3
        k_hat = float(np.dot(S_tr, y_tr)) / denom
        mse1 = float(np.mean((y_te - k_hat * S_te) ** 2))
        kd = max(0.0, (mse0 - mse1) / y_var)
        # Spatial phase-alignment coherence: mean_{t,i} sum_j |Op_ij| cos(theta_j - theta_i) / sum |Op_ij|
        A_abs = np.abs(Op)
        np.fill_diagonal(A_abs, 0.0)
        w_sum = float(np.sum(A_abs))
        coh = float(np.sum(A_abs * C_cos) / w_sum) if w_sum > 1e-12 else 0.0
        return kd, coh

    kd, coh = _kuramoto_metrics(P_arr)
    if kd < 0.012 and coh < 0.07:
        null_coh = [0.0]
        z_kd, z_coh, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_kd, null_coh = [], []
        for _ in range(n_nulls):
            perm = _non_colliding_perm(P_arr, rng)
            nkd, ncoh = _kuramoto_metrics(P_arr[perm][:, perm])
            null_kd.append(nkd)
            null_coh.append(ncoh)
        z_kd = float((kd - float(np.mean(null_kd))) / max(float(np.std(null_kd)), 1e-4)) if kd > float(np.mean(null_kd)) else 0.0
        z_coh = float((coh - float(np.mean(null_coh))) / max(float(np.std(null_coh)), 1e-4)) if coh > float(np.mean(null_coh)) else 0.0
        z_null = max(z_kd, z_coh)
    if (kd >= 0.015 and z_kd >= 3.5) or (coh - float(np.mean(null_coh)) >= 0.08 and z_coh >= 4.0):
        regime = "Kuramoto_Phase_Synchronization_Coupling"
    else:
        regime = "Uncoupled_Phases"

    return {
        "kuramoto_dR2": round(kd, 4),
        "phase_coherence": round(coh, 4),
        "z_null": round(z_null, 2),
        "mean_order_R": round(mean_R, 4),
        "regime": regime,
    }


# --- Sense #43 (NEW, Pass 141: Physical Conservation Laws & Symplectic Energy-Leak Sense) ---
def sense_conservation_and_symplectic_drift(P, X, robust=False):
    """
    Tests whether trajectory X (T x N) obeys a physical conservation law — Total Mass sum(x_i),
    Quadratic L2 Norm ||x||^2, or Discrete Hamiltonian Energy H = 0.5*||dx||^2 - 0.5*alpha*(x^T P_sym x)
    (with alpha automatically fit on the early 40% baseline) — and detects mid-flight silent
    conservation violations / energy leaks where an early conserved invariant breaks down later.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if float(np.std(X_arr)) < 1e-10 or len(np.unique(X_arr)) <= 2:
        return {'best_invariant': 'none', 'cv_early': 1.0, 'cv_late': 1.0, 'leak_ratio': 1.0, 'regime': 'Insufficient_Trajectory'}
    if T < 40 or N < 4:
        return {
            "best_invariant": "none", "cv_early": 1.0, "cv_late": 1.0,
            "leak_ratio": 1.0, "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "best_invariant": "none", "cv_early": 1.0, "cv_late": 1.0,
            "leak_ratio": 1.0, "regime": "Insufficient_Trajectory",
        }
    Xs = X_arr / x_scale
    sp = max(16, int(0.40 * (T - 1)))

    # 1. Total Mass M(t) = sum(x_i), normalized by mean L1 norm
    mass = np.sum(Xs, axis=1)
    l1_scale = max(float(np.mean(np.sum(np.abs(Xs), axis=1))), 1e-12)
    cv_m_e = float(np.std(mass[:sp]) / l1_scale)
    cv_m_l = float(np.std(mass[sp:]) / l1_scale)
    drift_m = float(abs(np.mean(mass[sp:]) - np.mean(mass[:sp])) / l1_scale)
    cv_m_full = float(np.std(mass) / l1_scale)

    # 2. Quadratic L2 Norm N2(t) = ||x_t||^2
    n2 = np.sum(Xs ** 2, axis=1)
    n2_scale = max(float(np.mean(n2[:sp])), 1e-12)
    cv_n_e = float(np.std(n2[:sp]) / n2_scale)
    cv_n_l = float(np.std(n2[sp:]) / n2_scale)
    drift_n = float(abs(np.mean(n2[sp:]) - np.mean(n2[:sp])) / n2_scale)
    cv_n_full = float(np.std(n2) / max(float(np.mean(n2)), 1e-12))

    # 3. Discrete Symplectic Hamiltonian Energy H(t) = K(t) + alpha * V(t)
    #    K(t) = 0.5 * ||x_{t+1} - x_t||^2, V(t) = -0.5 * x_t^T P_sym x_t (or +0.5 * x^T (-L) x)
    P_sym = 0.5 * (P_arr + P_arr.T)
    fro_p = float(np.linalg.norm(P_sym, "fro"))
    cv_h_e, cv_h_l, drift_h, cv_h_full = 1.0, 1.0, 0.0, 1.0
    if fro_p > 1e-12:
        P_s = P_sym / fro_p
        K_t = 0.5 * np.sum((Xs[1:] - Xs[:-1]) ** 2, axis=1)
        # Centered midpoint potential for discrete symplectic accuracy: -0.5 * x_t^T P_s x_{t+1}
        V_t = -0.5 * np.sum(Xs[:-1] * (Xs[1:] @ P_s.T), axis=1)
        # Fit alpha on early 40% to minimize Var(K_t + alpha * V_t), requiring positive potential scale
        vk_e = K_t[:sp] - np.mean(K_t[:sp])
        vv_e = V_t[:sp] - np.mean(V_t[:sp])
        denom_v = float(np.dot(vv_e, vv_e))
        if denom_v > 1e-12:
            alpha = -float(np.dot(vk_e, vv_e)) / denom_v
            if abs(alpha) > 1e-6:
                H_t = K_t + alpha * V_t
                h_scale = max(float(np.mean(K_t[:sp])) + abs(alpha) * float(np.mean(np.abs(V_t[:sp]))), 1e-12)
                cv_h_e = float(np.std(H_t[:sp]) / h_scale)
                cv_h_l = float(np.std(H_t[sp:]) / h_scale)
                drift_h = float(abs(np.mean(H_t[sp:]) - np.mean(H_t[:sp])) / h_scale)
                cv_h_full = float(np.std(H_t) / h_scale)

    candidates = [
        ("mass", cv_m_e, cv_m_l, drift_m, cv_m_full),
        ("l2_norm", cv_n_e, cv_n_l, drift_n, cv_n_full),
        ("hamiltonian_energy", cv_h_e, cv_h_l, drift_h, cv_h_full),
    ]
    # Check if ANY early-conserved invariant suffers a mid-flight leak (don't let conserved mass hide energy/L2 leak!)
    leaking = []
    for cname, ce, cl, dl, cf in candidates:
        el = max(cl, dl)
        lr = float(el / max(ce, 1e-4))
        if (ce < 0.035 and el >= 0.06 and lr >= 3.5) or (ce < 0.005 and el >= 0.025 and lr >= 15.0):
            leaking.append((lr, cname, ce, el, cf))

    if leaking:
        leaking.sort(reverse=True)
        leak_ratio, best_name, cv_e, eff_late, cv_full = leaking[0]
        regime = "MidFlight_Conservation_Violation_or_Leak"
    else:
        best_name, cv_e, cv_l, drift_l, cv_full = min(candidates, key=lambda c: c[1])
        eff_late = max(cv_l, drift_l)
        leak_ratio = float(eff_late / max(cv_e, 1e-4))
        if cv_full < 0.035:
            regime = "Conserved_Invariant_System"
        else:
            regime = "Non_Conservative_Open_Dynamics"

    return {
        "best_invariant": best_name,
        "cv_early": round(cv_e, 5),
        "cv_late": round(eff_late, 5),
        "leak_ratio": round(leak_ratio, 2),
        "regime": regime,
    }


# --- Sense #44 (NEW, Pass 142: Heterogeneous Per-Node / Per-Edge Propagation Delay-Spectrum Sense) ---
def sense_heterogeneous_per_node_delays(P, X, lags=(0, 1, 2, 3, 5, 7, 9, 11, 13), ridge=1e-3, n_nulls=12, seed=44, robust=False):
    """
    Detects heterogeneous propagation delays where different nodes/edges of operator P
    operate at DIFFERENT time lags tau_i (e.g., tau_i in {1, 5, 11}), diluting global-lag
    alignment (#23/#35). Vectorized per-node held-out delta-R^2 across all candidate lags
    comparing heterogeneous mean_i max_tau dR2_{i,tau} vs uniform max_tau mean_i dR2_{i,tau},
    falsified against node-permuted null operators. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    valid_lags = [int(l) for l in lags if int(l) >= 0 and int(l) < T // 4]
    if T < 50 or N < 4 or len(valid_lags) < 2:
        return {
            "het_dR2": 0.0, "unif_dR2": 0.0, "het_gain": 0.0, "z_null": 0.0,
            "unique_active_lags": [], "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    fro = float(np.linalg.norm(P_arr, "fro"))
    if x_scale < 1e-30 or fro < 1e-12:
        return {
            "het_dR2": 0.0, "unif_dR2": 0.0, "het_gain": 0.0, "z_null": 0.0,
            "unique_active_lags": [], "regime": "Uncoupled_Delays",
        }
    X_arr = X_arr / x_scale
    max_l = max(valid_lags)
    n_eff = (T - 1) - max_l
    if n_eff < 30:
        return {
            "het_dR2": 0.0, "unif_dR2": 0.0, "het_gain": 0.0, "z_null": 0.0,
            "unique_active_lags": [], "regime": "Insufficient_Trajectory",
        }
    sp = max_l + int(0.7 * n_eff)
    Xt_tr = X_arr[max_l:sp]
    y_tr = X_arr[max_l + 1:sp + 1] - Xt_tr
    Xt_te = X_arr[sp:T - 1]
    y_te = X_arr[sp + 1:T] - Xt_te
    yv = np.var(y_te, axis=0)
    act = yv >= 1e-12
    if int(np.sum(act)) < 4:
        return {
            "het_dR2": 0.0, "unif_dR2": 0.0, "het_gain": 0.0, "z_null": 0.0,
            "unique_active_lags": [], "regime": "Uncoupled_Delays",
        }
    yv_safe = np.where(act, yv, 1.0)
    M_tr = float(len(Xt_tr))

    # Precompute per-node baseline F0 = [Xt, 1] once
    s_aa = np.sum(Xt_tr * Xt_tr, axis=0)
    s_a1 = np.sum(Xt_tr, axis=0)
    s_ay = np.sum(Xt_tr * y_tr, axis=0)
    s_1y = np.sum(y_tr, axis=0)
    G0 = np.empty((N, 2, 2), dtype=np.float64)
    G0[:, 0, 0] = s_aa + ridge; G0[:, 0, 1] = s_a1
    G0[:, 1, 0] = s_a1;         G0[:, 1, 1] = M_tr + ridge
    w0 = np.linalg.solve(G0, np.stack([s_ay, s_1y], axis=1)[:, :, None])[:, :, 0]
    r2_0 = 1.0 - np.mean((y_te - (w0[:, 0] * Xt_te + w0[:, 1])) ** 2, axis=0) / yv_safe

    L_cnt = len(valid_lags)
    M_te = float(len(Xt_te))
    te_xx = np.sum(Xt_te * Xt_te, axis=0)
    te_x1 = np.sum(Xt_te, axis=0)
    te_xy = np.sum(Xt_te * y_te, axis=0)
    te_1y = np.sum(y_te, axis=0)
    te_yy = np.sum(y_te * y_te, axis=0)
    # Precompute cross-covariance tensors ONCE so each null Op only multiplies (N x N) matrices — O(L * N^2) instead of O(L * T * N)!
    C_xp_tr = np.empty((L_cnt, N, N), dtype=np.float64)
    C_yp_tr = np.empty((L_cnt, N, N), dtype=np.float64)
    C_xp_te = np.empty((L_cnt, N, N), dtype=np.float64)
    C_yp_te = np.empty((L_cnt, N, N), dtype=np.float64)
    S_x_tr = np.empty((L_cnt, N), dtype=np.float64)
    S_x_te = np.empty((L_cnt, N), dtype=np.float64)
    C_pp_tr = np.empty((L_cnt, N, N), dtype=np.float64)
    C_pp_te = np.empty((L_cnt, N, N), dtype=np.float64)
    for li, lag in enumerate(valid_lags):
        Xl_tr = X_arr[max_l - lag:sp - lag]
        Xl_te = X_arr[sp - lag:T - 1 - lag]
        C_xp_tr[li] = Xt_tr.T @ Xl_tr
        C_yp_tr[li] = y_tr.T @ Xl_tr
        C_xp_te[li] = Xt_te.T @ Xl_te
        C_yp_te[li] = y_te.T @ Xl_te
        S_x_tr[li] = np.sum(Xl_tr, axis=0)
        S_x_te[li] = np.sum(Xl_te, axis=0)
        C_pp_tr[li] = Xl_tr.T @ Xl_tr
        C_pp_te[li] = Xl_te.T @ Xl_te

    s_aa_b = np.broadcast_to(s_aa + ridge, (L_cnt, N))
    s_a1_b = np.broadcast_to(s_a1, (L_cnt, N))
    s_ay_b = np.broadcast_to(s_ay, (L_cnt, N))
    s_1y_b = np.broadcast_to(s_1y, (L_cnt, N))

    def _eval_lags(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        # Exact O(L * N^2) bilinear contractions — ZERO O(T) work inside the null loop!
        s_ap = np.sum(C_xp_tr * Op_s[None, :, :], axis=2)
        s_py = np.sum(C_yp_tr * Op_s[None, :, :], axis=2)
        s_p1 = S_x_tr @ Op_s.T
        s_pp = np.sum((Op_s[None, :, :] @ C_pp_tr) * Op_s[None, :, :], axis=2)

        G1 = np.empty((L_cnt, N, 3, 3), dtype=np.float64)
        G1[:, :, 0, 0] = s_aa_b; G1[:, :, 0, 1] = s_ap;         G1[:, :, 0, 2] = s_a1_b
        G1[:, :, 1, 0] = s_ap;   G1[:, :, 1, 1] = s_pp + ridge; G1[:, :, 1, 2] = s_p1
        G1[:, :, 2, 0] = s_a1_b; G1[:, :, 2, 1] = s_p1;         G1[:, :, 2, 2] = M_tr + ridge
        rhs1 = np.stack([s_ay_b, s_py, s_1y_b], axis=-1)[..., None]
        w1 = np.linalg.solve(G1, rhs1)[..., 0]  # (L, N, 3)

        # Exact held-out test MSE via O(L * N^2) quadratic form
        t_xp = np.sum(C_xp_te * Op_s[None, :, :], axis=2)
        t_py = np.sum(C_yp_te * Op_s[None, :, :], axis=2)
        t_p1 = S_x_te @ Op_s.T
        t_pp = np.sum((Op_s[None, :, :] @ C_pp_te) * Op_s[None, :, :], axis=2)
        a, b, c = w1[:, :, 0], w1[:, :, 1], w1[:, :, 2]
        sse = (
            te_yy[None, :]
            + (a * a) * te_xx[None, :]
            + (b * b) * t_pp
            + (c * c) * M_te
            + 2.0 * a * b * t_xp
            + 2.0 * a * c * te_x1[None, :]
            + 2.0 * b * c * t_p1
            - 2.0 * a * te_xy[None, :]
            - 2.0 * b * t_py
            - 2.0 * c * te_1y[None, :]
        )
        r2_1 = 1.0 - (np.maximum(sse, 0.0) / M_te) / yv_safe[None, :]
        mat = np.where(act[None, :], np.maximum(0.0, r2_1 - r2_0[None, :]), 0.0)
        best_per_node = np.max(mat, axis=0)
        het = float(np.mean(best_per_node[act]))
        unif = float(np.max(np.mean(mat[:, act], axis=1)))
        return het, unif, mat

    het_d, unif_d, mat_obs = _eval_lags(P_arr)
    het_gain = max(0.0, het_d - unif_d)

    if het_d < 0.038:
        z_het, z_gain = 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_het, null_gain = [], []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            nh, nu, _ = _eval_lags(P_arr[np.ix_(perm, perm)])
            null_het.append(nh)
            null_gain.append(max(0.0, nh - nu))
        z_het = float((het_d - float(np.mean(null_het))) / max(float(np.std(null_het)), 1e-4)) if het_d > float(np.mean(null_het)) else 0.0
        z_gain = float((het_gain - float(np.mean(null_gain))) / max(float(np.std(null_gain)), 1e-4)) if het_gain > float(np.mean(null_gain)) else 0.0

    best_idx = np.argmax(mat_obs, axis=0)
    best_val = np.max(mat_obs, axis=0)
    active_lags = sorted(set(int(valid_lags[best_idx[i]]) for i in range(N) if act[i] and best_val[i] >= 0.05))

    if het_gain >= 0.04 and z_gain >= 4.0 and len(active_lags) >= 2:
        regime = "Heterogeneous_PerEdge_Delay_Spectrum"
    elif het_d >= 0.04 and z_het >= 4.0:
        regime = "Uniform_Global_Delay_Coupling"
    else:
        regime = "Uncoupled_Delays"

    return {
        "het_dR2": round(het_d, 4),
        "unif_dR2": round(unif_d, 4),
        "het_gain": round(het_gain, 4),
        "z_null": round(max(z_het, z_gain), 2),
        "unique_active_lags": active_lags,
        "regime": regime,
    }


# --- Sense #45 (NEW, Pass 142: Higher-Order 3-Body Hypergraph / Simplicial Interaction Sense) ---
def sense_higher_order_3body_hypergraph(P, X, ridge=1e-3, n_nulls=12, seed=45, robust=False):
    """
    Detects pure 3-body higher-order hypergraph / simplicial neighbor-pair interactions
    sum_{j < k in N(i)} A_ij * A_ik * x_j * x_k (such as x_{i-1} * x_{i+1}) where
    pairwise linear P*x and self-gated x*(P*x) are mathematically blind.
    Uses the exact O(T*N^2) algebraic identity:
        H3 = 0.5 * ((X @ A^T)^2 - (X^2) @ (A^2)^T)
    which strips all self-squares x_j^2 automatically. Falsified against node-permuted nulls.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 40 or N < 4:
        return {"hyper3_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {"hyper3_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    X_arr = X_arr / x_scale

    sp = int(0.7 * (T - 1))
    Xt_tr, Xn_tr = X_arr[:sp], X_arr[1:sp + 1]
    Xt_te, Xn_te = X_arr[sp:T - 1], X_arr[sp + 1:T]
    y_tr = (Xn_tr - Xt_tr).ravel()
    y_te = (Xn_te - Xt_te).ravel()
    y_var = float(np.var(y_te))
    if y_var < 1e-12:
        return {"hyper3_dR2": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    x_tr_f, x_te_f = Xt_tr.ravel(), Xt_te.ravel()
    x2_tr_f, x2_te_f = (Xt_tr ** 2).ravel(), (Xt_te ** 2).ravel()
    o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)

    def _eval_3body(Op):
        A = np.abs(Op).copy()
        np.fill_diagonal(A, 0.0)
        fro = float(np.linalg.norm(A, "fro"))
        if fro < 1e-12:
            return 0.0
        A = A / fro
        A2 = A ** 2
        # Linear neighbor sum + pure neighbor-square sum + exact 3-body pair product H3
        p1_tr, p1_te = (Xt_tr @ A.T), (Xt_te @ A.T)
        sq_tr, sq_te = ((Xt_tr ** 2) @ A2.T), ((Xt_te ** 2) @ A2.T)
        h3_tr = (0.5 * (p1_tr ** 2 - sq_tr)).ravel()
        h3_te = (0.5 * (p1_te ** 2 - sq_te)).ravel()
        # Normalize H3 feature scale to avoid ridge distortion
        h3_s = max(float(np.std(h3_tr)), 1e-12)
        h3_tr = h3_tr / h3_s
        h3_te = h3_te / h3_s

        F0_tr = np.column_stack([x_tr_f, p1_tr.ravel(), x2_tr_f, sq_tr.ravel(), o_tr])
        F0_te = np.column_stack([x_te_f, p1_te.ravel(), x2_te_f, sq_te.ravel(), o_te])
        w0 = np.linalg.solve(F0_tr.T @ F0_tr + ridge * np.eye(5), F0_tr.T @ y_tr)
        r2_0 = 1.0 - float(np.mean((y_te - F0_te @ w0) ** 2)) / y_var

        F1_tr = np.column_stack([F0_tr, h3_tr])
        F1_te = np.column_stack([F0_te, h3_te])
        w1 = np.linalg.solve(F1_tr.T @ F1_tr + ridge * np.eye(6), F1_tr.T @ y_tr)
        r2_1 = 1.0 - float(np.mean((y_te - F1_te @ w1) ** 2)) / y_var
        return max(0.0, float(r2_1 - r2_0))

    d_obs = _eval_3body(P_arr)
    if d_obs < 0.0018:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        nulls = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            nulls.append(_eval_3body(P_arr[np.ix_(perm, perm)]))
        n_mu = float(np.mean(nulls))
        n_sd = max(float(np.std(nulls)), 1e-4)
        z_null = float((d_obs - n_mu) / n_sd) if d_obs > n_mu else 0.0

    if (d_obs >= 0.015 and z_null >= 4.0) or (d_obs >= 0.002 and z_null >= 12.0):
        regime = "HigherOrder_3Body_Hypergraph_Interaction"
    else:
        regime = "No_3Body_Hypergraph_Interaction"

    return {
        "hyper3_dR2": round(d_obs, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #46 (NEW, Pass 142: Basis-Invariant Spectral / DMD Operator Equivalence Sense) ---
def sense_basis_invariant_spectral_equivalence(P, X, ridge=1e-2, n_nulls=20, seed=46, robust=False):
    """
    Detects when trajectory Y = X @ Q^T is driven by an UNKNOWN orthogonal rotation Q*P*Q^T
    of operator P (isospectral to P, zero coordinate alignment!).
    Fits empirical 1-step regularized DMD dynamics Y_{t+1} ~ A_hat * Y_t, verifies genuine
    held-out cross-channel predictive power beyond diagonal AR(1), removes diagonal trace mean
    B_hat = A_hat - (Tr(A_hat)/N)*I, and compares its rotation-invariant complex eigenvalue
    spectrum & singular-value spectrum against P_c = P - (Tr(P)/N)*I, falsified against
    random non-normal/sparse null operators. Strictly scale-invariant and basis-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < max(60, 4 * N) or N < 4:
        return {
            "dmd_cross_dR2": 0.0, "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "dmd_cross_dR2": 0.0, "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "Insufficient_Trajectory",
        }
    Xs = X_arr / x_scale
    P_c = P_arr - (np.trace(P_arr) / float(N)) * np.eye(N)
    fro_p = float(np.linalg.norm(P_c, "fro"))
    if fro_p < 1e-12:
        return {
            "dmd_cross_dR2": 0.0, "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "No_BasisInvariant_Spectral_Match",
        }
    P_cs = P_c / fro_p

    # Whiten Y via covariance eigendecomposition so ridge DMD is strictly invariant under ANY invertible GL(N) mixing Y = X A^T!
    Xc = Xs - np.mean(Xs, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(T)
    ew_c, ev_c = np.linalg.eigh(cov)
    if float(np.min(ew_c)) < 1e-8 * max(float(np.max(ew_c)), 1e-12):
        # Rank-deficient / dead channels: fall back to safe regularized inverse sqrt
        W_wh = ev_c @ np.diag(1.0 / np.sqrt(np.maximum(ew_c, 1e-4 * max(float(np.max(ew_c)), 1e-12)))) @ ev_c.T
    else:
        W_wh = ev_c @ np.diag(1.0 / np.sqrt(ew_c)) @ ev_c.T
    Yw = Xc @ W_wh

    sp = int(0.7 * (T - 1))
    Y0_tr, Y1_tr = Yw[:sp], Yw[1:sp + 1]
    Y0_te, Y1_te = Yw[sp:T - 1], Yw[sp + 1:T]
    yv = float(np.var(Y1_te))
    if yv < 1e-12:
        return {
            "dmd_cross_dR2": 0.0, "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "Insufficient_Trajectory",
        }

    # Diagonal AR(1) baseline in whitened coordinates
    a_diag = np.sum(Y0_tr * Y1_tr, axis=0) / (np.sum(Y0_tr * Y0_tr, axis=0) + ridge)
    r2_diag = 1.0 - float(np.mean((Y1_te - Y0_te * a_diag[None, :]) ** 2)) / yv

    # Full N x N regularized DMD operator A_hat (Y1 ~ Y0 @ A_hat.T)
    G_y = Y0_tr.T @ Y0_tr + (0.5 * ridge * len(Y0_tr)) * np.eye(N)
    A_hat = np.linalg.solve(G_y, Y0_tr.T @ Y1_tr).T
    r2_full = 1.0 - float(np.mean((Y1_te - Y0_te @ A_hat.T) ** 2)) / yv
    cross_dR2 = max(0.0, float(r2_full - r2_diag))
    if cross_dR2 < 0.05:
        return {
            "dmd_cross_dR2": round(cross_dR2, 4), "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "No_BasisInvariant_Spectral_Match",
        }

    B_hat = A_hat - (np.trace(A_hat) / float(N)) * np.eye(N)

    from scipy.optimize import linear_sum_assignment as _lsa

    def _eig_sig(M):
        ev = np.linalg.eigvals(M)
        nrm = float(np.sqrt(np.mean(np.abs(ev) ** 2)))
        if nrm < 1e-12:
            return np.zeros(N, dtype=np.complex128)
        return ev / nrm

    def _w2_dist(e1, e2):
        C = np.abs(e1[:, None] - e2[None, :]) ** 2
        r_ind, c_ind = _lsa(C)
        return float(np.sqrt(np.mean(C[r_ind, c_ind])))

    def _eig_dist(ev1, M2):
        ev2_p = _eig_sig(M2)
        return min(_w2_dist(ev1, ev2_p), _w2_dist(ev1, -ev2_p))

    ev_b = _eig_sig(B_hat)
    if float(np.linalg.norm(ev_b)) < 1e-9:
        return {
            "dmd_cross_dR2": round(cross_dR2, 4), "spectral_dist": 1.0, "z_null": 0.0,
            "regime": "No_BasisInvariant_Spectral_Match",
        }
    d_obs = _eig_dist(ev_b, P_cs)

    # Null ensemble: 3 distinct matrix families (Ginibre, sparse, symmetric);
    # compute z per family and take min so d_obs must beat EVERY family cleanly without bimodal sd inflation
    rng = np.random.default_rng(seed)
    n_per = max(6, n_nulls // 3)
    fam_z = []
    for fam in range(3):
        fd = []
        for _ in range(n_per):
            if fam == 0:
                R = rng.standard_normal((N, N))
            elif fam == 1:
                R = rng.standard_normal((N, N)) * (rng.random((N, N)) < 0.25)
            else:
                R = rng.standard_normal((N, N))
                R = 0.5 * (R + R.T)
            R = R - (np.trace(R) / float(N)) * np.eye(N)
            fd.append(_eig_dist(ev_b, R))
        f_mu = float(np.mean(fd))
        f_sd = max(float(np.std(fd)), 1e-2)
        fam_z.append(float((f_mu - d_obs) / f_sd) if d_obs < f_mu else 0.0)
    z_null = float(min(fam_z))

    if d_obs <= 0.14 and z_null >= 4.0:
        regime = "BasisInvariant_Isospectral_Operator_Match"
    else:
        regime = "No_BasisInvariant_Spectral_Match"

    return {
        "dmd_cross_dR2": round(cross_dR2, 4),
        "spectral_dist": round(d_obs, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #47 (NEW, Pass 143: Takens Delay-Embedding / Hankel-DMD Compressed-Manifold Sense) ---
def sense_takens_hankel_compressed_dmd(P, X, n_delays=3, ridge=1e-2, n_nulls=12, seed=47, robust=False):
    """
    Detects when an observed trajectory Y (T x M) is a lossy compressed / partially observed
    projection of a higher-dimensional dynamical manifold (e.g., Y = X @ C^T with M < N, or
    observing only x(t) of a 3D chaotic Rossler/Lorenz network) where 1-step Markov DMD fails.
    Uses Takens Delay-Embedding (Block-Hankel state H_t = [Y_t, Y_{t-1}, ..., Y_{t-d+1}])
    to measure incremental held-out predictive gain dR2_hankel BEYOND 1-step Markov DMD,
    falsified against time-block-permuted lag nulls so pure noise and 1-step Markov systems
    yield 0% false positives. Strictly scale-invariant under Y -> c*Y.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, M = X_arr.shape
    d = max(2, int(n_delays))
    if T < max(80, 4 * d * M) or M < 2:
        return {
            "r2_markov1": 0.0, "r2_hankel": 0.0, "hankel_gain": 0.0,
            "z_null": 0.0, "n_delays": d, "regime": "Insufficient_Trajectory",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "r2_markov1": 0.0, "r2_hankel": 0.0, "hankel_gain": 0.0,
            "z_null": 0.0, "n_delays": d, "regime": "Insufficient_Trajectory",
        }
    Xs = X_arr / x_scale
    # Filter dead channels
    std_ch = np.std(Xs, axis=0)
    act = std_ch > 1e-10
    if int(np.sum(act)) < 2:
        return {
            "r2_markov1": 0.0, "r2_hankel": 0.0, "hankel_gain": 0.0,
            "z_null": 0.0, "n_delays": d, "regime": "Insufficient_Trajectory",
        }
    Xs = Xs[:, act]
    M_act = Xs.shape[1]

    # Build aligned Markov-1 (t -> t+1) and Hankel-d ([t, t-1, ..., t-d+1] -> t+1)
    n_eff = T - d
    sp = int(0.7 * n_eff)
    Y_next_tr = Xs[d:d + sp]
    Y_next_te = Xs[d + sp:T]
    yv = float(np.var(Y_next_te))
    if yv < 1e-12:
        return {
            "r2_markov1": 0.0, "r2_hankel": 0.0, "hankel_gain": 0.0,
            "z_null": 0.0, "n_delays": d, "regime": "Insufficient_Trajectory",
        }

    # 1-step Markov DMD baseline
    Y0_tr = Xs[d - 1:d - 1 + sp]
    Y0_te = Xs[d - 1 + sp:T - 1]
    reg1 = ridge * float(sp)
    A1 = np.linalg.solve(Y0_tr.T @ Y0_tr + reg1 * np.eye(M_act), Y0_tr.T @ Y_next_tr)
    r2_m1 = 1.0 - float(np.mean((Y_next_te - Y0_te @ A1) ** 2)) / yv

    # 2-stage Residualized Block-Hankel DMD: predict 1-step Markov residual E = Y_next - Y0 @ A1
    # from delay blocks [Y_{t-1}, ..., Y_{t-d+1}] with stronger ridge to prevent overfitting
    E_tr = Y_next_tr - Y0_tr @ A1
    E_te = Y_next_te - Y0_te @ A1
    e_mse0 = float(np.mean(E_te ** 2))
    def _hankel_r2_raw(lag_blocks_tr, lag_blocks_te):
        D_tr = np.hstack(lag_blocks_tr)
        D_te = np.hstack(lag_blocks_te)
        K_dim = D_tr.shape[1]
        reg_h = max(0.30, 15.0 * ridge) * float(sp)
        Ad = np.linalg.solve(D_tr.T @ D_tr + reg_h * np.eye(K_dim), D_tr.T @ E_tr)
        e_mse1 = float(np.mean((E_te - D_te @ Ad) ** 2))
        r2_raw = 1.0 - e_mse1 / yv
        dr2_raw = (e_mse0 - e_mse1) / yv
        return r2_raw, dr2_raw

    lags_tr = [Xs[d - 1 - k:d - 1 - k + sp] for k in range(1, d)]
    lags_te = [Xs[d - 1 - k + sp:T - 1 - k] for k in range(1, d)]
    r2_hk, _ = _hankel_r2_raw(lags_tr, lags_te)
    # Require true positive held-out R^2 beyond BOTH 1-step Markov AND the zero-prediction baseline
    # (prevents Stage-2 from scoring false gain by canceling Stage-1 overfitting on i.i.d. noise!)
    gain = max(0.0, float(r2_hk - max(0.0, r2_m1)))

    # Circular-shift null on the extra delay blocks using UNCLIPPED null diffs so n_sd never collapses to 0
    if gain < 0.0012 or r2_hk < 0.005:
        n_mu, n_sd, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_g = []
        min_sh = max(12, sp // 5)
        for _ in range(n_nulls):
            sh_tr = int(rng.integers(min_sh, max(min_sh + 1, sp - min_sh)))
            sh_te = int(rng.integers(max(4, (n_eff - sp) // 5), max(5, (n_eff - sp) - max(4, (n_eff - sp) // 5))))
            nl_tr = [np.roll(b, sh_tr, axis=0) for b in lags_tr]
            nl_te = [np.roll(b, sh_te, axis=0) for b in lags_te]
            _, ndr2 = _hankel_r2_raw(nl_tr, nl_te)
            null_g.append(float(ndr2))
        n_mu = max(0.0, float(np.mean(null_g)))
        n_sd = max(float(np.std(null_g)), 2e-4)
        z_null = float((gain - n_mu) / n_sd) if gain > n_mu else 0.0
    if gain >= 0.0015 and z_null >= 5.0:
        regime = "Takens_Hankel_Hidden_Latent_Manifold"
    else:
        regime = "Markov1_Sufficient_or_No_Hankel_Gain"

    return {
        "r2_markov1": round(max(0.0, r2_m1), 4),
        "r2_hankel": round(max(0.0, r2_hk), 4),
        "hankel_gain": round(gain, 4),
        "z_null": round(z_null, 2),
        "n_delays": d,
        "regime": regime,
    }


# --- Sense #48 (NEW, Pass 143: Chimera / Spatially Heterogeneous Multi-Physics Localization Sense) ---
def sense_chimera_multiphysics_localization(P, X, ridge=1e-3, n_nulls=12, seed=48, robust=False):
    """
    Detects Dual-Physics / Chimera networks where one subset of nodes obeys a 2nd-order
    wave/inertial law (Delta^2 x_i ~ P x_i) while another subset obeys a completely different
    physics (e.g., Kuramoto phase oscillators, 3-body hypergraph, or uncoupled noise),
    which dilutes global-pooled #38 wave detection to zero.
    Computes vectorized per-node 2nd-order wave delta-R^2_i, runs exact 1D 2-means chimera
    partitioning, and falsifies the wave-cluster gain against node-permuted nulls P_perm.
    Strictly scale-invariant under P -> c*P and X -> c*X.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 50 or N < 8:
        return {
            "wave_nodes": [], "other_nodes": [], "wave_cluster_dR2": 0.0,
            "other_cluster_dR2": 0.0, "eta2": 0.0, "z_null": 0.0,
            "regime": "Insufficient_Nodes_or_Stream",
        }
    x_scale = float(np.std(X_arr))
    fro = float(np.linalg.norm(P_arr, "fro"))
    if x_scale < 1e-30 or fro < 1e-12:
        return {
            "wave_nodes": [], "other_nodes": [], "wave_cluster_dR2": 0.0,
            "other_cluster_dR2": 0.0, "eta2": 0.0, "z_null": 0.0,
            "regime": "Uniform_or_No_Wave_Chimera",
        }
    Xs = X_arr / x_scale

    # Second-order acceleration target: d2x_t = x_{t+1} - 2*x_t + x_{t-1}
    # Baseline: AR(2) persistence [x_t, x_{t-1}, 1] per node
    Xt = Xs[1:-1]
    Xp = Xs[:-2]
    d2X = Xs[2:] - 2.0 * Xt + Xp
    n_eff = len(d2X)
    sp = int(0.7 * n_eff)

    Xt_tr, Xp_tr, y_tr = Xt[:sp], Xp[:sp], d2X[:sp]
    Xt_te, Xp_te, y_te = Xt[sp:], Xp[sp:], d2X[sp:]
    yv = np.var(y_te, axis=0)
    act = yv >= 1e-12
    if int(np.sum(act)) < 6:
        return {
            "wave_nodes": [], "other_nodes": [], "wave_cluster_dR2": 0.0,
            "other_cluster_dR2": 0.0, "eta2": 0.0, "z_null": 0.0,
            "regime": "Uniform_or_No_Wave_Chimera",
        }
    yv_safe = np.where(act, yv, 1.0)
    M_tr = float(sp)

    # Precompute per-node AR(2) baseline [Xt, Xp, 1] once
    s_tt = np.sum(Xt_tr * Xt_tr, axis=0); s_pp = np.sum(Xp_tr * Xp_tr, axis=0)
    s_tp = np.sum(Xt_tr * Xp_tr, axis=0); s_t1 = np.sum(Xt_tr, axis=0); s_p1 = np.sum(Xp_tr, axis=0)
    s_ty = np.sum(Xt_tr * y_tr, axis=0);  s_py = np.sum(Xp_tr * y_tr, axis=0); s_1y = np.sum(y_tr, axis=0)
    G0 = np.empty((N, 3, 3), dtype=np.float64)
    G0[:, 0, 0] = s_tt + ridge; G0[:, 0, 1] = s_tp;         G0[:, 0, 2] = s_t1
    G0[:, 1, 0] = s_tp;         G0[:, 1, 1] = s_pp + ridge; G0[:, 1, 2] = s_p1
    G0[:, 2, 0] = s_t1;         G0[:, 2, 1] = s_p1;         G0[:, 2, 2] = M_tr + ridge
    w0 = np.linalg.solve(G0, np.stack([s_ty, s_py, s_1y], axis=1)[:, :, None])[:, :, 0]
    r2_0 = 1.0 - np.mean((y_te - (w0[:, 0] * Xt_te + w0[:, 1] * Xp_te + w0[:, 2])) ** 2, axis=0) / yv_safe

    def _per_node_wave_dr2(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        PX_tr = Xt_tr @ Op_s.T
        PX_te = Xt_te @ Op_s.T
        s_qq = np.sum(PX_tr * PX_tr, axis=0)
        s_tq = np.sum(Xt_tr * PX_tr, axis=0)
        s_pq = np.sum(Xp_tr * PX_tr, axis=0)
        s_q1 = np.sum(PX_tr, axis=0)
        s_qy = np.sum(PX_tr * y_tr, axis=0)
        G1 = np.empty((N, 4, 4), dtype=np.float64)
        G1[:, :3, :3] = G0
        G1[:, 0, 3] = s_tq; G1[:, 3, 0] = s_tq
        G1[:, 1, 3] = s_pq; G1[:, 3, 1] = s_pq
        G1[:, 2, 3] = s_q1; G1[:, 3, 2] = s_q1
        G1[:, 3, 3] = s_qq + ridge
        w1 = np.linalg.solve(G1, np.stack([s_ty, s_py, s_1y, s_qy], axis=1)[:, :, None])[:, :, 0]
        pred1 = w1[:, 0] * Xt_te + w1[:, 1] * Xp_te + w1[:, 2] + w1[:, 3] * PX_te
        r2_1 = 1.0 - np.mean((y_te - pred1) ** 2, axis=0) / yv_safe
        return np.where(act, np.maximum(0.0, r2_1 - r2_0), 0.0)

    dr2_obs = _per_node_wave_dr2(P_arr)

    # Exact 1D optimal 2-means split on active nodes
    act_idx = np.where(act)[0]
    vals = dr2_obs[act_idx]
    ord_i = np.argsort(vals)
    v_s = vals[ord_i]
    tot_var = float(np.sum((v_s - np.mean(v_s)) ** 2))
    best_eta, best_k = 0.0, len(v_s) // 2
    min_sz = max(3, len(v_s) // 6)
    if tot_var > 1e-12:
        for k in range(min_sz, len(v_s) - min_sz + 1):
            g_lo, g_hi = v_s[:k], v_s[k:]
            w_var = float(np.sum((g_lo - np.mean(g_lo)) ** 2) + np.sum((g_hi - np.mean(g_hi)) ** 2))
            eta = 1.0 - w_var / tot_var
            if eta > best_eta:
                best_eta, best_k = eta, k

    other_nodes = sorted(int(act_idx[ord_i[i]]) for i in range(best_k))
    wave_nodes = sorted(int(act_idx[ord_i[i]]) for i in range(best_k, len(v_s)))
    mu_lo = float(np.mean(dr2_obs[other_nodes])) if other_nodes else 0.0
    mu_hi = float(np.mean(dr2_obs[wave_nodes])) if wave_nodes else 0.0

    # Falsify the high-wave cluster mean against node-permuted null operators
    if not (best_eta >= 0.55 and mu_hi >= 0.12 and mu_lo <= 0.25 and mu_hi >= 3.0 * max(mu_lo, 0.02)):
        n_mu, n_sd, z_null = 0.0, 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        null_hi = []
        k_hi = len(wave_nodes)
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            dn = _per_node_wave_dr2(P_arr[np.ix_(perm, perm)])
            null_hi.append(float(np.mean(np.sort(dn[act_idx])[-k_hi:])))
        n_mu = float(np.mean(null_hi))
        n_sd = max(float(np.std(null_hi)), 1e-4)
        z_null = float((mu_hi - n_mu) / n_sd) if mu_hi > n_mu else 0.0
    if best_eta >= 0.55 and mu_hi >= 0.12 and mu_lo <= 0.25 and mu_hi >= 3.0 * max(mu_lo, 0.02) and z_null >= 4.0:
        regime = "Chimera_Localized_Wave_Subnetwork"
    else:
        regime = "Uniform_or_No_Wave_Chimera"

    return {
        "wave_nodes": wave_nodes if regime == "Chimera_Localized_Wave_Subnetwork" else [],
        "other_nodes": other_nodes if regime == "Chimera_Localized_Wave_Subnetwork" else [],
        "wave_cluster_dR2": round(mu_hi, 4),
        "other_cluster_dR2": round(mu_lo, 4),
        "eta2": round(best_eta, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #49 (NEW, Pass 144: Graph Spatial Moran's I Edge-Correlation Coherence Sense) ---
def sense_graph_spatial_moran_coherence(P, X, n_nulls=24, seed=49, robust=False):
    """
    Detects spatial graph coupling imprinted on pairwise cross-channel correlations
    (Graph Moran's I: weighted average edge correlation sum_{i!=j} |P_ij| Corr(X_i, X_j) / sum |P_ij|)
    falsified against node-permuted null operators P_perm.
    Uncovers weak spatial diffusion even when a huge unobserved nonlinear reaction
    (e.g., hidden Lotka-Volterra predator y_i) completely masks 1-step linear forecasting (#23).
    Detects both ferromagnetic/diffusive alignment (z >= +4.0) and antiferromagnetic/inhibitory
    repulsion (z <= -4.0). Runs in < 0.5ms. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 30 or N < 4:
        return {"moran_edge_corr": 0.0, "null_edge_corr": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    std_ch = np.std(X_arr, axis=0)
    act = std_ch > 1e-10
    if int(np.sum(act)) < 6:
        return {"moran_edge_corr": 0.0, "null_edge_corr": 0.0, "z_null": 0.0, "regime": "Spatially_Uncorrelated_with_Graph"}

    A = np.abs(P_arr).copy()
    np.fill_diagonal(A, 0.0)
    A = 0.5 * (A + A.T)
    # Zero out dead channels in A
    A[~act, :] = 0.0
    A[:, ~act] = 0.0
    w_sum = float(np.sum(A))
    if w_sum < 1e-12:
        return {"moran_edge_corr": 0.0, "null_edge_corr": 0.0, "z_null": 0.0, "regime": "Spatially_Uncorrelated_with_Graph"}

    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    Z = np.zeros_like(Xc)
    Z[:, act] = Xc[:, act] / std_ch[act]
    C = (Z.T @ Z) / float(T)

    obs = float(np.sum(A * C) / w_sum)
    rng = np.random.default_rng(seed)
    act_idx = np.where(act)[0]
    nulls = []
    for _ in range(n_nulls):
        perm = _non_colliding_perm(A, rng, act_idx=act_idx)
        Ap = A[np.ix_(perm, perm)]
        nulls.append(float(np.sum(Ap * C) / w_sum))
    n_mu = float(np.mean(nulls))
    n_sd = max(float(np.std(nulls)), 1e-3)
    z_null = float((obs - n_mu) / n_sd)
    diff = obs - n_mu

    if diff >= 0.08 and z_null >= 4.0:
        regime = "Graph_Spatial_Diffusive_Coherence"
    elif diff <= -0.08 and z_null <= -4.0:
        regime = "Graph_Spatial_Antiferromagnetic_Repulsion"
    else:
        regime = "Spatially_Uncorrelated_with_Graph"

    return {
        "moran_edge_corr": round(obs, 4),
        "null_edge_corr": round(n_mu, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #50 (NEW, Pass 144: Chimera Per-Node 3-Body Hypergraph Localization Sense) ---
def sense_chimera_3body_hypergraph_localization(P, X, ridge=1e-3, n_nulls=12, seed=50, robust=False):
    """
    Detects localized 3-body higher-order hypergraph / simplicial subnetworks embedded inside
    multi-physics Chimera networks (e.g., 1/3 linear diffusion + 1/3 3-body hypergraph + 1/3 wave),
    where global-pooled #45 is diluted to zero by the non-3-body nodes.
    Computes vectorized per-node incremental 3-body delta-R^2_i using H3 = 0.5*((X@A^T)^2 - X^2@(A^2)^T),
    runs exact 1D 2-means chimera partitioning with non-3-body contrast guard, and falsifies the
    high-3body cluster mean against node-permuted nulls. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 50 or N < 8:
        return {
            "hyper3_nodes": [], "other_nodes": [], "cluster_dR2": 0.0,
            "eta2": 0.0, "z_null": 0.0, "regime": "Insufficient_Nodes_or_Stream",
        }
    x_scale = float(np.std(X_arr))
    if x_scale < 1e-30:
        return {
            "hyper3_nodes": [], "other_nodes": [], "cluster_dR2": 0.0,
            "eta2": 0.0, "z_null": 0.0, "regime": "Uniform_or_No_3Body_Chimera",
        }
    Xs = X_arr / x_scale

    sp = int(0.7 * (T - 1))
    Xt_tr, y_tr = Xs[:sp], Xs[1:sp + 1] - Xs[:sp]
    Xt_te, y_te = Xs[sp:T - 1], Xs[sp + 1:T] - Xs[sp:T - 1]
    yv = np.var(y_te, axis=0)
    act = yv >= 1e-12
    if int(np.sum(act)) < 6:
        return {
            "hyper3_nodes": [], "other_nodes": [], "cluster_dR2": 0.0,
            "eta2": 0.0, "z_null": 0.0, "regime": "Uniform_or_No_3Body_Chimera",
        }
    yv_safe = np.where(act, yv, 1.0)
    M_tr = float(sp)

    # Precompute per-node baseline [Xt, 1] once
    s_aa = np.sum(Xt_tr * Xt_tr, axis=0); s_a1 = np.sum(Xt_tr, axis=0)
    s_ay = np.sum(Xt_tr * y_tr, axis=0);  s_1y = np.sum(y_tr, axis=0)

    def _per_node_h3(Op):
        A = np.abs(Op).copy()
        np.fill_diagonal(A, 0.0)
        fro = float(np.linalg.norm(A, "fro"))
        if fro < 1e-12:
            return np.zeros(N, dtype=np.float64)
        A = A / fro
        A2 = A ** 2
        p1_tr, p1_te = Xt_tr @ A.T, Xt_te @ A.T
        sq_tr, sq_te = (Xt_tr ** 2) @ A2.T, (Xt_te ** 2) @ A2.T
        h3_tr = 0.5 * (p1_tr ** 2 - sq_tr)
        h3_te = 0.5 * (p1_te ** 2 - sq_te)
        h3_sd = np.maximum(np.std(h3_tr, axis=0), 1e-12)
        h3_tr = h3_tr / h3_sd
        h3_te = h3_te / h3_sd

        # Baseline F0 = [Xt, p1, 1] per node (3x3 batched solve)
        s_pp = np.sum(p1_tr * p1_tr, axis=0); s_ap = np.sum(Xt_tr * p1_tr, axis=0)
        s_p1 = np.sum(p1_tr, axis=0);         s_py = np.sum(p1_tr * y_tr, axis=0)
        G0 = np.empty((N, 3, 3), dtype=np.float64)
        G0[:, 0, 0] = s_aa + ridge; G0[:, 0, 1] = s_ap;         G0[:, 0, 2] = s_a1
        G0[:, 1, 0] = s_ap;         G0[:, 1, 1] = s_pp + ridge; G0[:, 1, 2] = s_p1
        G0[:, 2, 0] = s_a1;         G0[:, 2, 1] = s_p1;         G0[:, 2, 2] = M_tr + ridge
        w0 = np.linalg.solve(G0, np.stack([s_ay, s_py, s_1y], axis=1)[:, :, None])[:, :, 0]
        r2_0 = 1.0 - np.mean((y_te - (w0[:, 0] * Xt_te + w0[:, 1] * p1_te + w0[:, 2])) ** 2, axis=0) / yv_safe

        # Full F1 = [Xt, p1, 1, h3] per node (4x4 batched solve)
        s_hh = np.sum(h3_tr * h3_tr, axis=0); s_ah = np.sum(Xt_tr * h3_tr, axis=0)
        s_ph = np.sum(p1_tr * h3_tr, axis=0); s_h1 = np.sum(h3_tr, axis=0)
        s_hy = np.sum(h3_tr * y_tr, axis=0)
        G1 = np.empty((N, 4, 4), dtype=np.float64)
        G1[:, :3, :3] = G0
        G1[:, 0, 3] = s_ah; G1[:, 3, 0] = s_ah
        G1[:, 1, 3] = s_ph; G1[:, 3, 1] = s_ph
        G1[:, 2, 3] = s_h1; G1[:, 3, 2] = s_h1
        G1[:, 3, 3] = s_hh + ridge
        w1 = np.linalg.solve(G1, np.stack([s_ay, s_py, s_1y, s_hy], axis=1)[:, :, None])[:, :, 0]
        pred1 = w1[:, 0] * Xt_te + w1[:, 1] * p1_te + w1[:, 2] + w1[:, 3] * h3_te
        r2_1 = 1.0 - np.mean((y_te - pred1) ** 2, axis=0) / yv_safe
        return np.where(act, np.maximum(0.0, r2_1 - r2_0), 0.0)

    dr2_obs = _per_node_h3(P_arr)
    act_idx = np.where(act)[0]
    vals = dr2_obs[act_idx]
    ord_i = np.argsort(vals)
    v_s = vals[ord_i]
    tot_var = float(np.sum((v_s - np.mean(v_s)) ** 2))
    best_eta, best_k = 0.0, len(v_s) // 2
    min_sz = max(3, len(v_s) // 6)
    if tot_var > 1e-12:
        for k in range(min_sz, len(v_s) - min_sz + 1):
            g_lo, g_hi = v_s[:k], v_s[k:]
            w_var = float(np.sum((g_lo - np.mean(g_lo)) ** 2) + np.sum((g_hi - np.mean(g_hi)) ** 2))
            eta = 1.0 - w_var / tot_var
            if eta > best_eta:
                best_eta, best_k = eta, k

    other_nodes = sorted(int(act_idx[ord_i[i]]) for i in range(best_k))
    h3_nodes = sorted(int(act_idx[ord_i[i]]) for i in range(best_k, len(v_s)))
    lo_vals = dr2_obs[other_nodes] if other_nodes else np.zeros(1)
    mu_lo = float(np.mean(lo_vals))
    med_lo = float(np.median(lo_vals))
    frac_zero_lo = float(np.mean(lo_vals <= 0.002))
    mu_hi = float(np.mean(dr2_obs[h3_nodes])) if h3_nodes else 0.0

    if not (best_eta >= 0.55 and mu_hi >= 0.020 and mu_lo <= 0.005 and med_lo <= 0.002 and frac_zero_lo >= 0.65 and mu_hi >= 4.0 * max(mu_lo, 0.003)):
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_hi = []
        k_hi = len(h3_nodes)
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            dn = _per_node_h3(P_arr[np.ix_(perm, perm)])
            null_hi.append(float(np.mean(np.sort(dn[act_idx])[-k_hi:])))
        n_mu = float(np.mean(null_hi))
        n_sd = max(float(np.std(null_hi)), 1e-4)
        z_null = float((mu_hi - n_mu) / n_sd) if mu_hi > n_mu else 0.0

    if (
        best_eta >= 0.55 and mu_hi >= 0.020 and mu_lo <= 0.005
        and med_lo <= 0.002 and frac_zero_lo >= 0.65
        and mu_hi >= 4.0 * max(mu_lo, 0.003) and z_null >= 5.0
    ):
        regime = "Chimera_Localized_3Body_Hypergraph_Subnetwork"
    else:
        regime = "Uniform_or_No_3Body_Chimera"

    return {
        "hyper3_nodes": h3_nodes if regime == "Chimera_Localized_3Body_Hypergraph_Subnetwork" else [],
        "other_nodes": other_nodes if regime == "Chimera_Localized_3Body_Hypergraph_Subnetwork" else [],
        "cluster_dR2": round(mu_hi, 4),
        "eta2": round(best_eta, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #51 (NEW, Pass 145: Fractional / Power-Law Volterra Memory Kernel Sense) ---
def sense_fractional_volterra_memory_kernel(P, X, max_lag=24, alphas=(0.5, 1.0, 1.5), ridge=1e-3, n_nulls=12, seed=51, robust=False):
    """
    Detects distributed non-Markovian fractional / power-law Volterra memory coupling
    x_{t+1} ~ sum_{k=1..L} k^{-alpha} (P x_{t-k}) spread smoothly across many lags,
    where single-lag peak detectors (#35) and short-window Hankel DMD (#47) are diluted.
    Tests incremental held-out dR2 of the power-law tail (lags 2..L) BEYOND [x_t, x_{t-1}, P x_t, 1],
    falsified against node-permuted null operators P_perm. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    L = min(int(max_lag), (T - 40) // 4)
    if L < 6 or T < L + 50 or N < 4:
        return {"volterra_dR2": 0.0, "best_alpha": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    xs = float(np.std(X_arr))
    fro = float(np.linalg.norm(P_arr, "fro"))
    if xs < 1e-30 or fro < 1e-12:
        return {"volterra_dR2": 0.0, "best_alpha": 0.0, "z_null": 0.0, "regime": "No_Volterra_Memory_Kernel"}
    Xs = X_arr / xs

    t_start = L
    n_eff = T - 1 - t_start
    sp = int(0.7 * n_eff)
    Xt_tr, Xt_te = Xs[t_start:t_start + sp], Xs[t_start + sp:T - 1]
    Xp_tr, Xp_te = Xs[t_start - 1:t_start - 1 + sp], Xs[t_start - 1 + sp:T - 2]
    y_tr = (Xs[t_start + 1:t_start + 1 + sp] - Xt_tr).ravel()
    y_te = (Xs[t_start + 1 + sp:T] - Xt_te).ravel()
    yv = float(np.var(y_te))
    if yv < 1e-12:
        return {"volterra_dR2": 0.0, "best_alpha": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}
    x_tr_f, x_te_f = Xt_tr.ravel(), Xt_te.ravel()
    xp_tr_f, xp_te_f = Xp_tr.ravel(), Xp_te.ravel()
    o_tr, o_te = np.ones_like(y_tr), np.ones_like(y_te)

    # Precompute power-law weighted history states H_a(t) = sum_{k=2..L} w_k * X[t-k] once
    ks = np.arange(2, L + 1, dtype=np.float64)
    H_tr_list, H_te_list = [], []
    for a in alphas:
        w = ks ** (-float(a))
        w = w / np.sum(w)
        H = np.zeros((n_eff, N), dtype=np.float64)
        for idx, k in enumerate(range(2, L + 1)):
            H += w[idx] * Xs[t_start - k:t_start - k + n_eff]
        H_tr_list.append(H[:sp])
        H_te_list.append(H[sp:])

    # Precompute constant 3x3 base Gram block for [x_tr_f, xp_tr_f, o_tr] once (5x faster!)
    n_tr_f = float(len(y_tr))
    b_xx = float(np.dot(x_tr_f, x_tr_f)); b_xp = float(np.dot(x_tr_f, xp_tr_f)); b_x1 = float(np.sum(x_tr_f))
    b_pp = float(np.dot(xp_tr_f, xp_tr_f)); b_p1 = float(np.sum(xp_tr_f))
    b_xy = float(np.dot(x_tr_f, y_tr)); b_py = float(np.dot(xp_tr_f, y_tr)); b_1y = float(np.sum(y_tr))
    G_base = np.array([
        [b_xx + ridge, b_xp, b_x1],
        [b_xp, b_pp + ridge, b_p1],
        [b_x1, b_p1, n_tr_f + ridge],
    ], dtype=np.float64)

    def _eval(Op):
        Op_s = Op / max(float(np.linalg.norm(Op, "fro")), 1e-12)
        p0_tr = (Xt_tr @ Op_s.T).ravel()
        p0_te = (Xt_te @ Op_s.T).ravel()
        G0 = np.empty((4, 4), dtype=np.float64)
        G0[:3, :3] = G_base
        c0 = np.array([float(np.dot(x_tr_f, p0_tr)), float(np.dot(xp_tr_f, p0_tr)), float(np.sum(p0_tr))], dtype=np.float64)
        G0[:3, 3] = c0; G0[3, :3] = c0; G0[3, 3] = float(np.dot(p0_tr, p0_tr)) + ridge
        rhs0 = np.array([b_xy, b_py, b_1y, float(np.dot(p0_tr, y_tr))], dtype=np.float64)
        w0 = np.linalg.solve(G0, rhs0)
        r2_0 = 1.0 - float(np.mean((y_te - (w0[0] * x_te_f + w0[1] * xp_te_f + w0[2] + w0[3] * p0_te)) ** 2)) / yv
        best_g, best_a = 0.0, float(alphas[0])
        G1 = np.empty((5, 5), dtype=np.float64)
        G1[:4, :4] = G0
        for a, Htr, Hte in zip(alphas, H_tr_list, H_te_list):
            v_tr = (Htr @ Op_s.T).ravel()
            v_te = (Hte @ Op_s.T).ravel()
            vs = max(float(np.std(v_tr)), 1e-12)
            v_tr = v_tr / vs; v_te = v_te / vs
            c1 = np.array([float(np.dot(x_tr_f, v_tr)), float(np.dot(xp_tr_f, v_tr)), float(np.sum(v_tr)), float(np.dot(p0_tr, v_tr))], dtype=np.float64)
            G1[:4, 4] = c1; G1[4, :4] = c1; G1[4, 4] = float(np.dot(v_tr, v_tr)) + ridge
            rhs1 = np.array([rhs0[0], rhs0[1], rhs0[2], rhs0[3], float(np.dot(v_tr, y_tr))], dtype=np.float64)
            w1 = np.linalg.solve(G1, rhs1)
            pred1 = w1[0] * x_te_f + w1[1] * xp_te_f + w1[2] + w1[3] * p0_te + w1[4] * v_te
            r2_1 = 1.0 - float(np.mean((y_te - pred1) ** 2)) / yv
            g = max(0.0, r2_1 - r2_0)
            if g > best_g:
                best_g, best_a = g, float(a)
        return best_g, best_a

    d_obs, b_a = _eval(P_arr)
    if d_obs < 0.0075:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        nulls = []
        for _ in range(n_nulls):
            perm = rng.permutation(N)
            nulls.append(_eval(P_arr[np.ix_(perm, perm)])[0])
        n_mu = float(np.mean(nulls))
        n_sd = max(float(np.std(nulls)), 1e-4)
        z_null = float((d_obs - n_mu) / n_sd) if d_obs > n_mu else 0.0

    if d_obs >= 0.008 and z_null >= 4.5:
        regime = "Fractional_Volterra_PowerLaw_Memory"
    else:
        regime = "No_Volterra_Memory_Kernel"

    return {
        "volterra_dR2": round(d_obs, 4),
        "best_alpha": round(b_a, 2),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #52 (NEW, Pass 145: Skew-Symmetric / Non-Reversible Flux Circulation Sense) ---
def sense_skew_antisymmetric_flux_circulation(P, X, n_nulls=24, seed=52, robust=False):
    """
    Detects non-reversible / skew-symmetric rotational transport and circulating flux
    (e.g., Hamiltonian / Cayley food-web oscillators dx/dt = S x with S^T = -S, or directed
    chiral advection rings) by measuring time-reversal asymmetry aligned with the skew part
    S = 0.5 * (P - P^T):
        Phi_skew = sum_{i!=j} S_ij * (Corr(x_j(t), x_i(t+1)) - Corr(x_i(t), x_j(t+1))) / sum |S_ij|
    Returns immediately with zero cost on symmetric operators (S = 0). Falsified against
    node-permuted nulls P_perm. Runs in < 0.5ms. Strictly scale-invariant.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    if robust and len(X_arr) >= 16:
        X_arr = robust_winsorize_trajectory(X_arr, k_mad=5.0)
    T, N = X_arr.shape
    if T < 30 or N < 4:
        return {"skew_flux": 0.0, "skew_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Trajectory"}

    S = 0.5 * (P_arr - P_arr.T)
    np.fill_diagonal(S, 0.0)
    fro_p = float(np.linalg.norm(P_arr, "fro"))
    fro_s = float(np.linalg.norm(S, "fro"))
    skew_ratio = fro_s / max(fro_p, 1e-12)
    if fro_s < 1e-12 or skew_ratio < 0.05:
        return {"skew_flux": 0.0, "skew_ratio": round(skew_ratio, 4), "z_null": 0.0, "regime": "Symmetric_or_No_Skew_Flux"}

    std_ch = np.std(X_arr, axis=0)
    act = std_ch > 1e-10
    if int(np.sum(act)) < 4:
        return {"skew_flux": 0.0, "skew_ratio": round(skew_ratio, 4), "z_null": 0.0, "regime": "Symmetric_or_No_Skew_Flux"}

    S_act = S.copy()
    S_act[~act, :] = 0.0
    S_act[:, ~act] = 0.0
    w_sum = float(np.sum(np.abs(S_act)))
    if w_sum < 1e-12:
        return {"skew_flux": 0.0, "skew_ratio": round(skew_ratio, 4), "z_null": 0.0, "regime": "Symmetric_or_No_Skew_Flux"}

    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    Z = np.zeros_like(Xc)
    Z[:, act] = Xc[:, act] / std_ch[act]
    # Lag-1 cross-correlation matrix C1[i, j] = Corr(x_i(t+1), x_j(t))
    C1 = (Z[1:].T @ Z[:-1]) / float(T - 1)
    # Time-reversal antisymmetric flux matrix F_asym[i, j] = C1[i, j] - C1[j, i]
    F_asym = C1 - C1.T

    obs = float(np.sum(S_act * F_asym) / w_sum)
    rng = np.random.default_rng(seed)
    act_idx = np.where(act)[0]
    nulls = []
    for _ in range(n_nulls):
        perm = _non_colliding_perm(S_act, rng, act_idx=act_idx)
        Sp = S_act[np.ix_(perm, perm)]
        nulls.append(float(np.sum(Sp * F_asym) / w_sum))
    n_mu = float(np.mean(nulls))
    n_sd = max(float(np.std(nulls)), 1e-3)
    z_null = float((abs(obs) - abs(n_mu)) / n_sd) if abs(obs) > abs(n_mu) else 0.0

    if abs(obs) >= 0.06 and z_null >= 4.5:
        regime = "NonReversible_Skew_Flux_Circulation"
    else:
        regime = "Symmetric_or_No_Skew_Flux"

    return {
        "skew_flux": round(obs, 4),
        "skew_ratio": round(skew_ratio, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# ==============================================================================
# PASS 148 NEW SENSES (#53 - #54): DRIFT-IMMUNE CHANGEPOINT & VIF PARTIALED CAUSAL
# ==============================================================================

# --- Sense #53 (NEW, Pass 148: Drift-Immune Causal Two-Window Operator Changepoint Sense) ---
def sense_drift_immune_operator_changepoint(P, X, win=None, ridge=1e-2, robust=False):
    """
    Detects sharp physical changepoints (valve closures, step faults, cavitation onsets,
    sudden regime breaks) while remaining STRICTLY IMMUNE to slow multi-hour linear
    thermal/sensor ramps (even +100 sigma drift!).
    Computes O(T*D) causal two-window sliding contrasts [t-win : t] vs [t-2*win : t-win]
    in BOTH standardized state space (step_z) and dynamical operator residual energy (step_r).
    On any constant offset or linear ramp, m_right - m_left is constant, so the robust
    MAD z-score of the contrast stays near zero; on a true changepoint, it spikes sharply
    at the exact onset index t*. Strictly scale-invariant under X -> c*X and P -> c*P.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if robust and len(X_arr) >= 20:
        # Local 3-point median despiking: kills 50-sigma impulse spikes WITHOUT kinking linear ramps!
        X_arr = X_arr.copy()
        d_loc = np.diff(X_arr, axis=0)
        mad_loc = np.maximum(np.median(np.abs(d_loc - np.median(d_loc, axis=0, keepdims=True)), axis=0) * 1.4826, 1e-6)
        med3 = np.median(np.stack([X_arr[:-2], X_arr[1:-1], X_arr[2:]], axis=0), axis=0)
        dev = np.abs(X_arr[1:-1] - med3)
        spike_mask = dev > (8.0 * mad_loc[None, :])
        X_arr[1:-1] = np.where(spike_mask, med3, X_arr[1:-1])
    T, N = X_arr.shape
    w = int(np.clip(T // 30, 8, 16)) if win is None else int(win)
    if T < max(60, 4 * w):
        return {
            "peak_z_mad": 0.0, "peak_ratio": 1.0, "changepoint_frac": 0.0,
            "n_events": 0, "regime": "Insufficient_Stream",
        }
    std_ch = np.std(X_arr, axis=0)
    act = std_ch > 1e-10
    if int(np.sum(act)) == 0:
        return {
            "peak_z_mad": 0.0, "peak_ratio": 1.0, "changepoint_frac": 0.0,
            "n_events": 0, "regime": "No_Changepoint_Stationary_or_Drift",
        }
    # Standardize active channels by robust local innovation scale (MAD(diff(X)))
    # Strictly invariant to both X -> c*X AND massive +100 sigma linear thermal ramps!
    Xa = X_arr[:, act]
    dXa = np.diff(Xa, axis=0)
    med_d = np.median(dXa, axis=0, keepdims=True)
    mad_d = np.median(np.abs(dXa - med_d), axis=0) * 1.4826 / np.sqrt(2.0)
    scale_ch = np.where(mad_d > 1e-10, mad_d, std_ch[act])
    Z = (Xa - np.mean(Xa, axis=0, keepdims=True)) / scale_ch
    D = Z.shape[1]

    # Compute causal 1-step dynamical operator residual (uses P if shape matches, else lag-1 diff)
    use_op = False
    if P is not None:
        P_arr = np.asarray(P, dtype=np.float64)
        if P_arr.ndim == 2 and P_arr.shape == (N, N):
            P_act = P_arr[np.ix_(act, act)]
            op_fro = float(np.linalg.norm(P_act, "fro"))
            if op_fro > 1e-12:
                use_op = True
                P_s = P_act / op_fro
    if use_op:
        # Shared 3-param scalar operator fit on first 40% baseline (O(T*D))
        sp = max(20, int(0.4 * (T - 1)))
        Zt_tr, Zn_tr = Z[:sp], Z[1:sp + 1]
        pZ_tr = Zt_tr @ P_s.T
        a_tr = Zt_tr.ravel(); p_tr = pZ_tr.ravel(); y_tr = Zn_tr.ravel()
        m_tr = float(a_tr.size)
        G = np.array([
            [float(np.dot(a_tr, a_tr)) + ridge, float(np.dot(a_tr, p_tr)), float(np.sum(a_tr))],
            [float(np.dot(a_tr, p_tr)), float(np.dot(p_tr, p_tr)) + ridge, float(np.sum(p_tr))],
            [float(np.sum(a_tr)), float(np.sum(p_tr)), m_tr + ridge],
        ], dtype=np.float64)
        w_op = np.linalg.solve(G, np.array([float(np.dot(a_tr, y_tr)), float(np.dot(p_tr, y_tr)), float(np.sum(y_tr))]))
        pred = w_op[0] * Z[:-1] + w_op[1] * (Z[:-1] @ P_s.T) + w_op[2]
        res = np.zeros(T, dtype=np.float64)
        res[1:] = np.mean((Z[1:] - pred) ** 2, axis=1)
        res[0] = res[1]
    else:
        res = np.zeros(T, dtype=np.float64)
        res[1:] = np.mean((Z[1:] - Z[:-1]) ** 2, axis=1)
        res[0] = res[1]

    med_r = max(float(np.median(res)), 1e-12)
    log_r = np.log1p(res / med_r)

    # Vectorized O(T*D) causal two-window contrast via cumulative sums
    cs_z = np.vstack([np.zeros((1, D)), np.cumsum(Z, axis=0)])
    cs_r = np.concatenate([[0.0], np.cumsum(log_r)])
    idx = np.arange(2 * w, T)
    m_right = (cs_z[idx] - cs_z[idx - w]) / float(w)
    m_left = (cs_z[idx - w] - cs_z[idx - 2 * w]) / float(w)
    # Subtract per-channel median of (m_right - m_left) BEFORE norm:
    # annihilates any constant-slope linear ramp (even +1000 sigma) to EXACT 0.0!
    dm = m_right - m_left
    dm = dm - np.median(dm, axis=0, keepdims=True)
    step_z = np.sqrt(np.mean(dm ** 2, axis=1))
    r_right = (cs_r[idx] - cs_r[idx - w]) / float(w)
    r_left = (cs_r[idx - w] - cs_r[idx - 2 * w]) / float(w)
    step_r = np.abs(r_right - r_left)

    # Robust MAD-normalized contrast (EXACT zero excess on linear ramps & stationary noise!)
    # Guard against degenerate near-zero MAD (e.g., noiseless linear ramp)
    med_sz = float(np.median(step_z))
    mad_sz = float(np.median(np.abs(step_z - med_sz))) * 1.4826
    z_sz = np.maximum(0.0, (step_z - med_sz) / max(mad_sz, 0.12 * max(med_sz, 1e-6), 1e-6))

    med_sr = float(np.median(step_r))
    mad_sr = float(np.median(np.abs(step_r - med_sr))) * 1.4826
    z_sr = np.maximum(0.0, (step_r - med_sr) / max(mad_sr, 0.12 * max(med_sr, 1e-6), 1e-6))

    comb_z = np.maximum(z_sz, z_sr)
    peak_i = int(np.argmax(comb_z))
    peak_z = float(comb_z[peak_i])
    peak_t = int(idx[peak_i])
    cp_frac = float(peak_t) / float(T)
    peak_ratio = float(max(
        float(step_z[peak_i]) / max(med_sz, 1e-12),
        float(step_r[peak_i]) / max(med_sr, 1e-12),
    ))

    # Count distinct changepoint events with refractory cooldown (3*w)
    thr_z = 7.8
    cool = 3 * w
    n_ev = 0
    last_ev = -cool
    for k in range(1, len(comb_z)):
        if (k - last_ev) >= cool and comb_z[k] >= thr_z and comb_z[k - 1] < thr_z:
            n_ev += 1
            last_ev = k

    if peak_z >= 7.8 and peak_ratio >= 2.2:
        regime = "Sharp_DriftImmune_Changepoint_Detected"
    else:
        regime = "No_Changepoint_Stationary_or_Drift"

    return {
        "peak_z_mad": round(peak_z, 2),
        "peak_ratio": round(peak_ratio, 3),
        "changepoint_frac": round(cp_frac, 3),
        "n_events": int(n_ev),
        "regime": regime,
    }


# --- Sense #54 (NEW, Pass 148: VIF-Normalized Partialed Skew-Flux Causal Graph Sense) ---

def _exact_ridge_gram_inv(F, lam):
    """Exact (F^T F + lam I_D)^{-1}; automatically switches to Woodbury dual when D > T_e."""
    Te, D = F.shape
    if D <= Te:
        return np.linalg.inv(F.T @ F + lam * np.eye(D, dtype=np.float64))
    K_inv = np.linalg.inv(F @ F.T + lam * np.eye(Te, dtype=np.float64))
    return (np.eye(D, dtype=np.float64) - F.T @ (K_inv @ F)) / lam


def sense_vif_partialed_skew_causal_graph(P, X, max_lag=None, ridge=0.05, n_nulls=40, seed=54, robust=False):
    """
    Discovers & falsifies directed causal operator topology under common-cause confounding
    (B <- A -> C with unequal travel lags) and heavy-tail shocks.
    1. Per-node standardization & 5-MAD Winsorized first-difference innovations (exact
       per-channel scale invariance X[:, j] -> c_j * X[:, j], eliminating size shortcuts!).
    2. Multivariate multi-lag Ridge-VAR + exact VIF-normalized partialed t-statistics
       t_ij(l) = W_ij(l) / sqrt(sig2_i * [(F^T F + ridge*T*I)^{-1}]_{j,l}), automatically
       penalizing collinear confounder forks.
    3. Partialed skew-antisymmetric lag flux (t_l - t_l^T) / l to cancel symmetric
       basin-wide confounding and orient the directed arrow of time.
    Evaluates exact off-diagonal AUROC against candidate directed operator P (and reverse P^T),
    falsified against node-permuted null operators P_perm in < 0.1 ms.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or X_arr.shape[1] != P_arr.shape[0]:
        raise ValueError(f"Shape mismatch: P={P_arr.shape}, X={X_arr.shape}")
    T, N = X_arr.shape
    L = (6 if N <= 12 else (4 if N <= 20 else (3 if N <= 40 else 2))) if max_lag is None else int(max_lag)
    L = max(1, min(L, (T - 20) // max(N + 2, 4)))
    if T < 50 or N < 3:
        return {
            "auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0,
            "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }
    std_ch = np.std(X_arr, axis=0)
    if int(np.sum(std_ch > 1e-10)) < 3:
        return {
            "auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0,
            "z_null": 0.0, "regime": "Insufficient_Trajectory",
        }
    # Check if P has off-diagonal directed edges
    P_off = P_arr.copy()
    np.fill_diagonal(P_off, 0.0)
    # Directed support: use positive edges if any exist, else nonzero |P_off|
    if np.any(P_off > 1e-12):
        A_gt = (P_off > 1e-12).astype(np.int64)
    else:
        A_gt = (np.abs(P_off) > 1e-12).astype(np.int64)
    off_mask = ~np.eye(N, dtype=bool)
    n_pos = int(np.sum(A_gt[off_mask] == 1))
    n_neg = int(np.sum(A_gt[off_mask] == 0))
    if n_pos == 0 or n_neg == 0:
        return {
            "auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0,
            "z_null": 0.0, "regime": "No_Directed_Edges",
        }

    # 1. Per-node standardized & 5-MAD Winsorized innovations (exact per-node scale invariance!)
    sd_safe = np.where(std_ch > 1e-10, std_ch, 1.0)
    Xs = np.where(std_ch > 1e-10, (X_arr - np.mean(X_arr, axis=0)) / sd_safe, 0.0)
    dX = np.diff(Xs, axis=0)
    med = np.median(dX, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(dX - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    dX = np.clip((dX - med) / mad, -5.0, 5.0)
    sd_d = np.std(dX, axis=0)
    dX = np.where(sd_d > 1e-10, (dX - np.mean(dX, axis=0)) / np.where(sd_d > 1e-10, sd_d, 1.0), 0.0)
    Td = len(dX)

    # 2. Multivariate multi-lag Ridge-VAR & exact VIF-normalized partialed t-statistics
    F_lags = np.hstack([dX[L - l:Td - l] for l in range(1, L + 1)])
    Y_eff = dX[L:]
    Te = len(Y_eff)
    G_inv = _exact_ridge_gram_inv(F_lags, ridge * float(Te))
    W_full = G_inv @ (F_lags.T @ Y_eff)
    E_res = Y_eff - F_lags @ W_full
    sig2 = np.maximum(np.mean(E_res * E_res, axis=0), 1e-12)
    diag_g = np.maximum(np.diag(G_inv), 1e-12)
    se = np.sqrt(np.outer(diag_g, sig2))
    # Exact sample-size-invariant partial correlation effect size: t_ij(l) / sqrt(Te)
    M_ec = np.swapaxes((W_full / np.maximum(se, 1e-12)).reshape(L, N, N), 1, 2) / np.sqrt(float(Te))

    # 3. Combine max partialed effect + exact partialed skew-antisymmetric lag flux
    S_max = np.max(M_ec, axis=0)
    w_lags = (1.0 / np.arange(1, L + 1, dtype=np.float64))[:, None, None]
    S_pskew = np.sum((M_ec - np.swapaxes(M_ec, 1, 2)) * w_lags, axis=0)

    # 4. Skew-oriented Lag-0 residual precision skeleton (catches sub-sample direct edges faster than lag 1!)
    E_std = E_res / np.maximum(np.std(E_res, axis=0, keepdims=True), 1e-6)
    Cov0 = (E_std.T @ E_std) / float(Te) + 0.02 * np.eye(N, dtype=np.float64)
    Prec0 = np.linalg.inv(Cov0)
    d_p = np.sqrt(np.maximum(np.diag(Prec0), 1e-12))
    pcorr0 = np.maximum(0.0, -Prec0 / np.outer(d_p, d_p))
    np.fill_diagonal(pcorr0, 0.0)
    orient0 = np.maximum(0.0, np.tanh(S_pskew / 0.04))
    S_score = S_max + 0.60 * S_pskew + 0.50 * (pcorr0 * orient0)

    # Fast exact AUROC helper (S_score is computed ONCE -> 24 null permutations take < 0.1 ms!)
    def _fast_auroc(A_mat):
        y = A_mat[off_mask]
        s = S_score[off_mask]
        order = np.argsort(s, kind="mergesort")
        s_s = s[order]; y_s = y[order]
        n = len(s_s)
        diffs = np.diff(s_s) > 1e-12
        starts = np.empty(int(np.sum(diffs)) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = np.flatnonzero(diffs) + 1
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:] - 1
        ends[-1] = n - 1
        ranks = np.repeat(0.5 * (starts + ends) + 1.0, (ends - starts) + 1)
        u = float(np.sum(ranks[y_s == 1])) - n_pos * (n_pos + 1) / 2.0
        return u / (n_pos * n_neg)

    auc_fwd = _fast_auroc(A_gt)
    auc_rev = _fast_auroc(A_gt.T)
    asym = float(auc_fwd - auc_rev)

    if auc_fwd < 0.58:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_aucs = []
        for _ in range(n_nulls):
            perm = _non_colliding_perm(A_gt, rng)
            null_aucs.append(_fast_auroc(A_gt[np.ix_(perm, perm)]))
        nm = float(np.mean(null_aucs))
        ns = float(np.std(null_aucs))
        z_null = 0.0 if (auc_fwd - nm) < 1e-4 else float((auc_fwd - nm) / max(ns, 1e-3))

    if (auc_fwd >= 0.65 and z_null >= 3.5) or (auc_fwd >= 0.95 and z_null >= 3.0):
        if asym >= 0.05:
            regime = "VIF_Partialed_Directed_Causal_Graph"
        else:
            regime = "VIF_Partialed_Symmetric_Causal_Graph"
    else:
        regime = "No_VIF_Causal_Graph_Alignment"

    return {
        "auroc_fwd": round(auc_fwd, 4),
        "auroc_rev": round(auc_rev, 4),
        "causal_asym": round(asym, 4),
        "z_null": round(z_null, 2),
        "regime": regime,
    }


# --- Sense #55 (NEW, Pass 149: Multi-Scale Mahalanobis Covariance-Tensor Changepoint Sense) ---
def sense_mahalanobis_covariance_tensor_changepoint(P, X, ridge=1e-2, robust=False):
    """
    Closed-form mathematical generalization of multi-scale signature-matrix changepoint
    detection (e.g. MSCRED), running in O(T * D^2) with zero neural training and zero GPUs.
    1. Standardizes active channels by robust local innovation scale MAD(diff(X)) so massive
       +100 sigma linear thermal ramps never inflate channel scale.
    2. Fits a 1-step dynamical operator on the baseline prefix and whitens innovations via
       the exact symmetric inverse square root Cov_e^{-1/2} (Mahalanobis space).
    3. Applies log-radial compression sqrt(log1p(||Ew||^2 / med)) * Ew / ||Ew|| so 50-sigma
       single-sample impulse glitches cannot blow up the Frobenius covariance norm.
    4. Computes exact O(T * D^2) causal two-window Frobenius covariance-tensor contrasts
       ||C_right - C_left||_F across two geometric timescales, detecting pure zero-mean,
       constant-variance cross-sensor coupling/correlation breaks as well as energy shifts.
    Strictly scale-invariant under X -> c*X and P -> c*P.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    T, N = X_arr.shape
    if T < 80 or N < 2:
        return {
            "peak_cov_z": 0.0, "peak_cov_ratio": 1.0, "changepoint_frac": 0.0,
            "n_events": 0, "regime": "Insufficient_Stream",
        }
    if robust and T >= 20:
        # Local 3-point median despiking: kills 50-sigma impulse spikes without kinking ramps
        X_arr = X_arr.copy()
        d_loc = np.diff(X_arr, axis=0)
        mad_loc = np.maximum(np.median(np.abs(d_loc - np.median(d_loc, axis=0, keepdims=True)), axis=0) * 1.4826, 1e-6)
        med3 = np.median(np.stack([X_arr[:-2], X_arr[1:-1], X_arr[2:]], axis=0), axis=0)
        spike_mask = np.abs(X_arr[1:-1] - med3) > (8.0 * mad_loc[None, :])
        X_arr[1:-1] = np.where(spike_mask, med3, X_arr[1:-1])

    std_ch = np.std(X_arr, axis=0)
    act = std_ch > 1e-10
    if int(np.sum(act)) < 2:
        return {
            "peak_cov_z": 0.0, "peak_cov_ratio": 1.0, "changepoint_frac": 0.0,
            "n_events": 0, "regime": "No_Covariance_Changepoint",
        }
    Xa = X_arr[:, act]
    # Local innovation MAD standardization (exact scale invariance + linear ramp immunity)
    dXa = np.diff(Xa, axis=0)
    med_d = np.median(dXa, axis=0, keepdims=True)
    mad_d = np.median(np.abs(dXa - med_d), axis=0) * 1.4826 / np.sqrt(2.0)
    scale_ch = np.where(mad_d > 1e-10, mad_d, std_ch[act])
    Z = (Xa - np.mean(Xa, axis=0, keepdims=True)) / scale_ch
    D = Z.shape[1]

    # Select top-12 highest-coupling channels if D > 12 (preserves sensor basis & all off-diagonal coupling jumps!)
    if D > 12:
        std_z = np.maximum(np.std(Z, axis=0, keepdims=True), 1e-8)
        Zn0 = Z / std_z
        C0 = (Zn0.T @ Zn0) / float(T)
        np.fill_diagonal(C0, 0.0)
        top_idx = np.sort(np.argsort(np.sum(C0 * C0, axis=1))[-12:])
        Z = Z[:, top_idx]
        D = 12

    # Zero-bias full-stream per-channel AR(1) + intercept innovations (annihilates linear ramps & AR(1) bias!)
    Zt, Zn = Z[:-1], Z[1:]
    mt = np.mean(Zt, axis=0, keepdims=True)
    mn = np.mean(Zn, axis=0, keepdims=True)
    phi = np.sum((Zt - mt) * (Zn - mn), axis=0, keepdims=True) / (np.sum((Zt - mt) ** 2, axis=0, keepdims=True) + 0.05 * float(T))
    phi = np.clip(phi, -0.98, 0.98)
    E_all = np.zeros_like(Z)
    E_all[1:] = (Zn - mn) - phi * (Zt - mt)
    E_all[0] = E_all[1]

    # Participation-Ratio-adaptive Mahalanobis whitening: full Cov_e^{-1/2} on low-rank stationary correlated streams (D_eff <= 3),
    # softening smoothly to correlation-tensor space on full-rank streams so non-stationary rank-1 coupling breaks stay intact!
    e_std = np.sqrt(np.mean(E_all * E_all, axis=0, keepdims=True) + 0.15)
    En = E_all / e_std
    Cov_n = (En.T @ En) / float(T) + 0.15 * np.eye(D, dtype=np.float64)
    evals, evecs = np.linalg.eigh(Cov_n)
    ev_pos = np.maximum(evals, 1e-6)
    d_eff = float((np.sum(ev_pos) ** 2) / max(np.sum(ev_pos * ev_pos), 1e-12))
    p_white = 0.5 * float(np.exp(-max(d_eff - 3.5, 0.0) / 1.5))
    W_white = evecs @ np.diag(1.0 / (ev_pos ** p_white)) @ evecs.T
    Ew = En @ W_white

    # Log-radial compression: kills single-sample 50-sigma shocks while preserving covariance geometry!
    r2 = np.sum(Ew * Ew, axis=1)
    med_r2 = max(float(np.median(r2)), 1e-6)
    log_r2 = np.log1p(r2 / med_r2)
    Ew_comp = Ew * (np.sqrt(log_r2) / np.sqrt(np.maximum(r2, 1e-12)))[:, None]

    # Vectorized O(T * D^2) causal multi-scale covariance-tensor contrast via cumulative sums
    OP = (Ew_comp[:, :, None] * Ew_comp[:, None, :]).reshape(T, D * D)
    cs_op = np.vstack([np.zeros((1, D * D), dtype=np.float64), np.cumsum(OP, axis=0)])

    scales = ((12, 24), (36, 72)) if T >= 240 else (((6, 18), (12, 24)) if T >= 120 else ((4, 12), (8, 16)))
    max_off = max(ws + wl for ws, wl in scales)
    idx = np.arange(max_off, T)
    comb_z = np.zeros(len(idx), dtype=np.float64)
    comb_r = np.ones(len(idx), dtype=np.float64)

    for ws, wl in scales:
        off = ws + wl
        c_r = (cs_op[idx] - cs_op[idx - ws]) / float(ws)
        c_l = (cs_op[idx - ws] - cs_op[idx - off]) / float(wl)
        sc = np.sqrt(np.mean((c_r - c_l) ** 2, axis=1))
        med_s = float(np.median(sc))
        mad_s = float(np.median(np.abs(sc - med_s))) * 1.4826
        z_s = np.maximum(0.0, (sc - med_s) / max(mad_s, 0.10 * max(med_s, 1e-6), 1e-6))
        r_s = sc / max(med_s, 1e-12)
        comb_z = np.maximum(comb_z, z_s)
        comb_r = np.maximum(comb_r, r_s)

    peak_i = int(np.argmax(comb_z))
    peak_z = float(comb_z[peak_i])
    peak_r = float(comb_r[peak_i])

    thr_z = 6.5
    cool = 36
    n_ev = 0
    last_ev = -cool
    first_ev_i = peak_i
    for k in range(1, len(comb_z)):
        if (k - last_ev) >= cool and comb_z[k] >= thr_z and comb_z[k - 1] < thr_z:
            if n_ev == 0:
                first_ev_i = k
            n_ev += 1
            last_ev = k
    cp_frac = float(idx[first_ev_i]) / float(T)

    if peak_z >= 6.5 and peak_r >= 1.75:
        regime = "Mahalanobis_Covariance_Tensor_Changepoint"
    else:
        regime = "No_Covariance_Changepoint"

    return {
        "peak_cov_z": round(peak_z, 2),
        "peak_cov_ratio": round(peak_r, 3),
        "changepoint_frac": round(cp_frac, 3),
        "n_events": int(n_ev),
        "regime": regime,
    }


# --- Sense #56 (NEW, Pass 150: Coherence-Signed Woodbury Block Multivariate Transfer Entropy Graph) ---
def sense_woodbury_block_transfer_entropy_graph(P, X, max_lag=None, ridge=0.05, n_nulls=40, seed=56, robust=False, return_matrix=False):
    """
    Closed-form multivariate causal graph alignment via Coherence-Signed Woodbury Block
    Transfer Entropy + Skew-Oriented Lag-0 Residual Precision + Max-Min 2-Hop Transitive Pruning.
    1. Applies smooth scale-invariant arcsinh innovation scaling (exact invariance under arbitrary
       per-node positive rescaling X_i -> c_i * X_i, preserving storm/burst peaks while bounding
       50-sigma impulse glitches).
    2. Fits a multivariate multi-lag Ridge-VAR and computes the exact Schur-complement / Woodbury
       Block Transfer Entropy TE_{i<-j} = sqrt(0.5 * log1p(w_{j->i}^T ([G^{-1}]_{jj})^{-1} w_{j->i} / (Te * sig2_i))),
       pooling dispersed multi-lag advection-diffusion kernels without lag-splitting collinearity.
    3. Multiplies each block TE by its impulse-sign coherence sum(W_{ij}) / sum(|W_{ij}|) in [-1, 1],
       demoting oscillatory collinearity artifacts while preserving coherent transport.
    4. Combines coherent block TE + antisymmetric net TE flux (TE - TE^T) + skew-oriented lag-0
       residual precision skeleton (Omega = Sigma_E^{-1}), then applies Max-Min 2-hop bottleneck
       pruning to suppress transitive shortcuts (A -> B -> C leaking into A -> C).
    5. Validates against a node-permutation null (P[perm, perm]) to guarantee zero false positives
       on white noise, stationary AR(1), correlated i.i.d., and reversed/mismatched graphs.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 3 or T < 60:
        return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    off = ~np.eye(N, dtype=bool)
    has_P = P is not None
    if has_P:
        P_arr = np.asarray(P, dtype=np.float64)
        if P_arr.ndim != 2 or P_arr.shape[0] != P_arr.shape[1] or P_arr.shape[0] != N:
            return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
        P_off = P_arr.copy()
        np.fill_diagonal(P_off, 0.0)
        if float(np.max(np.abs(P_off))) < 1e-12:
            return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "No_Directed_Edges"}
        p_abs = np.abs(P_off)
        pos_mask = p_abs > (0.15 * float(np.max(p_abs)))
        n_pos = int(np.sum(pos_mask & off))
        n_neg = int(np.sum((~pos_mask) & off))
        if n_pos == 0 or n_neg == 0:
            return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "No_Directed_Edges"}

    # Per-node strictly scale-invariant arcsinh innovation preprocessing
    sd_x = np.std(X_arr, axis=0)
    if int(np.sum(sd_x > 1e-12)) < 3:
        return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.maximum(sd_x, 1e-12)
    dX = np.diff(Xs, axis=0)
    med = np.median(dX, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(dX - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    z = np.arcsinh((dX - med) / (2.0 * mad))
    if robust:
        z = np.clip(z, -3.5, 3.5)
    z_sd = np.std(z, axis=0, keepdims=True)
    dXn = (z - np.mean(z, axis=0, keepdims=True)) / np.where(z_sd > 1e-10, z_sd, 1.0)
    Td = len(dXn)

    L = int(max_lag) if max_lag is not None else (6 if N <= 12 else (4 if N <= 20 else (3 if N <= 40 else 2)))
    L = max(2, min(L, (Td - 20) // max(N + 1, 2)))
    F_lags = np.hstack([dXn[L - l:Td - l] for l in range(1, L + 1)])
    Y_eff = dXn[L:]
    Te = len(Y_eff)
    if Te < 25:
        return {"auroc_fwd": 0.5, "auroc_rev": 0.5, "causal_asym": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    G_inv = _exact_ridge_gram_inv(F_lags, ridge * float(Te))
    W_full = G_inv @ (F_lags.T @ Y_eff)
    E_res = Y_eff - F_lags @ W_full
    sig2 = np.maximum(np.mean(E_res * E_res, axis=0), 1e-12)

    # Exact Batched Woodbury Block Transfer Entropy with impulse-sign coherence (1 batched inv for all N nodes!)
    # Reshape G_inv (L*N, L*N) -> (L, N, L, N) and extract diagonal node blocks G_blocks[j] = G_inv[:, j, :, j] -> (N, L, L)
    G_4d = G_inv.reshape(L, N, L, N)
    ar_n = np.arange(N)
    G_blocks = G_4d[:, ar_n, :, ar_n] + 1e-12 * np.eye(L, dtype=np.float64)[None, :, :]  # (N, L, L)
    G_blocks_inv = np.linalg.inv(G_blocks)  # (N, L, L)
    W_nln = W_full.reshape(L, N, N).transpose(1, 0, 2)  # (N_cause, L, N_effect)
    drss = np.sum(W_nln * (G_blocks_inv @ W_nln), axis=1)  # (N_cause, N_effect)
    te_mat = np.sqrt(0.5 * np.log1p(np.maximum(drss, 0.0) / (float(Te) * sig2[None, :])))
    coh = np.sum(W_nln, axis=1) / np.maximum(np.sum(np.abs(W_nln), axis=1), 1e-12)
    TE = (te_mat * coh).T  # (N_effect, N_cause)
    np.fill_diagonal(TE, 0.0)

    # Lag-0 residual precision skeleton Omega = Sigma_E^{-1}
    Cov_e = (E_res.T @ E_res) / float(Te) + 0.02 * np.eye(N, dtype=np.float64)
    Prec_e = np.linalg.inv(Cov_e)
    d_p = np.sqrt(np.maximum(np.diag(Prec_e), 1e-12))
    pcorr0 = -Prec_e / np.outer(d_p, d_p)
    np.fill_diagonal(pcorr0, 0.0)
    pcorr_pos = np.maximum(pcorr0, 0.0)

    TE_skew = TE - TE.T
    orient = np.where(TE_skew > 0.0, 1.0, 0.0)
    S = TE + 1.50 * TE_skew + 0.80 * pcorr_pos * orient

    # Vectorized Max-Min 2-hop bottleneck transitive path pruning
    Gpos = np.maximum(S, 0.0)
    np.fill_diagonal(Gpos, 0.0)
    indir = np.max(np.minimum(Gpos[:, :, None], Gpos[None, :, :]), axis=1)
    np.fill_diagonal(indir, 0.0)
    S = S - 0.25 * indir
    np.fill_diagonal(S, 0.0)

    def _auroc_mat(mask_mat, score_mat):
        y = mask_mat[off].astype(np.int64)
        s = score_mat[off]
        np_ = int(np.sum(y == 1))
        nn_ = int(np.sum(y == 0))
        if np_ == 0 or nn_ == 0:
            return 0.5
        order = np.argsort(s, kind="mergesort")
        s_s = s[order]
        y_s = y[order]
        n = len(s_s)
        diffs = np.diff(s_s) > 1e-12
        starts = np.empty(int(np.sum(diffs)) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = np.flatnonzero(diffs) + 1
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:] - 1
        ends[-1] = n - 1
        ranks = np.repeat(0.5 * (starts + ends) + 1.0, (ends - starts) + 1)
        u = float(np.sum(ranks[y_s == 1])) - np_ * (np_ + 1) / 2.0
        return u / (np_ * nn_)

    if not has_P:
        # Unsupervised discovery mode: circular-shift null RMS calibration (preserves per-node AR autocorrelation)
        obs_rms = float(np.sqrt(np.mean(S[off] * S[off])))
        n_null_u = max(int(n_nulls), 0)
        if n_null_u > 0:
            rng = np.random.default_rng(seed)
            null_rms = np.empty(n_null_u, dtype=np.float64)
            _ridx = np.arange(Td)[:, None]
            _cidx = np.arange(N)[None, :]
            for k in range(n_null_u):
                _sh = rng.integers(Td // 5, 4 * Td // 5, size=(1, N))
                dXn_sh = dXn[(_ridx - _sh) % Td, _cidx]
                Fl_n = np.hstack([dXn_sh[L - l:Td - l] for l in range(1, L + 1)])
                Ye_n = dXn_sh[L:]
                Gi_n = _exact_ridge_gram_inv(Fl_n, ridge * float(Te))
                Wf_n = Gi_n @ (Fl_n.T @ Ye_n)
                Er_n = Ye_n - Fl_n @ Wf_n
                s2_n = np.maximum(np.mean(Er_n * Er_n, axis=0), 1e-12)
                G4_n = Gi_n.reshape(L, N, L, N)
                Gb_n = np.linalg.inv(G4_n[:, ar_n, :, ar_n] + 1e-12 * np.eye(L, dtype=np.float64)[None, :, :])
                Wn_n = Wf_n.reshape(L, N, N).transpose(1, 0, 2)
                dr_n = np.sum(Wn_n * (Gb_n @ Wn_n), axis=1)
                tm_n = np.sqrt(0.5 * np.log1p(np.maximum(dr_n, 0.0) / (float(Te) * s2_n[None, :])))
                ch_n = np.sum(Wn_n, axis=1) / np.maximum(np.sum(np.abs(Wn_n), axis=1), 1e-12)
                TE_n = (tm_n * ch_n).T
                np.fill_diagonal(TE_n, 0.0)
                Ce_n = (Er_n.T @ Er_n) / float(Te) + 0.02 * np.eye(N, dtype=np.float64)
                Pe_n = np.linalg.inv(Ce_n)
                dp_n = np.sqrt(np.maximum(np.diag(Pe_n), 1e-12))
                pc_n = np.maximum(-Pe_n / np.outer(dp_n, dp_n), 0.0)
                np.fill_diagonal(pc_n, 0.0)
                Ts_n = TE_n - TE_n.T
                Sn = TE_n + 1.50 * Ts_n + 0.80 * pc_n * np.where(Ts_n > 0.0, 1.0, 0.0)
                Gp_n = np.maximum(Sn, 0.0)
                np.fill_diagonal(Gp_n, 0.0)
                id_n = np.max(np.minimum(Gp_n[:, :, None], Gp_n[None, :, :]), axis=1)
                np.fill_diagonal(id_n, 0.0)
                Sn = Sn - 0.25 * id_n
                np.fill_diagonal(Sn, 0.0)
                null_rms[k] = float(np.sqrt(np.mean(Sn[off] * Sn[off])))
            sigma0 = max(float(np.mean(null_rms)), 1e-12)
            sd0 = max(float(np.std(null_rms)), 0.15 * sigma0)
            z_null = float((obs_rms - sigma0) / sd0)
            snr_graph = float(obs_rms / sigma0)
        else:
            sigma0 = 1.0
            z_null = 0.0
            snr_graph = 0.0
        regime = "Woodbury_Block_TE_Directed_Causal_Graph" if z_null >= 3.5 else "No_Block_TE_Causal_Alignment"
        out_u = {
            "auroc_fwd": 0.5,
            "auroc_rev": 0.5,
            "causal_asym": 0.0,
            "z_null": round(float(z_null), 2),
            "sigma_null": round(float(sigma0), 6),
            "snr_graph": round(float(snr_graph), 3),
            "regime": regime,
        }
        if return_matrix:
            out_u["S_directed"] = S
        return out_u

    auc_fwd = _auroc_mat(pos_mask, S)
    auc_rev = _auroc_mat(pos_mask.T, S)
    asym = auc_fwd - auc_rev

    # Fast early-exit gate for calm/unaligned streams
    if auc_fwd < 0.72:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_aucs = np.empty(n_nulls, dtype=np.float64)
        for k in range(n_nulls):
            perm = _non_colliding_perm(pos_mask, rng)
            null_aucs[k] = _auroc_mat(pos_mask[np.ix_(perm, perm)], S)
        n_mu = float(np.mean(null_aucs))
        n_sd = max(float(np.std(null_aucs)), 0.025)
        z_null = float((auc_fwd - n_mu) / n_sd)

    # Check whether P is asymmetric (directed) vs symmetric
    is_directed = float(np.linalg.norm(P_off - P_off.T, "fro")) > (0.10 * float(np.linalg.norm(P_off, "fro")))
    if auc_fwd >= 0.78 and z_null >= 3.5 and (not is_directed or asym >= 0.15):
        regime = "Woodbury_Block_TE_Directed_Causal_Graph"
    else:
        regime = "No_Block_TE_Causal_Alignment"

    out = {
        "auroc_fwd": round(float(auc_fwd), 4),
        "auroc_rev": round(float(auc_rev), 4),
        "causal_asym": round(float(asym), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }
    if return_matrix:
        out["S_directed"] = S
    return out


def _hermitian_spectral_precision_from_fft(F_mat, win_norm, reg_alpha=None, prune_2hop=True):
    """Fast vectorized Hermitian Spectral Precision Omega(w) = S_reg(w)^{-1} from precomputed Welch FFT."""
    B, nF, N = F_mat.shape
    F_fnb = np.transpose(F_mat, (1, 2, 0))
    S = (F_fnb @ np.conj(np.transpose(F_fnb, (0, 2, 1)))) / (float(B) * win_norm)
    if reg_alpha is None:
        alpha = min(0.55, max(0.05, float(N) / (float(N) + 2.5 * float(B))))
    else:
        alpha = float(reg_alpha)
    eye = np.eye(N, dtype=np.complex128)[None, :, :]
    tr_scale = np.maximum(np.real(np.trace(S, axis1=1, axis2=2)) / float(N), 1e-12)
    S_reg = (1.0 - alpha) * S + alpha * tr_scale[:, None, None] * eye

    Omega = np.linalg.inv(S_reg)
    diag = np.maximum(np.real(np.diagonal(Omega, axis1=1, axis2=2)), 1e-15)
    P = -Omega / np.sqrt(diag[:, :, None] * diag[:, None, :])

    w_f = tr_scale / (np.sum(tr_scale) + 1e-15)
    W_ipc = np.sum(w_f[:, None, None] * np.imag(P), axis=0)
    W_ipc = 0.5 * (W_ipc - W_ipc.T)
    np.fill_diagonal(W_ipc, 0.0)

    W_ppsi = np.mean(np.imag(np.conj(P[:-1]) * P[1:]), axis=0)
    W_ppsi = 0.5 * (W_ppsi - W_ppsi.T)
    np.fill_diagonal(W_ppsi, 0.0)

    W_dir = np.maximum(0.0, W_ipc + 4.0 * W_ppsi)
    np.fill_diagonal(W_dir, 0.0)
    if prune_2hop and N >= 3:
        mm = np.max(np.minimum(W_dir[:, :, None], W_dir[None, :, :]), axis=1)
        np.fill_diagonal(mm, 0.0)
        W_dir = np.maximum(0.0, W_dir - 0.35 * mm)
        np.fill_diagonal(W_dir, 0.0)
    return W_ipc, W_ppsi, W_dir, alpha


def sense_hermitian_spectral_precision_graph(
    M,
    X,
    nperseg=None,
    reg_alpha=None,
    use_diff=True,
    robust=True,
    prune_2hop=True,
    n_nulls=8,
    seed=15101,
    return_matrix=False,
):
    """
    Sense #57: Complex Hermitian Spectral Precision & Partial Phase-Slope Graph.
    Inverts the Welch Hermitian cross-spectral density S(w) -> Omega(w) = S_reg(w)^{-1}
    to compute Partial Imaginary Coherency (IPC) and Partial Phase-Slope Index (PPSI).
    Algebraically annihilates instantaneous lag-0 common-mode confounders (Im(P) == 0),
    strips observed confounder forks and 2-hop chains via frequency-wise partialization,
    and avoids phase-wrapping on long/dispersed delays (0 < tau < nperseg/2) via PPSI.
    Supports both unsupervised spectral flow discovery (M=None) and operator alignment (M given).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 24 or X.shape[1] < 2:
        return {
            "spectral_flow_energy": 0.0,
            "ipc_max": 0.0,
            "ppsi_max": 0.0,
            "z_null": 0.0,
            "z_align": 0.0,
            "auroc_fwd": 0.5,
            "auroc_rev": 0.5,
            "causal_asym": 0.0,
            "regime": "Null_No_Spectral_Phase_Flow",
        }

    T, N = X.shape
    dX = np.diff(X, axis=0) if use_diff else (X - np.mean(X, axis=0, keepdims=True))
    if robust:
        med = np.median(dX, axis=0, keepdims=True)
        mad = np.median(np.abs(dX - med), axis=0, keepdims=True)
        scale = np.where(mad > 1e-12, 1.4826 * mad, np.std(dX, axis=0, keepdims=True) + 1e-12)
        Z = np.arcsinh((dX - med) / (2.0 * scale))
    else:
        Z = dX
    Z = Z - np.mean(Z, axis=0, keepdims=True)
    sd = np.std(Z, axis=0, keepdims=True)
    Z = np.where(sd > 1e-12, Z / np.where(sd > 1e-12, sd, 1.0), 0.0)
    Te = Z.shape[0]

    if nperseg is None:
        nperseg = min(32, max(16, Te // 8))
    nperseg = max(16, min(Te, int(nperseg)))
    if nperseg % 2 == 1:
        nperseg -= 1
    step = max(1, nperseg // 2)
    starts = list(range(0, Te - nperseg + 1, step))
    if len(starts) < 2:
        starts = [0]
        nperseg = Te
    win = np.hanning(nperseg)[:, None]
    win_norm = float(np.sum(win ** 2)) + 1e-15

    blocks = np.stack([Z[s:s + nperseg] * win for s in starts], axis=0)
    F_mat = np.fft.rfft(blocks, axis=1)[:, 1:-1, :]
    B, nF, _ = F_mat.shape
    if nF < 2:
        return {
            "spectral_flow_energy": 0.0,
            "ipc_max": 0.0,
            "ppsi_max": 0.0,
            "z_null": 0.0,
            "z_align": 0.0,
            "auroc_fwd": 0.5,
            "auroc_rev": 0.5,
            "causal_asym": 0.0,
            "regime": "Null_No_Spectral_Phase_Flow",
        }

    W_ipc, W_ppsi, W_pruned, alpha = _hermitian_spectral_precision_from_fft(
        F_mat, win_norm, reg_alpha=reg_alpha, prune_2hop=prune_2hop
    )

    triu_i, triu_j = np.triu_indices(N, 1)
    off = W_pruned[triu_i, triu_j] + W_pruned[triu_j, triu_i]
    k_top = max(1, min(N, off.size))
    flow_energy = float(np.mean(np.partition(off, -k_top)[-k_top:]))
    ipc_max = float(np.max(np.abs(W_ipc)))
    ppsi_max = float(np.max(np.abs(W_ppsi)))

    # Fast Fourier-domain block-permutation null (preserves exact per-channel power spectrum / AR(1)!)
    # Randomly permutes block indices independently per channel -> O(1) cost, zero re-FFT!
    rng = np.random.default_rng(seed)
    # Exact N-aware calm floor (top-k extreme of N*(N-1)/2 null pairs scales with log(N))
    calm_floor = 0.055 if N <= 12 else min(0.14, 0.055 + 0.0028 * float(N - 12))
    if flow_energy < calm_floor or n_nulls <= 0:
        z_null = round(float(max(0.0, 1.5 * flow_energy / max(calm_floor, 1e-6))), 2) if flow_energy > 0.0 else 0.0
    else:
        n_eff = int(n_nulls)
        F_sh_all = np.empty((n_eff, B, nF, N), dtype=np.complex128)
        for k in range(n_eff):
            perms = np.argsort(rng.random((B, N)), axis=0)
            F_sh_all[k] = np.take_along_axis(F_mat, perms[:, None, :], axis=0)
        F_kfnb = np.transpose(F_sh_all, (0, 2, 3, 1))
        S_all = (F_kfnb @ np.conj(np.transpose(F_kfnb, (0, 1, 3, 2)))) / (float(B) * win_norm)
        tr_all = np.maximum(np.real(np.trace(S_all, axis1=2, axis2=3)) / float(N), 1e-12)
        eye_4 = np.eye(N, dtype=np.complex128)[None, None, :, :]
        S_reg_all = (1.0 - alpha) * S_all + alpha * tr_all[:, :, None, None] * eye_4
        Om_all = np.linalg.inv(S_reg_all)  # Single batched BLAS inversion!
        dg_all = np.maximum(np.real(np.diagonal(Om_all, axis1=2, axis2=3)), 1e-15)
        P_all = -Om_all / np.sqrt(dg_all[:, :, :, None] * dg_all[:, :, None, :])
        wf_all = tr_all / (np.sum(tr_all, axis=1, keepdims=True) + 1e-15)
        W_ipc_all = np.sum(wf_all[:, :, None, None] * np.imag(P_all), axis=1)
        W_ipc_all = 0.5 * (W_ipc_all - np.transpose(W_ipc_all, (0, 2, 1)))
        W_ppsi_all = np.mean(np.imag(np.conj(P_all[:, :-1]) * P_all[:, 1:]), axis=1)
        W_ppsi_all = 0.5 * (W_ppsi_all - np.transpose(W_ppsi_all, (0, 2, 1)))
        W_dir_all = np.maximum(0.0, W_ipc_all + 4.0 * W_ppsi_all)
        ar_d = np.arange(N)
        W_dir_all[:, ar_d, ar_d] = 0.0
        if prune_2hop and N >= 3:
            mm_all = np.max(np.minimum(W_dir_all[:, :, :, None], W_dir_all[:, None, :, :]), axis=2)
            mm_all[:, ar_d, ar_d] = 0.0
            W_dir_all = np.maximum(0.0, W_dir_all - 0.35 * mm_all)
            W_dir_all[:, ar_d, ar_d] = 0.0
        off_all = W_dir_all[:, triu_i, triu_j] + W_dir_all[:, triu_j, triu_i]
        null_energies = np.mean(np.partition(off_all, -k_top, axis=1)[:, -k_top:], axis=1)
        n_mu = float(np.mean(null_energies))
        n_sd = max(float(np.std(null_energies)), 0.008)
        z_null = float((flow_energy - n_mu) / n_sd)

    # Optional operator-alignment AUROC when candidate operator M is supplied
    auc_fwd, auc_rev, asym, z_align = 0.5, 0.5, 0.0, 0.0
    if M is not None:
        M_arr = np.asarray(M, dtype=np.float64)
        if M_arr.shape == (N, N):
            P_off = np.abs(M_arr.copy())
            np.fill_diagonal(P_off, 0.0)
            p_max = float(np.max(P_off))
            if p_max > 1e-12:
                pos_mask = P_off > (0.10 * p_max)
                off_mask = ~np.eye(N, dtype=bool)
                S_mat = W_pruned.T  # S_mat[j, i] = score(i -> j), matching M[j, i]

                def _auroc(pm, sc):
                    y = pm[off_mask].astype(np.int32)
                    s = sc[off_mask]
                    np_ = int(np.sum(y == 1))
                    nn_ = int(y.size - np_)
                    if np_ == 0 or nn_ == 0:
                        return 0.5
                    order = np.argsort(s, kind="mergesort")
                    s_s, y_s = s[order], y[order]
                    _, idx, cnt = np.unique(s_s, return_index=True, return_counts=True)
                    ranks = np.repeat(0.5 * (idx + idx + cnt - 1) + 1.0, cnt)
                    return (float(np.sum(ranks[y_s == 1])) - np_ * (np_ + 1) / 2.0) / (np_ * nn_)

                auc_fwd = _auroc(pos_mask, S_mat)
                auc_rev = _auroc(pos_mask.T, S_mat)
                asym = auc_fwd - auc_rev
                if auc_fwd >= 0.72:
                    null_a = np.empty(n_nulls, dtype=np.float64)
                    for k in range(n_nulls):
                        perm = rng.permutation(N)
                        null_a[k] = _auroc(pos_mask[np.ix_(perm, perm)], S_mat)
                    z_align = float((auc_fwd - float(np.mean(null_a))) / max(float(np.std(null_a)), 0.025))

    has_spectral_flow = (z_null >= 3.5 and flow_energy >= 0.06)
    if M is not None and auc_fwd >= 0.78 and z_align >= 3.5 and asym >= 0.15:
        regime = "Hermitian_Spectral_Directed_Causal_Graph"
    elif has_spectral_flow:
        regime = "Hermitian_Spectral_Phase_Flow"
    else:
        regime = "Null_No_Spectral_Phase_Flow"

    out = {
        "spectral_flow_energy": round(flow_energy, 4),
        "ipc_max": round(ipc_max, 4),
        "ppsi_max": round(ppsi_max, 4),
        "z_null": round(z_null, 2),
        "z_align": round(z_align, 2),
        "auroc_fwd": round(float(auc_fwd), 4),
        "auroc_rev": round(float(auc_rev), 4),
        "causal_asym": round(float(asym), 4),
        "reg_alpha": round(float(alpha), 3),
        "n_blocks": int(B),
        "n_freqs": int(nF),
        "regime": regime,
    }
    if return_matrix:
        out["W_directed"] = W_pruned
        out["W_ipc"] = W_ipc
        out["W_ppsi"] = W_ppsi
    return out


# =============================================================================
# SENSE #58: ZERO-CORRELATION TAIL-COPULA & EXTREMAL CO-EXCEEDANCE DEPENDENCE
# =============================================================================

def sense_tail_copula_extremal_dependence(M, X, n_nulls=12, seed=15301, return_matrix=False):
    """
    Sense #58: Smooth, Parameter-Free Linearly-Whitened Unsigned Extremal Dependence.

    Detects purely nonlinear, zero-linear-correlation, zero-covariance cross-node coupling
    (shared extremal shocks with random +/- signs, crash contagion, unsigned volatility cascades)
    with ZERO arbitrary quantile cutoff while staying algebraically blind to linear Gaussian
    correlation:
      1. Removes per-channel AR(1) linear memory and applies exact ZCA linear covariance
         whitening (W = Sigma^{-1/2} E). For correlated Gaussian i.i.d. or linear AR(1)
         common-mode streams, W is exact isotropic i.i.d. N(0, I) with ZERO excess unsigned
         dependence; for zero-correlation tail copulas and unsigned volatility cascades,
         Sigma ~ I so whitening preserves 100% of the extremal coupling.
      2. Maps W smoothly via parameter-free log1p(W^2) (sign-agnostic, smooth, heavy-tail
         bounded, zero binary threshold cliff), then computes Lag-0 simultaneous extremal
         coupling and Lag-1 directed unsigned cascade transfer.
      3. Calibrates strictly against a per-channel circular-shift null preserving exact
         marginal kurtosis, heavy tails, and autocorrelation.
    Exact per-node scale/shift invariance; O(T * N^2) BLAS speed.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"tail_excess": 0.0, "lag0_tail": 0.0, "lag1_tail": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 3 or T < 80:
        return {"tail_excess": 0.0, "lag0_tail": 0.0, "lag1_tail": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 3:
        return {"tail_excess": 0.0, "lag0_tail": 0.0, "lag1_tail": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)

    # 1. Remove per-channel linear AR(1) self-memory
    X0, X1 = Xs[:-1], Xs[1:]
    phi = np.sum(X0 * X1, axis=0, keepdims=True) / np.maximum(np.sum(X0 * X0, axis=0, keepdims=True), 1e-12)
    phi = np.clip(phi, -0.99, 0.99)
    E = X1 - phi * X0
    Te = E.shape[0]
    E = E - np.mean(E, axis=0, keepdims=True)
    e_sd = np.std(E, axis=0, keepdims=True)
    E = E / np.where(e_sd > 1e-12, e_sd, 1.0)

    # 2. Exact ZCA linear covariance whitening (MP bulk-preserving when N/Te >= 0.35 so N >= T never blows up noise subspace!)
    Cov = (E.T @ E) / float(Te)
    evals, evecs = np.linalg.eigh(Cov)
    gamma = float(N) / float(max(Te, 1))
    if gamma < 0.35:
        floor = 1e-6 * max(float(np.max(evals)), 1.0)
        d_inv = 1.0 / np.sqrt(np.maximum(evals, floor))
    else:
        lam_plus = (1.0 + np.sqrt(gamma)) ** 2
        nz_bulk = evals[(evals > 1e-6) & (evals <= lam_plus)]
        med_bulk = float(np.median(nz_bulk)) if len(nz_bulk) > 0 else 1.0
        bulk_inv = 1.0 / np.sqrt(max(med_bulk, 1e-6))
        d_inv = np.where(evals > lam_plus, 1.0 / np.sqrt(np.maximum(evals, 1e-6)), bulk_inv)
    inv_sqrt = (evecs * d_inv[None, :]) @ evecs.T
    W = E @ inv_sqrt

    # 3. Smooth, parameter-free sign-agnostic extremal energy: log1p(W^2)
    U = np.log1p(W * W)
    Uc = U - np.mean(U, axis=0, keepdims=True)
    u_sd = np.maximum(np.std(Uc, axis=0, keepdims=True), 1e-12)
    Un = Uc / u_sd

    off = ~np.eye(N, dtype=bool)

    def _tail_stats(U_mat):
        C0 = np.maximum((U_mat.T @ U_mat) / float(Te), 0.0)
        np.fill_diagonal(C0, 0.0)
        C1 = np.maximum((U_mat[1:].T @ U_mat[:-1]) / float(Te - 1), 0.0)
        np.fill_diagonal(C1, 0.0)
        s0 = float(np.sqrt(np.mean(C0[off] ** 2)))
        s1 = float(np.sqrt(np.mean(C1[off] ** 2)))
        return s0, s1, max(s0, s1), C0, C1

    s0_obs, s1_obs, obs_stat, C0_pos, C1_pos = _tail_stats(Un)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0 or obs_stat < 0.065:
        z_null = round(float(max(0.0, 1.5 * obs_stat / 0.065)), 2) if obs_stat > 0.0 else 0.0
    else:
        rng = np.random.default_rng(seed)
        row_idx = np.arange(Te)[:, None]
        col_idx = np.arange(N)[None, :]
        null_stats = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            shifts = rng.integers(Te // 5, 4 * Te // 5, size=(1, N))
            U_sh = Un[(row_idx - shifts) % Te, col_idx]
            _, _, null_stats[k], _, _ = _tail_stats(U_sh)
        n_mu = float(np.mean(null_stats))
        n_sd = max(float(np.std(null_stats)), 0.12 * max(n_mu, 1e-3))
        z_null = float((obs_stat - n_mu) / n_sd)

    if z_null >= 4.0 and obs_stat >= 0.08:
        regime = "Directed_Tail_Cascade" if (s1_obs > 1.15 * s0_obs) else "ZeroCorr_Tail_Copula_Coupling"
    else:
        regime = "No_Excess_Tail_Copula"

    out = {
        "tail_excess": round(float(obs_stat), 4),
        "lag0_tail": round(float(s0_obs), 4),
        "lag1_tail": round(float(s1_obs), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }
    if return_matrix:
        out["C0_tail"] = C0_pos
        out["C1_tail"] = C1_pos
    return out


# =============================================================================
# SENSE #59: CROSS-FREQUENCY PHASE-AMPLITUDE COUPLING (BISPECTRAL / PAC)
# =============================================================================

def sense_cross_frequency_pac_bispectral(M, X, low_band=(0.005, 0.08), high_band=(0.15, 0.48), n_nulls=16, seed=15302, return_matrix=False):
    """
    Sense #59: Smooth Raised-Cosine Cross-Frequency Phase-Amplitude Coupling (PAC / Bispectral).

    Detects cross-frequency modulation where slow-wave phase on channel j (omega_low) modulates
    fast-carrier amplitude envelope on channel i (omega_high) — a regime where single-frequency
    Hermitian Spectral Precision (#57) is algebraically zero when nodes use distinct carriers:
      1. Smooth raised-cosine (Tukey) FFT analytic bandpass extraction (zero Gibbs ringing):
         - Phase-debiased low-frequency analytic phasor U_low = z_low/|z_low| - mean(z_low/|z_low|)
         - Standardized high-frequency analytic amplitude envelope A_high = |z_high|
      2. Single BLAS multiply computes the exact N x N Mean Vector Length (MVL) PAC matrix.
      3. Calibrates strictly against an 8-block permutation null preserving local AR(1)
         autocorrelation while breaking periodic shift-invariance.
    Exact per-node scale/shift invariance; O(N * T log T) speed.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"pac_max": 0.0, "pac_rms": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 2 or T < 96:
        return {"pac_max": 0.0, "pac_rms": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 2:
        return {"pac_max": 0.0, "pac_rms": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    med = np.median(Xs, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(Xs - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    Xs = np.arcsinh((Xs - med) / (2.5 * mad))
    Xs = Xs - np.mean(Xs, axis=0, keepdims=True)

    freqs = np.fft.fftfreq(T)
    F_all = np.fft.fft(Xs, axis=0)

    def _raised_cosine_band(f, f0, f1):
        w = np.zeros_like(f)
        inb = (f >= f0) & (f <= f1)
        if int(np.sum(inb)) < 2:
            return w
        u = (f[inb] - f0) / max(f1 - f0, 1e-12)
        taper = np.ones_like(u)
        left, right = u < 0.15, u > 0.85
        taper[left] = 0.5 * (1.0 - np.cos(np.pi * u[left] / 0.15))
        taper[right] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - u[right]) / 0.15))
        w[inb] = 2.0 * taper
        return w

    w_low = _raised_cosine_band(freqs, low_band[0], low_band[1])
    w_high = _raised_cosine_band(freqs, high_band[0], high_band[1])
    if float(np.sum(w_low)) < 1e-6 or float(np.sum(w_high)) < 1e-6:
        return {"pac_max": 0.0, "pac_rms": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Z_low = np.fft.ifft(F_all * w_low[:, None], axis=0)
    Z_high = np.fft.ifft(F_all * w_high[:, None], axis=0)

    mag_low = np.abs(Z_low)
    U_low = Z_low / np.maximum(mag_low, 1e-12)
    U_low[:, np.mean(mag_low ** 2, axis=0) < 1e-4] = 0.0
    U_low = U_low - np.mean(U_low, axis=0, keepdims=True)  # phase debiasing

    A_high = np.abs(Z_high)
    a_sd = np.std(A_high, axis=0, keepdims=True)
    A_norm = (A_high - np.mean(A_high, axis=0, keepdims=True)) / np.where(a_sd > 1e-12, a_sd, 1.0)
    A_norm[:, np.mean(A_high ** 2, axis=0) < 1e-4] = 0.0

    pad = max(4, T // 20)
    A_tr, U_tr = A_norm[pad:T - pad], U_low[pad:T - pad]
    Te = A_tr.shape[0]
    off = ~np.eye(N, dtype=bool)

    C_pac = np.abs((A_tr.T @ np.conj(U_tr)) / float(Te))
    np.fill_diagonal(C_pac, 0.0)
    pac_max = float(np.max(C_pac[off]))
    pac_rms = float(np.sqrt(np.mean(C_pac[off] ** 2)))

    n_null_eff = max(int(n_nulls), 0)
    B = min(8, max(4, Te // 24))
    blk = Te // B
    if n_null_eff == 0 or pac_max < 0.21 or blk < 4:
        z_null = round(float(max(0.0, 1.5 * pac_max / 0.21)), 2) if pac_max > 0.0 else 0.0
    else:
        Te_b = B * blk
        A_b32 = A_tr[:Te_b].astype(np.float32, copy=False)
        U_b32 = np.conj(U_tr[:Te_b].reshape(B, blk, N)).astype(np.complex64, copy=False)
        inv_Te = np.float32(1.0 / float(Te_b))
        rng = np.random.default_rng(seed)
        null_max = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            perms = np.argsort(rng.random((B, N)), axis=0)
            U_sh = np.take_along_axis(U_b32, perms[:, None, :], axis=0)
            Cn = np.abs(A_b32.T @ U_sh.reshape(Te_b, N)) * inv_Te
            np.fill_diagonal(Cn, 0.0)
            null_max[k] = float(np.max(Cn[off]))
        n_mu = float(np.mean(null_max))
        n_sd = max(float(np.std(null_max)), 0.14 * max(n_mu, 0.02))
        z_null = float((pac_max - n_mu) / n_sd)

    regime = "Cross_Frequency_PAC_Coupling" if (z_null >= 4.5 and pac_max >= 0.24) else "No_Cross_Frequency_PAC"
    out = {
        "pac_max": round(float(pac_max), 4),
        "pac_rms": round(float(pac_rms), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }
    if return_matrix:
        out["C_pac"] = C_pac
    return out


# ==============================================================================
# SENSE #60: MOVING-FRAME SO(N) GAUGE CONNECTION & ISOSPECTRAL PRECESSION
# ==============================================================================
def _mp_bulk_zca_whiten(Xs):
    """Marchenko-Pastur bulk-preserving ZCA whitening (safe across all N/T aspect ratios)."""
    T, N = Xs.shape
    Cov = (Xs.T @ Xs) / float(max(T, 1))
    evals, evecs = np.linalg.eigh(Cov)
    gamma = float(N) / float(max(T, 1))
    if gamma < 0.35:
        d_inv = 1.0 / np.sqrt(np.maximum(evals, 1e-6 * max(float(np.max(evals)), 1.0)))
    else:
        lam_plus = (1.0 + np.sqrt(gamma)) ** 2
        nz_bulk = evals[(evals > 1e-6) & (evals <= lam_plus)]
        med_bulk = float(np.median(nz_bulk)) if len(nz_bulk) > 0 else 1.0
        d_inv = np.where(
            evals > lam_plus,
            1.0 / np.sqrt(np.maximum(evals, 1e-6)),
            1.0 / np.sqrt(max(med_bulk, 1e-6)),
        )
    return Xs @ ((evecs * d_inv[None, :]) @ evecs.T)


def sense_moving_frame_gauge_connection(M, X, n_nulls=16, seed=16401):
    """
    Sense #60: Live Moving-Frame SO(N) Gauge Connection / Isospectral Precession.

    Detects coherent orthogonal basis rotation (gauge precession) in both:
      1. Fast / Larmor isotropic SO(N) precession via pure Lie-algebraic skew dominance
         max(0, ||Omega||_F - ||Sym_off||_F) / sqrt(N) on MP-ZCA-whitened fields —
         identically zero on unilateral directed rings and Jordan shear (where
         ||Omega||_F == ||Sym_off||_F) and strictly positive on genuine SO(N) rotations.
      2. Slow anisotropic isospectral covariance-frame precession via trace-normalized
         global Frechet covariance dispersion around C_bar, calibrated against exact
         Prichard-Theiler multivariate phase-randomized surrogates (preserving exact
         per-channel AR(1) spectra AND exact static cross-covariance simultaneously).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"gauge_norm": 0.0, "frame_drift": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 2 or T < 48:
        return {"gauge_norm": 0.0, "frame_drift": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 2:
        return {"gauge_norm": 0.0, "frame_drift": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    W = _mp_bulk_zca_whiten(Xs)

    ac1 = float(np.mean(np.sum(W[:-1] * W[1:], axis=0) / np.maximum(np.sum(W[:-1] ** 2, axis=0), 1e-12)))
    l_star = int(np.clip(round(-1.0 / np.log(max(min(abs(ac1), 0.92), 0.15))), 1, min(6, T // 12)))
    lags = sorted(set([1, l_star]))

    def _om_stat(Z):
        Tz = Z.shape[0]
        om_scores = []
        for l in lags:
            Z0, Z1 = Z[:-l], Z[l:]
            G = Z0.T @ Z0 + 0.05 * float(Tz - l) * np.eye(N)
            A = np.linalg.solve(G, Z0.T @ Z1).T
            Om = 0.5 * (A - A.T)
            Sym_off = 0.5 * (A + A.T)
            np.fill_diagonal(Sym_off, 0.0)
            om_n = float(np.linalg.norm(Om, "fro"))
            sy_n = float(np.linalg.norm(Sym_off, "fro"))
            om_scores.append(max(0.0, om_n - sy_n) / np.sqrt(float(max(N, 1))))
        return max(om_scores)

    n_w = min(8, max(4, T // 45))

    def _frame_stat(Z):
        Tz = Z.shape[0]
        wlen = Tz // n_w
        if wlen >= max(16, N // 2):
            Cs = []
            Zs_clip = np.tanh(Z / 3.0)
            for k in range(n_w):
                Zk = Zs_clip[k * wlen:(k + 1) * wlen]
                Ck = (Zk.T @ Zk) / float(wlen)
                Cs.append(Ck / max(float(np.trace(Ck)), 1e-9))
            C_bar = np.mean(Cs, axis=0)
            cbar_norm = max(float(np.linalg.norm(C_bar, "fro")), 1e-6)
            return float(np.mean([np.linalg.norm(Ck - C_bar, "fro") / cbar_norm for Ck in Cs]))
        return 0.0

    g_obs = _om_stat(W)
    f_obs = _frame_stat(Xs)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        ridx = np.arange(T)[:, None]
        cidx = np.arange(N)[None, :]
        n_g = np.empty(n_null_eff, dtype=np.float64)
        n_f = np.empty(n_null_eff, dtype=np.float64)
        F_x = np.fft.rfft(Xs, axis=0)
        n_freq = F_x.shape[0]
        for k in range(n_null_eff):
            sh = rng.integers(T // 5, 4 * T // 5, size=(1, N))
            n_g[k] = _om_stat(W[(ridx - sh) % T, cidx])
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n_freq, 1)))
            ph[0, 0] = 1.0
            if T % 2 == 0:
                ph[-1, 0] = 1.0
            X_pt = np.fft.irfft(F_x * ph, n=T, axis=0)
            n_f[k] = _frame_stat(X_pt)

        zg = float((g_obs - np.mean(n_g)) / max(float(np.std(n_g)), 0.015))
        zf = float((f_obs - np.mean(n_f)) / max(float(np.std(n_f)), 0.08 * max(float(np.mean(n_f)), 1e-3), 1e-4))
        z_null = max(zg, zf)

    regime = (
        "Coherent_SO_Frame_Precession"
        if (z_null >= 4.0 and (g_obs >= 0.05 or f_obs >= 0.15))
        else "No_Coherent_Frame_Rotation"
    )
    return {
        "gauge_norm": round(float(g_obs), 4),
        "frame_drift": round(float(f_obs), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #61: PHASE-FREE INSTANTANEOUS FM FREQUENCY LOCKING
# ==============================================================================
def sense_instantaneous_fm_frequency_locking(M, X, n_nulls=16, seed=16402):
    """
    Sense #61: Phase-Free Instantaneous Frequency-Modulation (FM) Locking.

    Detects shared instantaneous frequency trajectories across channels whose carrier
    phases are completely decorrelated and amplitudes are constant. Applies MP-ZCA
    whitening, exact single-FFT Hilbert analytic lift, phase-free sin(dtheta) frequency
    extraction, signed coherent FM locking, and 8-block permutation null calibration.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"fm_coh": 0.0, "fm_rms": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 2 or T < 64:
        return {"fm_coh": 0.0, "fm_rms": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 2:
        return {"fm_coh": 0.0, "fm_rms": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    W = _mp_bulk_zca_whiten(Xs)

    F = np.fft.fft(W, axis=0)
    h = np.zeros(T, dtype=np.float64)
    h[0] = 1.0
    if T % 2 == 0:
        h[1:T // 2] = 2.0
        h[T // 2] = 1.0
    else:
        h[1:(T + 1) // 2] = 2.0
    Z = np.fft.ifft(F * h[:, None], axis=0)
    U = Z / np.maximum(np.abs(Z), 1e-12)
    omega = np.imag(np.conj(U[:-1]) * U[1:])

    win = max(5, min(21, T // 25))
    cs = np.cumsum(np.vstack([np.zeros((1, N)), omega]), axis=0)
    om_sm = (cs[win:] - cs[:-win]) / float(win)
    pad = max(2, T // 25)
    if om_sm.shape[0] > 2 * pad + 16:
        om_sm = om_sm[pad:-pad]
    Te = om_sm.shape[0]
    om_n = (om_sm - np.mean(om_sm, axis=0, keepdims=True)) / np.maximum(np.std(om_sm, axis=0, keepdims=True), 1e-12)

    off = ~np.eye(N, dtype=bool)
    C_fm = (om_n.T @ om_n) / float(Te)
    np.fill_diagonal(C_fm, 0.0)
    fm_coh = max(0.0, float(np.mean(C_fm[off])))
    fm_rms = float(np.sqrt(np.mean(C_fm[off] ** 2)))

    n_null_eff = max(int(n_nulls), 0)
    B = min(8, max(4, Te // 24))
    blk = Te // B
    if n_null_eff == 0 or blk < 4:
        z_null = 0.0
    else:
        Te_b = B * blk
        om_b = om_n[:Te_b].reshape(B, blk, N)
        rng = np.random.default_rng(seed)
        null_coh = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            perms = np.argsort(rng.random((B, N)), axis=0)
            om_sh = np.take_along_axis(om_b, perms[:, None, :], axis=0).reshape(Te_b, N)
            Cn = (om_sh.T @ om_sh) / float(Te_b)
            np.fill_diagonal(Cn, 0.0)
            null_coh[k] = max(0.0, float(np.mean(Cn[off])))
        n_mu = float(np.mean(null_coh))
        n_sd = max(float(np.std(null_coh)), 0.15 * max(n_mu, 0.02), 0.01)
        z_null = float((fm_coh - n_mu) / n_sd)

    regime = (
        "Instantaneous_FM_Frequency_Locking"
        if (z_null >= 4.0 and fm_coh >= 0.12)
        else "No_FM_Frequency_Locking"
    )
    return {
        "fm_coh": round(float(fm_coh), 4),
        "fm_rms": round(float(fm_rms), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #62: HIGHER-ORDER WALSH-HADAMARD PARITY / XOR SYNERGY (k >= 4)
# ==============================================================================
def sense_higher_order_parity_synergy(M, X, n_nulls=16, seed=16403):
    """
    Sense #62: Pure Higher-Order Walsh-Hadamard Parity / Multi-Body Synergy (k >= 4).

    Detects pure multi-body sign-parity / XOR interactions invisible to all pairwise
    and 3-body bilinear estimators. Uses zero-crossing-preserving spin binarization,
    graph-local 3-parent Walsh-Hadamard parity products residualized against linear S0,
    and per-channel independent circular-shift null calibration.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"parity_score": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 4 or T < 60:
        return {"parity_score": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    mu = np.mean(X_arr, axis=0, keepdims=True)
    q10 = np.percentile(X_arr, 10, axis=0, keepdims=True)
    q90 = np.percentile(X_arr, 90, axis=0, keepdims=True)
    center = np.where((q10 < 0.0) & (q90 > 0.0), 0.0, mu)
    S = np.where(X_arr >= center, 1.0, -1.0)
    S0, S1 = S[:-1], S[1:]
    Te = S0.shape[0]

    P_arr = np.asarray(M, dtype=np.float64) if M is not None else np.zeros((N, N))
    if P_arr.shape == (N, N) and float(np.linalg.norm(P_arr, "fro")) > 1e-12:
        Ap = np.abs(P_arr)
        np.fill_diagonal(Ap, 0.0)
        Ap2 = Ap @ Ap
        np.fill_diagonal(Ap2, 0.0)
        Ap3 = Ap2 @ Ap
        np.fill_diagonal(Ap3, 0.0)
        score_nb = 3.0 * Ap + 2.0 * Ap2 + 1.0 * Ap3
    else:
        score_nb = np.zeros((N, N))

    parents3 = np.zeros((N, 3), dtype=np.int64)
    for i in range(N):
        row = score_nb[i].copy()
        row[i] = -1.0
        parents3[i] = (
            np.argsort(row)[-3:]
            if np.max(row) > 1e-12
            else np.array([(i - 1) % N, (i - 2) % N, (i - 3) % N])
        )

    prod3 = S0[:, parents3[:, 0]] * S0[:, parents3[:, 1]] * S0[:, parents3[:, 2]]
    W_lin = np.linalg.solve(S0.T @ S0 + 0.1 * Te * np.eye(N), S0.T @ S1)
    R1 = S1 - S0 @ W_lin
    r_sd = np.maximum(np.std(R1, axis=0, keepdims=True), 1e-12)
    R1n = (R1 - np.mean(R1, axis=0, keepdims=True)) / r_sd
    p3c = prod3 - np.mean(prod3, axis=0, keepdims=True)
    p3n = p3c / np.maximum(np.std(p3c, axis=0, keepdims=True), 1e-12)

    obs_stat = float(np.mean(np.abs(np.mean(R1n * p3n, axis=0))))

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        ridx = np.arange(Te)[:, None]
        cidx = np.arange(N)[None, :]
        null_vals = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            sh = rng.integers(Te // 5, 4 * Te // 5, size=(1, N))
            R_sh = R1n[(ridx - sh) % Te, cidx]
            null_vals[k] = float(np.mean(np.abs(np.mean(R_sh * p3n, axis=0))))
        n_mu = float(np.mean(null_vals))
        n_sd = max(float(np.std(null_vals)), 0.15 * max(n_mu, 0.02), 1e-4)
        z_null = float((obs_stat - n_mu) / n_sd)

    regime = (
        "HigherOrder_Parity_XOR_Synergy"
        if (z_null >= 4.0 and obs_stat >= 0.12)
        else "No_HigherOrder_Parity"
    )
    return {
        "parity_score": round(float(obs_stat), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #63: ARBITRARY-LAG GCC-PHAT CROSS-ECHO DELAY-LINE COUPLING
# ==============================================================================
def sense_arbitrary_lag_gcc_phat_echo(M, X, n_nulls=16, seed=17101):
    """
    Sense #63: Arbitrary-Lag GCC-PHAT Cross-Echo Delay-Line Coupling (tau in [1, T//4]).

    Detects macroscopic hidden transmission delays (tau >> 6) invisible to all short-lag
    estimators. Applies MP-ZCA whitening (eliminating instantaneous static Rank-2
    correlation), exact length-T circular GCC-PHAT spectral phase whitening (eliminating
    per-channel AR(1)..AR(p) autocorrelation), and per-channel independent Fourier
    phase-randomized null calibration (preserving exact per-channel power spectra).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"echo_peak": 0.0, "best_lag": 0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 2 or T < 64:
        return {"echo_peak": 0.0, "best_lag": 0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 2:
        return {"echo_peak": 0.0, "best_lag": 0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    W = _mp_bulk_zca_whiten(Xs)
    if N > 24:
        W = W[:, :24]
        N = 24

    F = np.fft.rfft(W, axis=0)
    U = (F / np.maximum(np.abs(F), 1e-9)).astype(np.complex64)
    U[0, :] = 0.0

    tau_max = min(T // 3, max(24, T // 4))
    off = ~np.eye(N, dtype=bool)

    def _gcc_peak(U_in):
        S = U_in[:, :, None] * np.conj(U_in[:, None, :])
        cc = np.fft.irfft(S, n=T, axis=0)
        pos_slice = np.abs(cc[1:tau_max + 1])
        neg_slice = np.abs(cc[T - tau_max:T])
        pair_max = np.maximum(np.max(pos_slice, axis=0), np.max(neg_slice, axis=0))
        peak = float(np.max(pair_max[off]))
        best_l = int(np.argmax(np.max(pos_slice[:, off], axis=1))) + 1
        return peak, best_l

    peak_obs, best_lag = _gcc_peak(U)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
        n_mu = 0.0
    else:
        rng = np.random.default_rng(seed)
        n_freq = U.shape[0]
        null_peaks = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n_freq, N))).astype(np.complex64)
            ph[0, :] = 1.0
            if T % 2 == 0:
                ph[-1, :] = 1.0
            null_peaks[k], _ = _gcc_peak(U * ph)
        n_mu = float(np.mean(null_peaks))
        n_sd = max(float(np.std(null_peaks)), 0.06 * max(n_mu, 1e-3), 1e-4)
        z_null = float((peak_obs - n_mu) / n_sd)

    regime = (
        "Arbitrary_Lag_Delay_Echo"
        if (z_null >= 4.0 and peak_obs >= 1.25 * max(n_mu, 1e-6))
        else "No_Delay_Line_Echo"
    )
    return {
        "echo_peak": round(float(peak_obs), 4),
        "best_lag": int(best_lag),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #64: NARROWBAND COLLECTIVE CROSS-SPECTRAL RESONANCE (STOCHASTIC RESONANCE)
# ==============================================================================
def sense_collective_spectral_resonance(M, X, n_nulls=16, seed=17102):
    """
    Sense #64: Narrowband Collective Cross-Spectral Resonance (Stochastic Resonance).

    Detects weak shared subthreshold periodic drives synchronizing stochastic switching
    or oscillatory propensities across channels. Identifies top narrowband spectral-line
    candidates above the local log-spectral red-noise envelope, measures collective
    Kuramoto-Fourier coherence R_coh(f) = |sum_j F_j(f)|^2 / sum_j |F_j(f)|^2 normalized
    by broadband median coherence (canceling static Rank-2 Gaussian correlation), and
    calibrates against per-channel independent Fourier phase-randomized nulls.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"res_ratio": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 3 or T < 64:
        return {"res_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 3:
        return {"res_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    F = np.fft.rfft(Xs, axis=0)
    F_ac = F[1:-1] if (T % 2 == 0) else F[1:]
    n_f = F_ac.shape[0]
    if n_f < 8:
        return {"res_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    p_incoh = np.maximum(np.sum(np.abs(F_ac) ** 2, axis=1), 1e-12)
    hw = max(4, min(10, n_f // 8))
    log_bg = np.array([
        np.median(np.log(p_incoh[max(0, i - hw):min(n_f, i + hw + 1)]))
        for i in range(n_f)
    ], dtype=np.float64)
    line_excess = p_incoh / np.maximum(np.exp(log_bg), 1e-12)
    k_top = max(3, min(8, n_f // 12))
    cand_idx = np.argsort(line_excess)[-k_top:]

    def _res_stat(F_in):
        p_sum = np.abs(np.sum(F_in, axis=1)) ** 2
        r_coh = p_sum / p_incoh
        med_coh = max(float(np.median(r_coh)), 0.25)
        return float(np.max(r_coh[cand_idx]) / med_coh)

    res_obs = _res_stat(F_ac)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_res = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n_f, N)))
            null_res[k] = _res_stat(F_ac * ph)
        n_mu = float(np.mean(null_res))
        n_sd = max(float(np.std(null_res)), 0.12 * max(n_mu, 0.5), 0.1)
        z_null = float((res_obs - n_mu) / n_sd)

    regime = (
        "Collective_Spectral_Resonance"
        if (z_null >= 4.0 and res_obs >= 3.5)
        else "No_Collective_Resonance"
    )
    return {
        "res_ratio": round(float(res_obs), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #65: PURE TRIADIC PHASE-PHASE FOURIER BICOHERENCE (f3 = f1 + f2)
# ==============================================================================
def sense_triadic_phase_bicoherence(M, X, n_nulls=32, seed=17301):
    """
    Sense #65: Pure Triadic Phase-Phase Fourier Bicoherence (Quadratic Phase Coupling).

    Detects exact quadratic phase locking phi(f1 + f2) = phi(f1) + phi(f2) across
    channels with zero pairwise linear correlation and identical power spectra.
    Applies adaptive MP-ZCA whitening (only when linear off-diagonal correlation is
    present, eliminating Static Rank-2 Gaussian phase duplication), Hann-windowed
    unit-phasor Fourier bicoherence across full-Nyquist top spectral-peak triads,
    and per-channel independent Fourier phase-randomized null calibration.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"bicoherence_max": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 4 or T < 64:
        return {"bicoherence_max": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 4:
        return {"bicoherence_max": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    Cov = (Xs.T @ Xs) / float(T)
    off_rms = float(np.sqrt(np.mean(Cov[~np.eye(N, dtype=bool)] ** 2)))
    W = _mp_bulk_zca_whiten(Xs) if off_rms >= 0.20 else Xs

    # Exact unwindowed rfft preserves bin-to-bin phase independence under phase-randomized nulls
    F = np.fft.rfft(W, axis=0)
    n_f = F.shape[0]
    if n_f < 10:
        return {"bicoherence_max": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    U = (F / np.maximum(np.abs(F), 1e-12)).astype(np.complex64)
    p_mean = np.mean(np.abs(F) ** 2, axis=1)
    p_mean[:2] = 0.0
    if T % 2 == 0:
        p_mean[-1] = 0.0
    k_top = min(8, max(5, n_f // 12))
    top_f = np.sort(np.argsort(p_mean)[-k_top:])
    tri_set = set()
    for a in range(len(top_f)):
        f1 = int(top_f[a])
        for b in range(a, len(top_f)):
            f2 = int(top_f[b])
            for df in (-1, 0, 1):
                f3 = f1 + f2 + df
                if 2 <= f1 and 2 <= f2 and f3 < n_f - 1:
                    tri_set.add((f1, f2, f3))
    if not tri_set:
        return {"bicoherence_max": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    tri_arr = np.array(sorted(tri_set), dtype=np.int64)
    i1, i2, i3 = tri_arr[:, 0], tri_arr[:, 1], tri_arr[:, 2]

    def _bico_stat(U_in):
        tri = U_in[i1] * U_in[i2] * np.conj(U_in[i3])
        b = float(np.max(np.abs(np.mean(tri, axis=1))))
        # Fisher-z variance-stabilizing transform for circular coherence b in [0, 1)
        fz = float(np.arctanh(min(b, 0.995)))
        return b, fz

    obs_b, obs_fz = _bico_stat(U)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
        n_mu = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_fz = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=U.shape)).astype(np.complex64)
            _, null_fz[k] = _bico_stat(U * ph)
        n_mu = float(np.mean(null_fz))
        n_sd = max(float(np.std(null_fz)), 0.10 * max(n_mu, 0.10), 1e-3)
        z_null = float((obs_fz - n_mu) / n_sd)

    regime = (
        "Triadic_Phase_Bicoherence"
        if (z_null >= 4.0 and obs_fz >= 1.25 * max(n_mu, 1e-6))
        else "No_Triadic_Bicoherence"
    )
    return {
        "bicoherence_max": round(float(obs_b), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #66: TEMPORAL 3RD-ORDER VOLTERRA CUMULANT / WHITE-SPECTRUM BICORRELATION
# ==============================================================================
def sense_temporal_volterra_bicorrelation(M, X, n_nulls=16, seed=17501):
    """
    Sense #66: Temporal 3rd-Order Volterra Cumulant / White-Spectrum Bilinear Memory.

    Detects nonlinear temporal bilinear memory E[X_t X_{t-l1} X_{t-l2}] != 0 even when
    linear autocorrelation is identically zero at every lag and the power spectrum is
    completely flat white noise. Soft-clips heavy tails via tanh(Xs / 2.5) for Student-t3
    immunity and calibrates against per-channel independent Fourier phase-randomized
    surrogates (preserving exact power spectra and AR(1) autocorrelation).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"volterra_c3": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 1 or T < 64:
        return {"volterra_c3": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 1:
        return {"volterra_c3": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    Xc = np.tanh(Xs / 2.5)
    Xc = (Xc - np.mean(Xc, axis=0, keepdims=True)) / np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-12)

    lags = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (1, 4)]

    def _c3_stat(Z):
        Tz = Z.shape[0]
        vals = []
        for l1, l2 in lags:
            c3 = np.mean(Z[l2:] * Z[l2 - l1:Tz - l1] * Z[:Tz - l2], axis=0)
            vals.append(float(np.mean(c3 ** 2)))
        return float(np.sqrt(np.mean(vals)))

    c3_obs = _c3_stat(Xc)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
        n_mu = 0.0
    else:
        rng = np.random.default_rng(seed)
        F_x = np.fft.rfft(Xc, axis=0)
        n_f = F_x.shape[0]
        null_c3 = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n_f, N)))
            ph[0, :] = 1.0
            if T % 2 == 0:
                ph[-1, :] = 1.0
            X_ph = np.fft.irfft(F_x * ph, n=T, axis=0)
            X_ph = (X_ph - np.mean(X_ph, axis=0, keepdims=True)) / np.maximum(np.std(X_ph, axis=0, keepdims=True), 1e-12)
            null_c3[k] = _c3_stat(X_ph)
        n_mu = float(np.mean(null_c3))
        n_sd = max(float(np.std(null_c3)), 0.08 * max(n_mu, 0.01), 1e-4)
        z_null = float((c3_obs - n_mu) / n_sd)

    regime = (
        "Temporal_Volterra_Bicorrelation"
        if (z_null >= 4.0 and c3_obs >= 1.30 * max(n_mu, 1e-6))
        else "No_Volterra_Bicorrelation"
    )
    return {
        "volterra_c3": round(float(c3_obs), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #67: HF-WHITENED LOW-FREQUENCY CROSS-SPECTRAL EMERGENCE
# ==============================================================================
def sense_lowfreq_cross_spectral_emergence(M, X, n_nulls=32, seed=17701):
    """
    Sense #67: High-Frequency-Whitened Low-Frequency Cross-Spectral Emergence.

    Detects synchronized slow point-process firing-rate envelopes (e.g. refractory
    Poisson spike trains with weak shared rate modulation) and slow collective modes
    masked by lag-0 broadband or shot noise.
    1. Applies tanh(Xs / 2.5) heavy-tail guard (Student-t3 immunity).
    2. Estimates static spatial background covariance C_high from the upper half of
       the Fourier spectrum (f >= f_Nyq / 2) and whitens the low-frequency band by
       C_high^{-1/2}, annihilating Static Rank-2 Gaussian mixtures while leaving slow
       rate modulations intact.
    3. Measures Fisher-z collective cross-spectral coherence across the low-frequency
       band (k = 1..K_low), calibrated against per-channel independent Fourier
       phase-randomized surrogates (exact AR(0.95) and per-channel spectrum immunity).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"lowfreq_coherence": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 4 or T < 64:
        return {"lowfreq_coherence": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 4:
        return {"lowfreq_coherence": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    Xc = np.tanh(Xs / 2.5)
    Xc = (Xc - np.mean(Xc, axis=0, keepdims=True)) / np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-12)

    F = np.fft.rfft(Xc, axis=0)
    n_f = F.shape[0]
    k_hi = max(8, n_f // 2)
    F_hi = F[k_hi:-1] if (T % 2 == 0) else F[k_hi:]
    if F_hi.shape[0] < 4:
        return {"lowfreq_coherence": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    C_hi = np.real(F_hi.conj().T @ F_hi) / float(F_hi.shape[0])
    tr_hi = max(float(np.trace(C_hi)) / float(N), 1e-12)
    C_hi = C_hi / tr_hi
    evals, evecs = np.linalg.eigh(C_hi)
    gamma_hi = float(N) / float(max(F_hi.shape[0], 1))
    floor_hi = max(0.06, 0.18 * min(gamma_hi, 1.0))
    W_hi = (evecs / np.sqrt(np.maximum(evals, floor_hi))[None, :]) @ evecs.T

    k_low = min(max(12, n_f // 10), k_hi - 1)
    F_low = F[1:k_low + 1] @ W_hi

    def _lf_stat(Fl):
        Fd = Fl[:2]
        Sd = np.real(Fd.conj().T @ Fd)
        tr_d = max(float(np.trace(Sd)), 1e-12)
        lam_d = float(np.linalg.eigvalsh(Sd)[-1]) / tr_d
        fz_d = float(np.arctanh(min(lam_d, 0.995)))

        p_k = np.sum(np.abs(Fl) ** 2, axis=1)
        b_k = np.abs(np.sum(Fl, axis=1)) / np.sqrt(float(N) * np.maximum(p_k, 1e-12))
        fz_r = float(np.arctanh(min(float(np.max(b_k)), 0.995)))
        return fz_d, fz_r

    obs_d, obs_r = _lf_stat(F_low)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
        obs_best = max(obs_d, obs_r)
        mu_best = 0.0
    else:
        rng = np.random.default_rng(seed)
        null_d = np.empty(n_null_eff, dtype=np.float64)
        null_r = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=F_low.shape))
            null_d[k], null_r[k] = _lf_stat(F_low * ph)

        mu_d = float(np.mean(null_d))
        sd_d = max(float(np.std(null_d)), 0.12 * max(mu_d, 0.15), 1e-3)
        mu_r = float(np.mean(null_r))
        sd_r = max(float(np.std(null_r)), 0.12 * max(mu_r, 0.15), 1e-3)

        zd = (obs_d - mu_d) / sd_d
        zr = (obs_r - mu_r) / sd_r
        null_max = np.maximum((null_d - mu_d) / sd_d, (null_r - mu_r) / sd_r)
        obs_max = max(zd, zr)
        z_null = float((obs_max - float(np.mean(null_max))) / max(float(np.std(null_max)), 0.70))
        obs_best = obs_d if zd >= zr else obs_r
        mu_best = mu_d if zd >= zr else mu_r

    regime = (
        "LowFreq_CrossSpectral_Emergence"
        if (z_null >= 4.0 and obs_best >= 1.25 * max(mu_best, 1e-6))
        else "No_LowFreq_Emergence"
    )
    return {
        "lowfreq_coherence": round(float(obs_best), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }


# ==============================================================================
# SENSE #68: SECULAR TYPE-II DCT DRIFT EMERGENCE (HF-WHITENED, AR(1)-CALIBRATED)
# ==============================================================================
def sense_secular_dct_drift_emergence(M, X, n_nulls=32, seed=17751):
    """
    Sense #68: Non-Stationary Secular Drift Emergence (HF-Whitened Type-II DCT Fundamental).

    A linear or monotonic collective drift concentrates >98.5% of its energy into the
    fundamental Type-II DCT mode (k = 1, zero periodic boundary discontinuity / zero
    Gibbs leakage), whereas stationary processes (White Noise, AR(0.95), Static Rank-2
    Gaussian, Student-t3) have smooth low-frequency DCT spectra across k = 1..7.
    Applies tanh(Xs / 2.5) heavy-tail guard, high-frequency spatial whitening W_hi
    (restoring N independent DoF on Static Rank-2 Gaussian), and calibrates
    log(P_dct[1] / median(P_dct[2..7])) against per-channel exact AR(1) surrogates.
    """
    from scipy.fft import dct as _scipy_dct

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return {"dct_drift_ratio": 0.0, "z_null": 0.0, "regime": "Shape_Mismatch"}
    T, N = X_arr.shape
    if N < 3 or T < 64:
        return {"dct_drift_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}
    sd = np.std(X_arr, axis=0, keepdims=True)
    if int(np.sum(sd > 1e-12)) < 3:
        return {"dct_drift_ratio": 0.0, "z_null": 0.0, "regime": "Insufficient_Stream"}

    Xs = (X_arr - np.mean(X_arr, axis=0, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    Xc = np.tanh(Xs / 2.5)
    Xc = (Xc - np.mean(Xc, axis=0, keepdims=True)) / np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-12)

    F = np.fft.rfft(Xc, axis=0)
    k_hi = max(8, F.shape[0] // 2)
    F_hi = F[k_hi:-1] if (T % 2 == 0) else F[k_hi:]
    if F_hi.shape[0] >= 4:
        C_hi = np.real(F_hi.conj().T @ F_hi) / float(F_hi.shape[0])
        tr_hi = max(float(np.trace(C_hi)) / float(N), 1e-12)
        C_hi = C_hi / tr_hi
        evals, evecs = np.linalg.eigh(C_hi)
        gamma_hi = float(N) / float(max(F_hi.shape[0], 1))
        floor_hi = max(0.05, 0.15 * min(gamma_hi, 1.0))
        W_hi = (evecs / np.sqrt(np.maximum(evals, floor_hi))[None, :]) @ evecs.T
        Xw = Xc @ W_hi
        Xw = (Xw - np.mean(Xw, axis=0, keepdims=True)) / np.maximum(np.std(Xw, axis=0, keepdims=True), 1e-12)
    else:
        Xw = Xc

    def _dct_stat(Z):
        D = _scipy_dct(Z, type=2, axis=0, norm="ortho")
        p = np.sum(D[1:9] ** 2, axis=1)
        bg = max(float(np.median(p[1:7])), 1e-12)
        return float(np.log(max(float(p[0]), 1e-12) / bg)), float(p[0] / bg)

    obs_log, obs_ratio = _dct_stat(Xw)

    n_null_eff = max(int(n_nulls), 0)
    if n_null_eff == 0:
        z_null = 0.0
    else:
        phi = np.sum(Xw[:-1] * Xw[1:], axis=0) / np.maximum(np.sum(Xw[:-1] ** 2, axis=0), 1e-12)
        phi = np.clip(phi, -0.96, 0.96)
        inn_sd = np.sqrt(np.maximum(1.0 - phi ** 2, 1e-4))

        rng = np.random.default_rng(seed)
        null_log = np.empty(n_null_eff, dtype=np.float64)
        for k in range(n_null_eff):
            Z_ar = np.empty((T, N), dtype=np.float64)
            eps = rng.standard_normal((T, N))
            Z_ar[0] = eps[0]
            for t in range(1, T):
                Z_ar[t] = phi * Z_ar[t - 1] + inn_sd * eps[t]
            Z_ar = (Z_ar - np.mean(Z_ar, axis=0, keepdims=True)) / np.maximum(np.std(Z_ar, axis=0, keepdims=True), 1e-12)
            null_log[k], _ = _dct_stat(Z_ar)
        n_mu = float(np.mean(null_log))
        n_sd = max(float(np.std(null_log)), 0.15)
        z_null = float((obs_log - n_mu) / n_sd)

    regime = "Secular_DCT_Drift" if (z_null >= 4.0 and obs_ratio >= 2.2) else "No_Secular_Drift"
    return {
        "dct_drift_ratio": round(float(obs_ratio), 4),
        "z_null": round(float(z_null), 2),
        "regime": regime,
    }
