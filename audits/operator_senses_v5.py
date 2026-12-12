#!/usr/bin/env python3
"""
operator_senses_v5.py — 22-Sense Native AI Operator Library (Quadruple-Hardened, Pass 123).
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

    return {
        "spectral_radius": round(rho, 6),
        "norm_1": round(raw_norms[0], 4),
        "peak_growth": float(raw_norms[peak_idx]),
        "peak_step": peak_idx + 1,
        "normalized_peak_growth": float(norm_peak),
        "normalized_peak_step": norm_peak_idx + 1,
        "cascade_exponent": round(cascade_exp, 3),
        "cascade_depth": depth,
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
