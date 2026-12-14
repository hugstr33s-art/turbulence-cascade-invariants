#!/usr/bin/env python3
"""
operator_senses_v2.py — Upgraded 12-Sense Native AI Operator Library (Passes 91–108).
Extends operator_senses_v1 with:
  - Sense #7 (Upgraded): Schur Gram Anatomy (D D^H, T T^H, Traceless Cross D T^H + T D^H)
  - Sense #10: Scale-Flow / RG-Derivative Sense (dO / dL linear trend & monotonicity)
  - Sense #11: Directional / Non-Reciprocal Asymmetry (+g vs -g, Forward vs Backward)
  - Sense #12: Live Cross-Domain Metric Atlas (standardized log-embedding, SVD, nearest cross-domain twins)

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import numpy as np
from scipy.linalg import eig, schur
from scipy.ndimage import label as nd_label


def sense_petermann_and_angle(H0, Hr, Hi, g):
    e0, v0 = np.linalg.eigh(H0)
    er = np.linalg.eigvalsh(Hr)
    ei, vl, vr = eig(Hi, left=True, right=True)
    idx_i = np.argsort(np.real(ei))
    ei_s = ei[idx_i]
    d_re = np.sqrt(np.mean(np.abs(er - e0) ** 2))
    d_im = np.sqrt(np.mean(np.abs(ei_s - e0) ** 2))
    phi = float(np.degrees(np.arctan2(d_im, max(d_re, 1e-15))))

    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K = 1.0 / (ov ** 2)
    N = H0.shape[0]
    n_ipr = float(N * np.median(np.sum(np.abs(v0) ** 4, axis=0)))
    return {
        "phi_deg": phi, "dphi_deg": phi - 45.0,
        "K_med": float(np.median(K)), "K_p90": float(np.percentile(K, 90)),
        "chi_K_p90": float((float(np.percentile(K, 90)) - 1.0) / max(g ** 2, 1e-12)),
        "N_IPR": n_ipr,
    }


def sense_pseudospectra(Hi, eps_frac=0.05, n_sample=14):
    evals = np.linalg.eigvals(Hi)
    evals = evals[np.argsort(np.real(evals))]
    N = len(evals)
    spread = max(float(np.real(evals[-1] - evals[0])), 1e-6)
    eps = eps_frac * spread / max(np.sqrt(N), 1.0)
    sample_idx = np.linspace(N // 5, 4 * N // 5, min(n_sample, max(1, N // 2)), dtype=int)
    I = np.eye(N, dtype=np.complex128)
    amps = [float(eps / max(np.linalg.svd((evals[k] + 1j * eps) * I - Hi, compute_uv=False)[-1], 1e-12))
            for k in sample_idx]
    return {"A_med": float(np.median(amps)), "A_max": float(np.max(amps))}


def sense_schur_gram_anatomy(M):
    """Upgraded Sense #7: Exact Schur Gram split M M^H = U (D D^H + T T^H + Cross) U^H."""
    R_sc, _ = schur(M, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    G_tot = R_sc @ R_sc.conj().T
    G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
    t2_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / max(np.sum(np.abs(R_sc) ** 2), 1e-12))
    cr_g = float(np.linalg.norm(G_CR, 'fro') / max(np.linalg.norm(G_tot, 'fro'), 1e-12))
    return {"T2_pct": t2_pct, "Cross_G": cr_g}


def sense_general_nonhermitian_profile(M):
    """Full 5-axis atlas profile for ANY general N x N non-Hermitian matrix M (no H0 needed)."""
    sc = sense_schur_gram_anatomy(M)
    w, vl, vr = eig(M, left=True, right=True)
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K = 1.0 / (ov ** 2)
    N = M.shape[0]
    n_ipr = float(N * np.median(np.sum(np.abs(vr_n) ** 4, axis=0)))
    ps = sense_pseudospectra(M, eps_frac=0.05, n_sample=14)
    return {
        "T2_pct": sc["T2_pct"], "Cross_G": sc["Cross_G"],
        "K_p90": float(np.percentile(K, 90)), "A_max": ps["A_max"], "N_IPR": n_ipr,
    }


def sense_scale_flow(scales, values):
    """Sense #10: Scale-Flow / RG-Derivative dO / d(scale), monotonic sign check, and R^2."""
    x = np.asarray(scales, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    diffs = np.diff(y)
    monotonic = bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
    return {"slope": float(slope), "r2": float(r2), "monotonic": monotonic}


def sense_directional_asymmetry(M_pos, M_neg):
    """Sense #11: Directional / Non-Reciprocal Asymmetry between +g and -g operators."""
    p_pos = sense_general_nonhermitian_profile(M_pos)
    p_neg = sense_general_nonhermitian_profile(M_neg)
    asym_K = abs(p_pos["K_p90"] - p_neg["K_p90"]) / max(0.5 * (p_pos["K_p90"] + p_neg["K_p90"]), 1e-12)
    asym_T = abs(p_pos["T2_pct"] - p_neg["T2_pct"]) / max(0.5 * (p_pos["T2_pct"] + p_neg["T2_pct"]), 1e-12)
    # Spectral imaginary-part skewness of M_pos
    im_e = np.imag(np.linalg.eigvals(M_pos))
    im_rms = float(np.sqrt(np.mean(im_e ** 2)))
    return {"asym_K": float(asym_K), "asym_T2": float(asym_T), "imag_rms": im_rms}


def sense_metric_atlas(entries, cols=("T2_pct", "Cross_G", "K_p90", "A_max", "N_IPR")):
    """Sense #12: Live Cross-Domain Metric Atlas — standardized log-embedding, SVD, mutual twins."""
    M = np.array([[np.log1p(max(e[c], 0.0)) for c in cols] for e in entries], dtype=np.float64)
    M_std = (M - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-12)
    sv = np.linalg.svd(M_std, compute_uv=False)
    ve = (sv ** 2) / np.sum(sv ** 2)
    eff_dim = float((np.sum(ve) ** 2) / np.sum(ve ** 2))

    neighbors = {}
    for i, e in enumerate(entries):
        dom_i = e["name"].split("_")[0]
        best_d, best_n = 1e9, ""
        for j, e2 in enumerate(entries):
            if e2["name"].split("_")[0] == dom_i:
                continue
            d_ij = float(np.linalg.norm(M_std[i] - M_std[j]))
            if d_ij < best_d:
                best_d, best_n = d_ij, e2["name"]
        neighbors[e["name"]] = {"neighbor": best_n, "dist": round(best_d, 3)}
    return {"explained_variance": ve.tolist(), "effective_dim": eff_dim, "nearest_cross_domain": neighbors}
