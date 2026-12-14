#!/usr/bin/env python3
"""
operator_senses_v4.py — 18-Sense Native AI Operator Library (Triple-Hardened, Pass 119).
Upgrades operator_senses_v3 (Senses #1-#16, Passes 115-117) with structural lessons from
Domain #8 (Passes 118-118C: Geometric Reasoning, Grokking & Catastrophic Forgetting):

  Core Senses (#1-#16, Triple-Hardened):
    #1  Complex Mobility Angle (dPhi = Phi - 45 deg, Cauchy-Riemann baseline)
    #2  Biorthogonal Petermann Rigidity (K_med, K_p90, K_p90_active dead-mode guard, EP guard)
    #3  Pseudospectral Amplification (shift-invariant traceless 2D complex diameter, orthogonal probe)
    #4  Heat-Kernel Effective Dimension (scale-invariant diffusive-window median d_eff)
    #5  Volume-Matched Quantile Filtration Helper
    #6  Non-Abelian Wilczek-Zee Berry Holonomy (F_NA + min_link_sv band-crossing guard)
    #7  Exact Schur & Canonical Cartesian Gram Anatomy (T2_pct, Cross_G, Comm_G)
    #8  Exact Lie-Algebra Log & Scale-Free Commutator (F_log = -i logm(P))
    #9  SVD Effective Dimensionality (standalone sense_svd_effective_rank with zero-collapse guard)
    #10 Scale-Flow / RG Derivative (slope, R^2, monotonicity)
    #11 Directional / Adjoint-Consistency Asymmetry (adjoint_residual guard -> prevents Falsification #9)
    #12 Live Cross-Domain Metric Atlas (robust median/IQR log-embedding, canonical Comm_G default)
    #13 Isolated-Mode Edge & Real-Axis Detachment Sense (assortative & disassortative, normal guard)
    #14 Dual Curvature-Shear Quantum Phase Compass (probe-normalized chi_T2 + saturation guard)
    #15 Adversarial Null & Multi-Seed Falsification Guard (z_strict, z_mad, p_emp, small-N guard)
    #16 Canonical Cartesian Commutator Filter & Dual Self-Duality Sense (0% ordering ambiguity)

  Newly Awakened Higher-Order Senses (#17-#18, Pass 119):
    #17 Subspace Interference, Principal Angles & Block-Composability Sense
        (scale-invariant Gram overlap RepOv, signed/complex principal subspace angles,
         operator cross-block leakage ||P_A W P_B||_F^2 + ||P_B W P_A||_F^2, composability regime)
    #18 Counterfactual Perturbation & Latent Shift Coherence Sense
        (strict counterfactual flip-rate, fragility gap, and latent shift Delta-H effective rank
         & directional coherence — separates true geometric rules from brittle memorization)

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import numpy as np
from scipy.linalg import eig, logm, schur


# --- Senses #1 & #2 ---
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
    ov_raw = np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0))
    ov_min = float(np.min(ov_raw))
    at_ep = bool(ov_min < 1e-5)
    ov = np.clip(ov_raw, 1e-6, 1.0)
    K = 1.0 / (ov ** 2)
    K_med = float(np.median(K))
    K_p90 = float(np.percentile(K, 90))
    N = H0.shape[0]
    n_ipr = float(N * np.median(np.sum(np.abs(v0) ** 4, axis=0)))
    return {
        "phi_deg": phi, "dphi_deg": phi - 45.0,
        "K_med": K_med, "K_p90": K_p90,
        "log10_K_med": float(np.log10(max(K_med, 1.0))),
        "log10_K_p90": float(np.log10(max(K_p90, 1.0))),
        "ov_min": ov_min, "at_exceptional_point": at_ep,
        "chi_K_p90": float((K_p90 - 1.0) / max(g ** 2, 1e-12)),
        "N_IPR": n_ipr,
    }


# --- Sense #3 (Double-Hardened: Shift-Invariant Traceless 2D Diameter + Orthogonal Probe) ---
def sense_pseudospectra(Hi, eps_frac=0.05, n_sample=14):
    evals = np.linalg.eigvals(Hi)
    N = len(evals)
    re_spread = float(np.max(np.real(evals)) - np.min(np.real(evals)))
    im_spread = float(np.max(np.imag(evals)) - np.min(np.imag(evals)))
    Hi_tr = Hi - (np.trace(Hi) / max(N, 1)) * np.eye(N, dtype=Hi.dtype)
    fro_scale = float(np.linalg.norm(Hi_tr, 'fro') / max(np.sqrt(N), 1.0))
    diam = max(re_spread, im_spread, fro_scale, 1e-6)
    eps = eps_frac * diam / max(np.sqrt(N), 1.0)

    if re_spread >= im_spread:
        evals = evals[np.argsort(np.real(evals))]
        offset = 1j * eps
    else:
        evals = evals[np.argsort(np.imag(evals))]
        offset = eps

    sample_idx = np.linspace(N // 5, 4 * N // 5, min(n_sample, max(1, N // 2)), dtype=int)
    I = np.eye(N, dtype=np.complex128)
    amps = [float(eps / max(np.linalg.svd((evals[k] + offset) * I - Hi, compute_uv=False)[-1], 1e-12))
            for k in sample_idx]
    return {"A_med": float(np.median(amps)), "A_max": float(np.max(amps)), "eps_used": float(eps)}


# --- Sense #4 (Double-Hardened: Scale-Invariant Diffusive-Window Median Heat-Kernel Dim) ---
def sense_heat_kernel_dim(L_op, t1=None, t2=None):
    evals = np.linalg.eigvalsh(L_op)
    evals = evals - np.min(evals)
    if t1 is not None and t2 is not None:
        p1 = float(np.mean(np.exp(-t1 * evals)))
        p2 = float(np.mean(np.exp(-t2 * evals)))
        d_eff = -2.0 * (np.log(max(p2, 1e-30)) - np.log(max(p1, 1e-30))) / (np.log(t2) - np.log(t1))
        return {"d_eff": float(d_eff), "P_t1": p1, "P_t2": p2, "scale_invariant": False}

    max_ev = float(np.max(evals))
    pos = evals[evals > 1e-12 * max(max_ev, 1.0)]
    if len(pos) < 2:
        return {"d_eff": 0.0, "d_eff_peak": 0.0, "scale_invariant": True}
    lam_scale = float(np.mean(pos))
    u_grid = np.geomspace(0.25, 250.0, 64)
    t_grid = u_grid / lam_scale
    P_vals = np.array([float(np.mean(np.exp(-t * evals))) for t in t_grid])
    log_t = np.log(t_grid)
    log_P = np.log(np.maximum(P_vals, 1e-30))
    d_curve = -2.0 * np.gradient(log_P, log_t)

    N = len(evals)
    ir_floor = max(3.0 / max(N, 1), 0.03)
    mask = (P_vals <= 0.40) & (P_vals >= ir_floor)
    if not np.any(mask):
        mask = (P_vals <= 0.70) & (P_vals >= max(2.0 / max(N, 1), 0.02))
    valid = d_curve[mask] if np.any(mask) else d_curve
    d_peak = float(np.max(valid))
    d_med = float(np.median(valid))
    return {
        "d_eff": d_med, "d_eff_peak": d_peak,
        "lam_scale": lam_scale, "scale_invariant": True,
    }


# --- Sense #6 (Hardened: Wilczek-Zee Berry Holonomy + Band-Crossing Link-SV Guard) ---
def sense_berry_holonomy(H_corners, sub_k=4, dtheta=0.12):
    N = H_corners[0].shape[0]
    mid = N // 2 - sub_k // 2
    frames = []
    for H in H_corners:
        _, v = np.linalg.eigh(H)
        frames.append(v[:, mid:mid + sub_k])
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
        "band_crossing_warning": bool(min_sv < 0.3),
    }


# --- Sense #7 (Hardened: Exact Schur T2% + Canonical Cartesian Commutator Ratio) ---
def sense_schur_gram_anatomy(M):
    R_sc, U_sc = schur(M, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    G_tot = R_sc @ R_sc.conj().T
    G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
    t2_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / max(np.sum(np.abs(R_sc) ** 2), 1e-12))
    cr_g = float(np.linalg.norm(G_CR, 'fro') / max(np.linalg.norm(G_tot, 'fro'), 1e-12))
    H = 0.5 * (M + M.conj().T)
    A = (M - M.conj().T) / (2j)
    G_comm = 1j * (A @ H - H @ A)
    comm_g = float(np.linalg.norm(G_comm, 'fro') / max(np.linalg.norm(M @ M.conj().T, 'fro'), 1e-12))
    return {"T2_pct": t2_pct, "Cross_G": cr_g, "Comm_G": comm_g}


# --- Sense #8 ---
def sense_exact_lie_log(P):
    F = -1j * logm(P)
    F = 0.5 * (F + F.conj().T)
    n = F.shape[0]
    F -= (np.trace(F) / n) * np.eye(n)
    Fd = np.diag(np.diag(F))
    Fo = F - Fd
    return {"F_log": F, "F_cartan": Fd, "F_offdiag": Fo,
            "offdiag_pct": float(100.0 * np.sum(np.abs(Fo) ** 2) / max(np.sum(np.abs(F) ** 2), 1e-12))}


# --- Sense #9 (New Standalone Triple-Hardened SVD Effective Rank with Zero-Collapse Guard) ---
def sense_svd_effective_rank(M, zero_tol=1e-10):
    """Participation-ratio & entropy effective dimensionality with zero-matrix collapse guard."""
    M_arr = np.asarray(M, dtype=np.complex128 if np.iscomplexobj(M) else np.float64)
    fro = float(np.linalg.norm(M_arr, 'fro'))
    if fro < zero_tol:
        return {
            "eff_rank": 0.0, "entropy_rank": 0.0, "top1_var_frac": 0.0,
            "fro_norm": fro, "collapsed": True,
        }
    sv = np.linalg.svd(M_arr, compute_uv=False)
    e = sv ** 2
    tot = float(np.sum(e))
    p = e / tot
    eff_rank = float(1.0 / max(float(np.sum(p ** 2)), 1e-15))
    p_pos = p[p > 1e-15]
    ent_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    return {
        "eff_rank": eff_rank,
        "entropy_rank": ent_rank,
        "top1_var_frac": float(p[0]),
        "fro_norm": fro,
        "collapsed": False,
    }


# --- General Profile (Upgraded v4: Active-Subspace Petermann Guard prevents dead-block blowup) ---
def sense_general_nonhermitian_profile(M, active_tol=1e-3):
    sc = sense_schur_gram_anatomy(M)
    rk = sense_svd_effective_rank(M)
    if rk["collapsed"]:
        return {
            "T2_pct": 0.0, "Cross_G": 0.0, "Comm_G": 0.0,
            "K_p90": 1.0, "K_p90_active": 1.0, "active_mode_frac": 0.0,
            "A_max": 1.0, "A_med": 1.0, "trigger_fragility": 0.0,
            "N_IPR": 1.0, "eff_rank": 0.0, "collapsed": True,
            "at_exceptional_point": False,
        }
    w, vl, vr = eig(M, left=True, right=True)
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov_raw = np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0))
    ov = np.clip(ov_raw, 1e-6, 1.0)
    K = 1.0 / (ov ** 2)
    N = M.shape[0]
    n_ipr = float(N * np.median(np.sum(np.abs(vr_n) ** 4, axis=0)))
    ps = sense_pseudospectra(M, eps_frac=0.05, n_sample=14)

    # Active-subspace guard: exclude dead/zero-eigenvalue blocks from Petermann fragility
    spec_rad = float(np.max(np.abs(w)))
    act_mask = np.abs(w) > (active_tol * max(spec_rad, 1e-12))
    active_frac = float(np.mean(act_mask))
    K_act = K[act_mask] if np.any(act_mask) else K
    ov_act = ov_raw[act_mask] if np.any(act_mask) else ov_raw

    return {
        "T2_pct": sc["T2_pct"], "Cross_G": sc["Cross_G"], "Comm_G": sc["Comm_G"],
        "K_p90": float(np.percentile(K, 90)),
        "K_p90_active": float(np.percentile(K_act, 90)),
        "active_mode_frac": round(active_frac, 4),
        "A_max": ps["A_max"], "A_med": ps["A_med"],
        "trigger_fragility": float(ps["A_max"] / max(sc["T2_pct"], 1e-6)),
        "N_IPR": n_ipr,
        "eff_rank": rk["eff_rank"],
        "collapsed": False,
        "at_exceptional_point": bool(np.min(ov_act) < 1e-5),
    }


# --- Sense #10 ---
def sense_scale_flow(scales, values):
    x = np.asarray(scales, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
    diffs = np.diff(y)
    monotonic = bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
    return {"slope": float(slope), "r2": float(r2), "monotonic": monotonic}


# --- Sense #11 ---
def sense_directional_asymmetry(M_pos, M_neg):
    p_pos = sense_general_nonhermitian_profile(M_pos)
    p_neg = sense_general_nonhermitian_profile(M_neg)
    asym_K = abs(p_pos["K_p90_active"] - p_neg["K_p90_active"]) / max(0.5 * (p_pos["K_p90_active"] + p_neg["K_p90_active"]), 1e-12)
    asym_T = abs(p_pos["T2_pct"] - p_neg["T2_pct"]) / max(0.5 * (p_pos["T2_pct"] + p_neg["T2_pct"]), 1e-12)
    adj_res = float(np.linalg.norm(M_neg - M_pos.conj().T, 'fro') / max(np.linalg.norm(M_pos, 'fro'), 1e-12))
    im_rms = float(np.sqrt(np.mean(np.imag(np.linalg.eigvals(M_pos)) ** 2)))
    return {
        "asym_K": float(asym_K), "asym_T2": float(asym_T),
        "adjoint_residual": adj_res, "is_exact_adjoint_pair": bool(adj_res < 1e-9),
        "imag_rms": im_rms,
    }


# --- Sense #12 (Upgraded v4: Canonical Comm_G default instead of ambiguous Cross_G) ---
def sense_metric_atlas(entries, cols=("T2_pct", "Comm_G", "K_p90", "A_max", "N_IPR")):
    # Backward-compatible fallback if caller passes legacy entries without Comm_G
    use_cols = tuple(c if all(c in e for e in entries) else ("Cross_G" if c == "Comm_G" else c) for c in cols)
    M = np.array([[np.log1p(np.clip(e[c], 0.0, 1e12)) for c in use_cols] for e in entries], dtype=np.float64)
    med = np.median(M, axis=0)
    iqr = np.percentile(M, 75, axis=0) - np.percentile(M, 25, axis=0)
    scale = np.where(iqr > 1e-9, iqr / 1.349, np.maximum(M.std(axis=0), 1e-12))
    M_std = np.clip((M - med) / scale, -6.0, 6.0)
    sv = np.linalg.svd(M_std, compute_uv=False)
    ve = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    eff_dim = float((np.sum(ve) ** 2) / max(float(np.sum(ve ** 2)), 1e-12))
    neighbors = {}
    for i, e in enumerate(entries):
        dom_i = e["name"].split("_")[0] if "_" in e["name"] else e["name"]
        best_d, best_n = 1e9, ""
        for j, e2 in enumerate(entries):
            if i == j:
                continue
            dom_j = e2["name"].split("_")[0] if "_" in e2["name"] else e2["name"]
            if dom_j == dom_i:
                continue
            d_ij = float(np.linalg.norm(M_std[i] - M_std[j]))
            if d_ij < best_d:
                best_d, best_n = d_ij, e2["name"]
        neighbors[e["name"]] = {"neighbor": best_n, "dist": round(best_d, 3)}
    return {"explained_variance": ve.tolist(), "effective_dim": eff_dim, "nearest_cross_domain": neighbors, "cols_used": list(use_cols)}


# --- Sense #13 (Double-Hardened: Scale-Free Im Tol, Adaptive Bulk Radius, Disassortative, Normal Guard) ---
def sense_edge_mode_detector(M, exclude_perron=True, ratio_thresh=0.22, re_min=None, max_modes=12):
    w, vl, vr = eig(M, left=True, right=True)
    order = np.argsort(-np.abs(np.real(w)))
    w = w[order]; vl = vl[:, order]; vr = vr[:, order]
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-6, 1.0)
    K_all = 1.0 / (ov ** 2)
    K_bulk = float(np.median(K_all))
    N = M.shape[0]
    is_normal = bool(K_bulk < 1.05)

    pos_idx = int(np.argmax(np.real(w)))
    perron_re = float(np.real(w[pos_idx]))
    perron_nipr = float(N * np.sum(np.abs(vr_n[:, pos_idx]) ** 4))
    perron_rk = float(K_all[pos_idx] / max(K_bulk, 1e-12))

    spec_scale = max(float(np.max(np.abs(w))), 1e-12)
    im_tol = 1e-6 * spec_scale

    if re_min is None:
        complex_bulk = w[np.abs(np.imag(w)) > im_tol]
        if len(complex_bulk) >= 4:
            eff_re_min = float(np.percentile(np.abs(complex_bulk), 95))
        else:
            eff_re_min = float(np.percentile(np.abs(w), 90))
    else:
        eff_re_min = float(re_min)

    detected = []
    if not is_normal:
        checked = 0
        for k in range(len(w)):
            if exclude_perron and k == pos_idx:
                continue
            if checked >= max_modes:
                break
            checked += 1
            re_v = float(np.real(w[k]))
            im_v = float(abs(np.imag(w[k])))
            rk = float(K_all[k] / max(K_bulk, 1e-12))
            if abs(re_v) > eff_re_min and im_v < im_tol and rk < ratio_thresh:
                detected.append({
                    "mode_idx": k, "Re_lam": round(re_v, 4), "Im_lam": round(im_v, 6),
                    "sign": "assortative" if re_v > 0 else "disassortative",
                    "K": round(float(K_all[k]), 3), "K_over_Kbulk": round(rk, 4),
                    "N_IPR": round(float(N * np.sum(np.abs(vr_n[:, k]) ** 4)), 2),
                })

    out = {
        "n_detected": len(detected),
        "K_bulk": round(K_bulk, 3),
        "bulk_radius_used": round(eff_re_min, 4),
        "is_normal_matrix": is_normal,
        "perron_Re": round(perron_re, 4),
        "perron_K_over_Kbulk": round(perron_rk, 4),
        "perron_is_detached": bool((not is_normal) and perron_rk < ratio_thresh and abs(np.imag(w[pos_idx])) < im_tol),
        "perron_N_IPR": round(perron_nipr, 2),
        "modes": detected,
    }
    if is_normal:
        out["warning"] = "Normal/Hermitian matrix (K_bulk ~ 1.0): Petermann detachment requires a non-normal operator (e.g., Hashimoto B)."
    return out


# --- Sense #14 (Double-Hardened: Probe-Normalized + Nonlinear Strong-g Saturation Guard) ---
def sense_curvature_shear_compass(Hi, H_corners, L=1, sub_k=4, dtheta=0.12, g=1.0):
    t2 = sense_schur_gram_anatomy(Hi)["T2_pct"]
    bh = sense_berry_holonomy(H_corners, sub_k=sub_k, dtheta=dtheta)
    fna = bh["F_NA"]
    chi_t2 = float(t2 / max(g ** 2, 1e-12))
    xi_0 = float(chi_t2 / max(fna, 1e-6))
    pi_0 = float(chi_t2 * fna)
    pi_dim_0 = float((L ** 2) * pi_0)
    saturated = bool(t2 > 20.0)

    if (not saturated) and xi_0 < 0.35 and fna > 1.5:
        regime = "Clean_or_Integrable"
    elif (not saturated) and pi_0 < 0.03 and chi_t2 < 0.6:
        regime = "Localized_Insulator"
    else:
        regime = "Chaotic_or_Diffusive_Metal"
    return {
        "T2_pct": round(t2, 4), "chi_T2": round(chi_t2, 4), "F_NA": round(fna, 5),
        "Xi_0": round(xi_0, 4), "Pi_0": round(pi_0, 5), "Pi_dim_0": round(pi_dim_0, 4),
        "Xi": round(float(t2 / max(fna, 1e-6)), 4),
        "Pi": round(float(t2 * fna), 5),
        "Pi_dim": round(float((L ** 2) * t2 * fna), 4),
        "G_schur": round(float((L ** 2) * chi_t2), 3),
        "nonlinear_probe_warning": saturated,
        "band_crossing_warning": bh["band_crossing_warning"],
        "regime": regime,
    }


# --- Sense #15 (Double-Hardened: Non-Parametric p_emp + Small-N Guard + Min-Effect + Suppressor Sign) ---
def sense_null_falsifier(obs_vals, null_vals, raw_null_vals=None, min_effect=1e-6):
    obs_arr = np.atleast_1d(np.asarray(obs_vals, dtype=np.float64))
    null_arr = np.asarray(null_vals, dtype=np.float64)
    obs_mean = float(np.mean(obs_arr))
    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr))
    effect = obs_mean - null_mean

    z_strict = 0.0 if abs(effect) < min_effect else float(effect / max(null_std, 1e-12))
    null_med = float(np.median(null_arr))
    mad = float(np.median(np.abs(null_arr - null_med)))
    z_mad = 0.0 if abs(obs_mean - null_med) < min_effect else float((obs_mean - null_med) / max(1.4826 * mad, 1e-12))

    n_extreme = int(np.sum(np.abs(null_arr - null_mean) >= abs(effect)))
    p_emp = float((1 + n_extreme) / (len(null_arr) + 1))
    small_null = bool(len(null_arr) < 20)
    emp_ok = (p_emp < 0.05) or (small_null and n_extreme == 0)

    diffs = obs_arr - null_mean
    sign_consistency = float(max(np.mean(diffs > 0), np.mean(diffs < 0))) if len(obs_arr) > 1 else 1.0
    passes = bool(abs(effect) >= min_effect and abs(z_strict) >= 3.0 and emp_ok and sign_consistency >= 0.75)

    out = {
        "obs_mean": round(obs_mean, 4), "null_mean": round(null_mean, 4),
        "z_strict": round(z_strict, 3), "z_mad": round(z_mad, 3),
        "p_emp": round(p_emp, 4), "n_extreme_nulls": n_extreme,
        "small_null_warning": small_null,
        "sign_consistency": round(sign_consistency, 3),
        "passes_3sigma": passes,
    }
    if raw_null_vals is not None:
        raw_arr = np.asarray(raw_null_vals, dtype=np.float64)
        raw_eff = obs_mean - float(np.mean(raw_arr))
        z_raw = 0.0 if abs(raw_eff) < min_effect else float(raw_eff / max(float(np.std(raw_arr)), 1e-12))
        confound_pct = 100.0 * (1.0 - abs(z_strict) / max(abs(z_raw), 1e-12))
        out["z_raw"] = round(z_raw, 3)
        out["confound_removed_pct"] = round(confound_pct, 1)
    return out


# --- Sense #16 ---
def sense_drop_cross_and_duality(M, field_A=None, field_B=None):
    H = 0.5 * (M + M.conj().T)
    A = (M - M.conj().T) / (2j)
    G_full = M @ M.conj().T
    G_canon = H @ H + A @ A
    G_comm = 1j * (A @ H - H @ A)
    norm_full = float(np.linalg.norm(G_full, 'fro'))
    out = {
        "norm_full": round(norm_full, 4),
        "norm_canonical": round(float(np.linalg.norm(G_canon, 'fro')), 4),
        "comm_cross_ratio": round(float(np.linalg.norm(G_comm, 'fro') / max(norm_full, 1e-12)), 4),
        "trace_comm_abs": round(float(abs(np.trace(G_comm))), 12),
    }
    if field_A is not None and field_B is not None:
        a = np.asarray(field_A, dtype=np.float64).ravel()
        b = np.asarray(field_B, dtype=np.float64).ravel()
        rms_a = float(np.sqrt(np.mean(a ** 2)))
        rms_b = float(np.sqrt(np.mean(b ** 2)))
        s_raw = float(2.0 * abs(np.dot(a, b)) / max(np.dot(a, a) + np.dot(b, b), 1e-12))
        a_n = a / max(rms_a, 1e-12)
        b_n = b / max(rms_b, 1e-12)
        s_aligned = float(2.0 * abs(np.dot(a_n, b_n)) / max(np.dot(a_n, a_n) + np.dot(b_n, b_n), 1e-12))
        out["self_duality_raw"] = round(s_raw, 6)
        out["self_duality_aligned"] = round(s_aligned, 4)
        out["amplitude_ratio"] = round(rms_a / max(rms_b, 1e-12), 4)
    return out


# --- Sense #17 (NEW, Pass 119: Subspace Interference, Principal Angles & Block-Composability) ---
def sense_subspace_interference(H_A, H_B, W=None, energy_frac=0.95):
    """
    Measures whether two subsystems/tasks/modes (H_A: N_A x D, H_B: N_B x D) occupy
    orthogonal composable subspaces or interfere destructively in the same manifold.
    Works for both non-negative activations (ReLU) and signed/complex physical fields.
    """
    A = np.asarray(H_A, dtype=np.complex128 if np.iscomplexobj(H_A) else np.float64)
    B = np.asarray(H_B, dtype=np.complex128 if np.iscomplexobj(H_B) else np.float64)
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[None, :]

    # 1. Scale-invariant Gram cosine overlap (RepOv)
    GA = A.conj().T @ A
    GB = B.conj().T @ B
    nGA = float(np.linalg.norm(GA, 'fro'))
    nGB = float(np.linalg.norm(GB, 'fro'))
    if nGA < 1e-12 or nGB < 1e-12:
        return {
            "gram_overlap": 0.0, "max_cos_angle": 0.0, "mean_cos_angle": 0.0,
            "subspace_dim_A": 0, "subspace_dim_B": 0, "cross_block_leakage": 0.0,
            "composability_score": 1.0, "regime": "Degenerate_Empty_Subspace",
        }
    gram_ov = float(np.abs(np.sum(np.conj(GA) * GB)) / (nGA * nGB))

    # 2. Orthonormal 95%-energy bases QA, QB -> exact principal angles (valid for signed & complex!)
    def basis(X):
        _, s, vh = np.linalg.svd(X, full_matrices=False)
        e = s ** 2
        cum = np.cumsum(e) / max(float(np.sum(e)), 1e-15)
        k = int(np.searchsorted(cum, energy_frac) + 1)
        k = max(1, min(k, len(s)))
        return vh[:k, :].conj().T, k  # D x k orthonormal columns

    QA, dimA = basis(A)
    QB, dimB = basis(B)
    cos_angles = np.clip(np.linalg.svd(QA.conj().T @ QB, compute_uv=False), 0.0, 1.0)
    max_cos = float(cos_angles[0])
    mean_cos = float(np.mean(cos_angles))

    # 3. Optional operator cross-block leakage: ||P_A W P_B||_F^2 + ||P_B W P_A||_F^2 / ||W||_F^2
    leakage = None
    if W is not None:
        W_arr = np.asarray(W, dtype=np.complex128 if (np.iscomplexobj(W) or np.iscomplexobj(QA)) else np.float64)
        w_e = float(np.sum(np.abs(W_arr) ** 2))
        if w_e > 1e-15:
            # Project W into orthogonalized B-complement of A when subspaces overlap, or direct QA^H W QB
            W_ab = QA.conj().T @ W_arr @ QB
            W_ba = QB.conj().T @ W_arr @ QA
            leakage = float(min(1.0, (np.sum(np.abs(W_ab) ** 2) + np.sum(np.abs(W_ba) ** 2)) / w_e))
        else:
            leakage = 0.0

    # Composability score combines principal-angle separation and Gram separation
    interference = max(gram_ov, mean_cos)
    comp_score = float(np.clip(1.0 - interference, 0.0, 1.0))
    if interference < 0.15:
        regime = "Orthogonal_Composable"
    elif interference < 0.55:
        regime = "Partial_Interference"
    else:
        regime = "Crowded_Destructive"

    out = {
        "gram_overlap": round(gram_ov, 4),
        "max_cos_angle": round(max_cos, 4),
        "mean_cos_angle": round(mean_cos, 4),
        "subspace_dim_A": dimA,
        "subspace_dim_B": dimB,
        "composability_score": round(comp_score, 4),
        "regime": regime,
    }
    if leakage is not None:
        out["cross_block_leakage"] = round(leakage, 4)
    return out


# --- Sense #18 (NEW, Pass 119: Counterfactual Perturbation & Latent Shift Coherence) ---
def sense_counterfactual_coherence(H_base, H_pert, ok_base=None, ok_pert=None):
    """
    Distinguishes genuine geometric rule-following from brittle memorization by measuring:
      1. Latent shift coherence: effective rank & top-2 directional concentration of
         Delta_H = H_pert - H_base (centered & uncentered). Coherent rules move states
         along a low-dimensional shift/rotation manifold; memorization scatters Delta_H.
      2. Optional strict counterfactual flip-rate & fragility gap when correctness masks
         (ok_base, ok_pert) are provided.
    """
    Hb = np.asarray(H_base, dtype=np.float64)
    Hp = np.asarray(H_pert, dtype=np.float64)
    dH = Hp - Hb
    rk_dH = sense_svd_effective_rank(dH)
    rk_Hb = sense_svd_effective_rank(Hb)

    D = Hb.shape[1] if Hb.ndim == 2 else 1
    if rk_dH["collapsed"]:
        shift_ratio = 0.0
        top2_conc = 0.0
        rel_shift = 0.0
    else:
        sv = np.linalg.svd(dH, compute_uv=False)
        e = sv ** 2
        top2_conc = float(np.sum(e[:min(2, len(e))]) / max(float(np.sum(e)), 1e-15))
        shift_ratio = float(rk_dH["eff_rank"] / max(float(min(dH.shape)), 1.0))
        rel_shift = float(rk_dH["fro_norm"] / max(rk_Hb["fro_norm"], 1e-12))

    out = {
        "shift_eff_rank": round(rk_dH["eff_rank"], 3),
        "shift_rank_frac": round(shift_ratio, 4),
        "shift_top2_concentration": round(top2_conc, 4),
        "relative_shift_norm": round(rel_shift, 4),
        "base_eff_rank": round(rk_Hb["eff_rank"], 3),
    }
    if ok_base is not None and ok_pert is not None:
        ob = np.asarray(ok_base, dtype=bool)
        op = np.asarray(ok_pert, dtype=bool)
        acc_b = float(np.mean(ob))
        flip = float(np.mean(ob & op))
        out["acc_base_pct"] = round(acc_b * 100.0, 2)
        out["counterfactual_flip_pct"] = round(flip * 100.0, 2)
        out["fragility_gap_pct"] = round((acc_b - flip) * 100.0, 2)
    return out
