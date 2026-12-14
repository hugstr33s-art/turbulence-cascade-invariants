#!/usr/bin/env python3
"""
operator_senses_v3.py — 16-Sense Native AI Operator Library (Double-Hardened, Pass 115B).
Upgrades operator_senses_v2 (Senses #1-#12) with hard-won lessons from Passes 108-115B
(Falsifications #8-#10, Three Combined Cross-Domain Operators, and two rounds of
adversarial red-teaming) and awakens Senses #13-#16:

  Core Senses (#1-#12, Upgraded & Double-Hardened):
    #1  Complex Mobility Angle (dPhi = Phi - 45 deg, Cauchy-Riemann baseline)
    #2  Biorthogonal Petermann Rigidity (K_med, K_p90, log10_K, EP guard)
    #3  Pseudospectral Amplification (shift-invariant traceless 2D complex diameter, orthogonal probe)
    #4  Heat-Kernel Effective Dimension (scale-invariant diffusive-window median d_eff)
    #5  Volume-Matched Quantile Filtration Helper
    #6  Non-Abelian Wilczek-Zee Berry Holonomy (F_NA + min_link_sv band-crossing guard)
    #7  Exact Schur & Canonical Cartesian Gram Anatomy (T2_pct, Cross_G, Comm_G)
    #8  Exact Lie-Algebra Log & Scale-Free Commutator (F_log = -i logm(P))
    #9  SVD Effective Dimensionality (d_eff^SVD)
    #10 Scale-Flow / RG Derivative (slope, R^2, monotonicity)
    #11 Directional / Adjoint-Consistency Asymmetry (adjoint_residual guard -> prevents Falsification #9)
    #12 Live Cross-Domain Metric Atlas (robust median/IQR log-embedding, mutual twins)

  Newly Awakened Higher-Order Senses (#13-#16, Double-Hardened):
    #13 Isolated-Mode Edge & Real-Axis Detachment Sense (assortative & disassortative,
        adaptive complex-bulk radius, normal-matrix guard, Perron detachment & N*IPR)
    #14 Dual Curvature-Shear Quantum Phase Compass (probe-normalized chi_T2 = T2%/g^2
        with strong-g nonlinear saturation guard, Xi_0, Pi_0, Pi_dim_0)
    #15 Adversarial Null & Multi-Seed Falsification Guard (z_strict, z_mad, empirical p_emp,
        small-N_null zero-exceedance handling, min-effect floor, signed confound_removed_pct)
    #16 Canonical Cartesian Commutator Filter & Dual Self-Duality Sense
        (M M^H = (H^2 + A^2) + i[A, H], 0% ordering ambiguity + raw & aligned self-duality)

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
    # Traceless Frobenius scale ensures exact shift-invariance under Hi -> Hi + c*I
    Hi_tr = Hi - (np.trace(Hi) / max(N, 1)) * np.eye(N, dtype=Hi.dtype)
    fro_scale = float(np.linalg.norm(Hi_tr, 'fro') / max(np.sqrt(N), 1.0))
    diam = max(re_spread, im_spread, fro_scale, 1e-6)
    eps = eps_frac * diam / max(np.sqrt(N), 1.0)

    if re_spread >= im_spread:
        evals = evals[np.argsort(np.real(evals))]
        offset = 1j * eps  # orthogonal to real axis
    else:
        evals = evals[np.argsort(np.imag(evals))]
        offset = eps       # orthogonal to imaginary axis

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

    # Strict continuum diffusive window: past UV Brillouin-zone overshoot (P <= 0.40) and above IR floor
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
    """Wilczek-Zee Non-Abelian Berry holonomy F_NA from 4 cyclically ordered Hermitian corners."""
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
    """Exact su(N) Lie-algebra log F_log = -i logm(P) (prevents sin-proxy fold-over, Falsification #6)."""
    F = -1j * logm(P)
    F = 0.5 * (F + F.conj().T)
    n = F.shape[0]
    F -= (np.trace(F) / n) * np.eye(n)
    Fd = np.diag(np.diag(F))
    Fo = F - Fd
    return {"F_log": F, "F_cartan": Fd, "F_offdiag": Fo,
            "offdiag_pct": float(100.0 * np.sum(np.abs(Fo) ** 2) / max(np.sum(np.abs(F) ** 2), 1e-12))}


# --- General Profile ---
def sense_general_nonhermitian_profile(M):
    sc = sense_schur_gram_anatomy(M)
    w, vl, vr = eig(M, left=True, right=True)
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov_raw = np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0))
    ov = np.clip(ov_raw, 1e-6, 1.0)
    K = 1.0 / (ov ** 2)
    N = M.shape[0]
    n_ipr = float(N * np.median(np.sum(np.abs(vr_n) ** 4, axis=0)))
    ps = sense_pseudospectra(M, eps_frac=0.05, n_sample=14)
    return {
        "T2_pct": sc["T2_pct"], "Cross_G": sc["Cross_G"], "Comm_G": sc["Comm_G"],
        "K_p90": float(np.percentile(K, 90)), "A_max": ps["A_max"], "A_med": ps["A_med"],
        "trigger_fragility": float(ps["A_max"] / max(sc["T2_pct"], 1e-6)),
        "N_IPR": n_ipr, "at_exceptional_point": bool(np.min(ov_raw) < 1e-5),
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
    asym_K = abs(p_pos["K_p90"] - p_neg["K_p90"]) / max(0.5 * (p_pos["K_p90"] + p_neg["K_p90"]), 1e-12)
    asym_T = abs(p_pos["T2_pct"] - p_neg["T2_pct"]) / max(0.5 * (p_pos["T2_pct"] + p_neg["T2_pct"]), 1e-12)
    adj_res = float(np.linalg.norm(M_neg - M_pos.conj().T, 'fro') / max(np.linalg.norm(M_pos, 'fro'), 1e-12))
    im_rms = float(np.sqrt(np.mean(np.imag(np.linalg.eigvals(M_pos)) ** 2)))
    return {
        "asym_K": float(asym_K), "asym_T2": float(asym_T),
        "adjoint_residual": adj_res, "is_exact_adjoint_pair": bool(adj_res < 1e-9),
        "imag_rms": im_rms,
    }


# --- Sense #12 ---
def sense_metric_atlas(entries, cols=("T2_pct", "Cross_G", "K_p90", "A_max", "N_IPR")):
    M = np.array([[np.log1p(np.clip(e[c], 0.0, 1e12)) for c in cols] for e in entries], dtype=np.float64)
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
    return {"explained_variance": ve.tolist(), "effective_dim": eff_dim, "nearest_cross_domain": neighbors}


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
