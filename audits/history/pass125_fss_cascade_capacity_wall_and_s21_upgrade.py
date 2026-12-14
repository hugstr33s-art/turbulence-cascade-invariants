#!/usr/bin/env python3
"""
Pass 125: Three Non-Aura Frontier Probes
  125.1 - Spin-Glass Sense #19 Finite-Size Scaling (N = 80, 140, 220; 5 seeds)
          across Bethe-Peierls p_c = 0.25 vs. exact zero-frustration Mattis gauge null
  125.2 - Domain #8 Sequential 5-Task Zero-Replay Capacity Wall (A -> B -> C -> D -> E,
          p = 23, H = 160) with Sense #17 Gram Lock + Sense #20 d_mle + Sense #22 Flux
  125.3 - Sense #21 Adaptive Variance-Retained Upgrade (train-only SVD) verified on
          Round-4 Adversarial Traps + 4D SU(3) (E, B) -> i[B, E] Commutator Synergy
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
from scipy.linalg import expm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from operator_senses_v5 import (
    sense_edge_mode_detector,
    sense_subspace_interference,
    sense_transient_growth,
    sense_nonlinear_manifold,
    sense_higher_order_synergy,
    sense_flux_balance,
)


# ==============================================================================
# 125.1: SPIN-GLASS SENSE #19 FINITE-SIZE SCALING VS. EXACT MATTIS GAUGE NULL
# ==============================================================================
def build_sparse_signed_hashimoto(N, c_avg, p_neg, seed, mattis_null=False):
    """Build sparse ER random graph (mean degree c_avg) with either frustrated +/-J
    edges or exact zero-frustration Mattis gauge J_ij = s_i s_j matching p_neg."""
    rng = np.random.default_rng(seed)
    p_edge = c_avg / max(N - 1, 1)
    edges = []
    for i in range(N):
        js = np.where(rng.random(N - i - 1) < p_edge)[0] + (i + 1)
        for j in js:
            edges.append((i, int(j)))
    if mattis_null:
        # Exact zero-frustration Mattis gauge: J_ij = s_i * s_j
        # Choose fraction q of spins = -1 so 2q(1-q) = p_neg (for p_neg <= 0.5)
        q = 0.5 * (1.0 - np.sqrt(max(0.0, 1.0 - 2.0 * p_neg)))
        spins = np.where(rng.random(N) < q, -1.0, 1.0)
        signs = [float(spins[u] * spins[v]) for (u, v) in edges]
    else:
        signs = [(-1.0 if rng.random() < p_neg else 1.0) for _ in edges]

    # Directed edges (u->v) and (v->u)
    dir_edges = []
    dir_signs = []
    out_map = [[] for _ in range(N)]
    for (u, v), s in zip(edges, signs):
        idx1 = len(dir_edges)
        dir_edges.append((u, v))
        dir_signs.append(s)
        out_map[u].append(idx1)
        idx2 = len(dir_edges)
        dir_edges.append((v, u))
        dir_signs.append(s)
        out_map[v].append(idx2)

    M = len(dir_edges)
    B = np.zeros((M, M), dtype=np.float64)
    for e1, (u, v) in enumerate(dir_edges):
        for e2 in out_map[v]:
            w, x = dir_edges[e2]
            if x != u:
                B[e1, e2] = dir_signs[e2]
    return B, M


def run_125_1():
    print("=" * 78)
    print("125.1: SPIN-GLASS SENSE #19 FINITE-SIZE SCALING VS. EXACT MATTIS GAUGE NULL")
    print("=" * 78)
    Ns = [80, 140, 220]
    ps = [0.05, 0.15, 0.20, 0.25, 0.30, 0.40]
    seeds = [1251, 1252, 1253, 1254, 1255]
    c_avg = 3.2

    results = {}
    for p in ps:
        results[p] = {}
        print(f"\n--- Frustration p_neg = {p:.2f} (Bethe-Peierls p_c = 0.25) ---")
        print(f"{'N':>5} | {'Frust #19':>10} | {'Mattis #19':>10} | {'z_#19':>8} | {'Frust exp':>9} | {'Frust K1/Kb':>11} | {'Mattis K1/Kb':>12}")
        for N in Ns:
            f_peaks, m_peaks = [], []
            f_exps, m_exps = [], []
            f_k1, m_k1 = [], []
            for sd in seeds:
                Bf, _ = build_sparse_signed_hashimoto(N, c_avg, p, sd, mattis_null=False)
                Bm, _ = build_sparse_signed_hashimoto(N, c_avg, p, sd + 1000, mattis_null=True)
                tf = sense_transient_growth(Bf, k_max=24)
                tm = sense_transient_growth(Bm, k_max=24)
                f_peaks.append(tf["normalized_peak_growth"])
                m_peaks.append(tm["normalized_peak_growth"])
                f_exps.append(tf["cascade_exponent"])
                m_exps.append(tm["cascade_exponent"])
                # Also Sense #13 Perron K/K_bulk
                ef = sense_edge_mode_detector(Bf)
                em = sense_edge_mode_detector(Bm)
                f_k1.append(ef.get("perron_K_over_Kbulk", np.nan))
                m_k1.append(em.get("perron_K_over_Kbulk", np.nan))

            fp_m = float(np.mean(f_peaks))
            mp_m = float(np.mean(m_peaks))
            mp_s = float(np.std(m_peaks, ddof=1)) + 1e-9
            z19 = (fp_m - mp_m) / mp_s
            fe_m = float(np.mean(f_exps))
            fk_m = float(np.nanmean(f_k1))
            mk_m = float(np.nanmean(m_k1))
            results[p][N] = (fp_m, mp_m, z19, fe_m, fk_m, mk_m)
            print(f"{N:5d} | {fp_m:10.3f} | {mp_m:10.3f} | {z19:+8.2f} | {fe_m:9.3f} | {fk_m:11.4f} | {mk_m:12.4f}")

    print("\n--- Finite-Size Scaling Slope: d log(Frust #19 norm_peak) / d log(N) ---")
    logN = np.log(np.array(Ns, dtype=np.float64))
    for p in ps:
        vals = np.array([results[p][N][0] for N in Ns], dtype=np.float64)
        mvals = np.array([results[p][N][1] for N in Ns], dtype=np.float64)
        slope_f = float(np.polyfit(logN, np.log(vals), 1)[0])
        slope_m = float(np.polyfit(logN, np.log(mvals), 1)[0])
        ratio_220 = vals[-1] / max(mvals[-1], 1e-9)
        print(f"  p={p:.2f}: Frust FSS slope = {slope_f:+.3f} | Mattis FSS slope = {slope_m:+.3f} | N=220 Frust/Mattis = {ratio_220:.2f}x")


# ==============================================================================
# 125.2: DOMAIN #8 SEQUENTIAL 5-TASK ZERO-REPLAY CAPACITY WALL (A->B->C->D->E)
# ==============================================================================
def make_modular_tasks(p=23):
    # 5 distinct linearly independent modular tasks mod 23
    # (a+b), (a-2b), (2a+b), (a+3b), (3a-b)
    coeffs = [(1, 1), (1, -2), (2, 1), (1, 3), (3, -1)]
    names = ["A(a+b)", "B(a-2b)", "C(2a+b)", "D(a+3b)", "E(3a-b)"]
    pairs = [(a, b) for a in range(p) for b in range(p)]
    X = np.zeros((len(pairs), 2 * p), dtype=np.float64)
    for idx, (a, b) in enumerate(pairs):
        X[idx, a] = 1.0
        X[idx, p + b] = 1.0
    ys = []
    for ca, cb in coeffs:
        y = np.array([(ca * a + cb * b) % p for (a, b) in pairs], dtype=np.int64)
        ys.append(y)
    return names, pairs, X, ys


def eval_cf_flip(W1, b1, W2, b2, X, y, pairs, test_idx, p=23):
    """Strict counterfactual flip-rate: both (a, b) AND ((a+1)%p, b) correct on held-out pairs."""
    H = np.maximum(0.0, X @ W1 + b1)
    logits = H @ W2 + b2
    preds = np.argmax(logits, axis=1)
    pair_to_idx = {pr: i for i, pr in enumerate(pairs)}
    correct_both = 0
    for i in test_idx:
        a, b = pairs[i]
        j = pair_to_idx[((a + 1) % p, b)]
        if preds[i] == y[i] and preds[j] == y[j]:
            correct_both += 1
    return 100.0 * correct_both / len(test_idx), H


def train_stage_adam(X_tr, y_tr, W1, b1, W2, b2, steps=1800, lr=0.012, wd=0.8,
                     locked_mask=None, active_mask=None):
    """Pure-NumPy AdamW with optional exact subspace mask (zero replay)."""
    N, D = X_tr.shape
    H_dim = W1.shape[1]
    P = W2.shape[1]
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(z) for z in params]
    vs = [np.zeros_like(z) for z in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    last_drive, last_diss = 0.0, 0.0
    for t in range(1, steps + 1):
        H_pre = X_tr @ W1 + b1
        H = np.maximum(0.0, H_pre)
        if active_mask is not None:
            H_eff = H * active_mask[None, :]
        else:
            H_eff = H
        logits = H_eff @ W2 + b2
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=1, keepdims=True)

        dlog = probs
        dlog[np.arange(N), y_tr] -= 1.0
        dlog /= N

        gW2 = H_eff.T @ dlog
        gb2 = np.sum(dlog, axis=0)
        dH = dlog @ W2.T
        if active_mask is not None:
            dH *= active_mask[None, :]
        dH *= (H_pre > 0.0)
        gW1 = X_tr.T @ dH
        gb1 = np.sum(dH, axis=0)

        if locked_mask is not None:
            # Zero gradients on locked neurons so earlier tasks experience 0.0% drift
            keep = 1.0 - locked_mask
            gW1 *= keep[None, :]
            gb1 *= keep
            gW2 *= keep[:, None]

        if t == steps:
            last_drive = float(np.linalg.norm(gW1))
            w_act = W1[:, active_mask > 0.5] if active_mask is not None else W1
            last_diss = float(wd * lr * np.linalg.norm(w_act))

        grads = [gW1, gb1, gW2, gb2]
        for idx, (param, g) in enumerate(zip(params, grads)):
            ms[idx] = b1_a * ms[idx] + (1.0 - b1_a) * g
            vs[idx] = b2_a * vs[idx] + (1.0 - b2_a) * (g * g)
            mhat = ms[idx] / (1.0 - b1_a ** t)
            vhat = vs[idx] / (1.0 - b2_a ** t)
            if idx in (0, 2):
                if locked_mask is not None:
                    keep = 1.0 - locked_mask
                    if idx == 0:
                        param *= (1.0 - lr * wd * keep[None, :])
                    else:
                        param *= (1.0 - lr * wd * keep[:, None])
                else:
                    param *= (1.0 - lr * wd)
            param -= lr * mhat / (np.sqrt(vhat) + eps)

    return W1, b1, W2, b2, last_drive, last_diss


def run_125_2():
    print("\n" + "=" * 78)
    print("125.2: DOMAIN #8 SEQUENTIAL 5-TASK ZERO-REPLAY CAPACITY WALL (p=23, H=160)")
    print("=" * 78)
    p = 23
    H_dim = 160
    names, pairs, X, ys = make_modular_tasks(p)
    rng = np.random.default_rng(1258)
    perm = rng.permutation(len(pairs))
    n_tr = int(0.65 * len(pairs))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    # --- A) Baseline Sequential (shared W1, separate heads, zero replay) ---
    rng_b = np.random.default_rng(1259)
    W1_b = rng_b.normal(0, 0.15, (2 * p, H_dim))
    b1_b = np.zeros(H_dim)
    heads_b = []
    print("\n[Baseline Sequential A->B->C->D->E (Shared W1, Zero Replay)]")
    for k in range(5):
        W2_k = rng_b.normal(0, 0.15, (H_dim, p))
        b2_k = np.zeros(p)
        W1_b, b1_b, W2_k, b2_k, _, _ = train_stage_adam(
            X[tr_idx], ys[k][tr_idx], W1_b, b1_b, W2_k, b2_k, steps=1500, lr=0.012, wd=0.8
        )
        heads_b.append((W2_k, b2_k))
        flips = [eval_cf_flip(W1_b, b1_b, heads_b[j][0], heads_b[j][1], X, ys[j], pairs, te_idx, p)[0] for j in range(k + 1)]
        f_str = " | ".join(f"{names[j][:1]}:{flips[j]:5.1f}%" for j in range(k + 1))
        print(f"  After {names[k]}: {f_str}")

    # --- B) Sense-Guided Gram-Locked Sequential (Adaptive Subspace Allocation + #20 d_mle + #22 Flux) ---
    # Deliberately test TWO widths: H=160 with 32 neurons/task (exact 5*32=160 capacity)
    # AND H=160 with 40 neurons/task (4 tasks fit cleanly, Task E hits the real capacity wall!)
    for slot_w, label in [(32, "Exact-Fit 32/task (5x32=160)"), (48, "Over-Allocated 48/task (Wall at Task D/E!)")]:
        print(f"\n[Sense-Guided Gram-Locked Sequential — {label}, Zero Replay]")
        rng_s = np.random.default_rng(1259)
        W1_s = rng_s.normal(0, 0.15, (2 * p, H_dim))
        b1_s = np.zeros(H_dim)
        heads_s = []
        locked_mask = np.zeros(H_dim, dtype=np.float64)
        cursor = 0
        for k in range(5):
            free_rem = H_dim - cursor
            alloc = min(slot_w, free_rem)
            active_mask = np.zeros(H_dim, dtype=np.float64)
            if alloc > 0:
                active_mask[cursor:cursor + alloc] = 1.0
            else:
                # Hit capacity wall: forced to share the last 16 neurons (no free orthogonal space!)
                active_mask[H_dim - 16:H_dim] = 1.0

            W2_k = rng_s.normal(0, 0.15, (H_dim, p)) * active_mask[:, None]
            b2_k = np.zeros(p)
            # If alloc > 0, lock previous neurons completely; if wall hit, allow overwrite to measure collapse
            eff_locked = locked_mask if alloc > 0 else (1.0 - active_mask)
            W1_s, b1_s, W2_k, b2_k, drv, dis = train_stage_adam(
                X[tr_idx], ys[k][tr_idx], W1_s, b1_s, W2_k, b2_k,
                steps=1800, lr=0.012, wd=0.8,
                locked_mask=eff_locked, active_mask=active_mask
            )
            heads_s.append((W2_k, b2_k, active_mask.copy()))
            if alloc > 0:
                locked_mask[cursor:cursor + alloc] = 1.0
                cursor += alloc

            # Evaluate all tasks so far + #20 d_mle of newly learned task manifold
            flips = []
            for j in range(k + 1):
                W2j, b2j, amj = heads_s[j]
                H_all = np.maximum(0.0, X @ W1_s + b1_s) * amj[None, :]
                preds = np.argmax(H_all @ W2j + b2j, axis=1)
                pair_to_idx = {pr: i for i, pr in enumerate(pairs)}
                cb = sum(1 for i in te_idx if preds[i] == ys[j][i] and preds[pair_to_idx[((pairs[i][0] + 1) % p, pairs[i][1])]] == ys[j][pair_to_idx[((pairs[i][0] + 1) % p, pairs[i][1])]])
                flips.append(100.0 * cb / len(te_idx))

            H_new = np.maximum(0.0, X[te_idx] @ W1_s + b1_s)[:, active_mask > 0.5]
            d_mle = sense_nonlinear_manifold(H_new, k=12)["d_intrinsic_mle"] if H_new.shape[1] >= 4 else 0.0
            fb = sense_flux_balance([drv], [max(dis, 1e-9)])
            f_str = " | ".join(f"{names[j][:1]}:{flips[j]:5.1f}%" for j in range(k + 1))
            print(f"  After {names[k]} (alloc={alloc:2d}, free_after={H_dim-cursor:3d}, #20 d_mle={d_mle:4.2f}, #22={fb['regime']}): {f_str}")


# ==============================================================================
# 125.3: SENSE #21 ADAPTIVE VARIANCE-RETAINED UPGRADE + 4D SU(3) & RED-TEAM
# ==============================================================================
def sense_higher_order_synergy_v51(X, Y, Z, ridge=1e-2, var_thresh=0.99, max_cap=12, seed=123):
    """
    Upgraded Sense #21:
    - Fits PCA/SVD strictly on the TRAINING split (zero train/test leakage!)
    - Retains var_thresh (99%) variance up to sample-safe max_d = min(D, max_cap, int(sqrt(N_tr / 3)))
      so 8D su(3) Lie algebra tensors are NOT truncated at 6D, while high-D noise still
      cannot overfit 50/50 held-out cross-validation.
    """
    def prep(arr):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        return a

    Xa, Ya, Za = prep(X), prep(Y), prep(Z)
    N = len(Za)
    if N < 16:
        return {"r2_additive": 0.0, "r2_synergistic": 0.0, "synergy_S3": 0.0, "d_used": (0, 0), "regime": "Insufficient_Samples"}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    mid = N // 2
    tr, te = perm[:mid], perm[mid:]

    # Standardize strictly using training statistics
    def std_split(A):
        mu = np.mean(A[tr], axis=0, keepdims=True)
        sd = np.std(A[tr], axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        return (A[tr] - mu) / sd, (A[te] - mu) / sd

    Xtr, Xte = std_split(Xa)
    Ytr, Yte = std_split(Ya)
    Ztr, Zte = std_split(Za)

    # Sample-safe adaptive dimension cap
    safe_d = max(4, min(max_cap, int(np.sqrt(max(16, len(tr) / 3.0)))))

    def adapt_proj(Atr, Ate):
        if Atr.shape[1] <= safe_d:
            # Still drop exact zero-variance directions
            _, s, vt = np.linalg.svd(Atr, full_matrices=False)
            if len(s) == 0 or s[0] < 1e-12:
                return Atr[:, :1], Ate[:, :1]
            e = np.cumsum(s * s) / np.sum(s * s)
            k = int(np.searchsorted(e, var_thresh) + 1)
            k = max(1, min(k, Atr.shape[1]))
            return Atr @ vt[:k].T, Ate @ vt[:k].T
        _, s, vt = np.linalg.svd(Atr, full_matrices=False)
        e = np.cumsum(s * s) / max(np.sum(s * s), 1e-12)
        k = int(np.searchsorted(e, var_thresh) + 1)
        k = max(1, min(k, safe_d))
        return Atr @ vt[:k].T, Ate @ vt[:k].T

    Xc_tr, Xc_te = adapt_proj(Xtr, Xte)
    Yc_tr, Yc_te = adapt_proj(Ytr, Yte)

    XY_tr = np.einsum("ni,nj->nij", Xc_tr, Yc_tr).reshape(len(tr), -1)
    XY_te = np.einsum("ni,nj->nij", Xc_te, Yc_te).reshape(len(te), -1)

    def cv_r2(F_tr, F_te):
        A_tr = np.hstack([F_tr, np.ones((len(tr), 1))])
        A_te = np.hstack([F_te, np.ones((len(te), 1))])
        d = A_tr.shape[1]
        # Scale ridge mildly with feature count to guard against high-D noise overfitting
        reg = (ridge * max(1.0, d / 10.0)) * np.eye(d)
        reg[-1, -1] = 0.0
        W = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Ztr)
        pred = A_te @ W
        ss_res = float(np.sum((Zte - pred) ** 2))
        ss_tot = float(np.sum((Zte - np.mean(Zte, axis=0, keepdims=True)) ** 2))
        return max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))

    r2_add = cv_r2(np.hstack([Xc_tr, Yc_tr]), np.hstack([Xc_te, Yc_te]))
    r2_syn = cv_r2(np.hstack([Xc_tr, Yc_tr, XY_tr]), np.hstack([Xc_te, Yc_te, XY_te]))
    s3 = max(0.0, r2_syn - r2_add)
    regime = "Strong_3Way_Synergy" if s3 >= 0.25 else ("Additive_Pairwise_Dominated" if r2_add >= 0.25 else "Independent_or_Null")
    return {
        "r2_additive": round(r2_add, 4),
        "r2_synergistic": round(r2_syn, 4),
        "synergy_S3": round(s3, 4),
        "d_used": (Xc_tr.shape[1], Yc_tr.shape[1]),
        "regime": regime,
    }


def random_su3_algebra(rng, n_samples, scale=0.5):
    """Generate exact traceless Hermitian 3x3 su(3) matrices (8 real Gell-Mann generators)."""
    # 8 Gell-Mann basis matrices
    g = np.zeros((8, 3, 3), dtype=np.complex128)
    g[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    g[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
    g[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
    g[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
    g[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
    g[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    g[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
    g[7] = np.diag([1, 1, -2]) / np.sqrt(3.0)
    coeffs = rng.normal(0, scale, (n_samples, 8))
    return np.einsum("ni,ijk->njk", coeffs, g)


def run_125_3():
    print("\n" + "=" * 78)
    print("125.3: SENSE #21 ADAPTIVE PROJECTION UPGRADE — RED-TEAM + 4D SU(3) VERIFICATION")
    print("=" * 78)
    rng = np.random.default_rng(1253)

    # 1. Adversarial Red-Team Traps (XOR, Sum, High-D Noise)
    N = 600
    x1 = rng.choice([-1.0, 1.0], size=(N, 1))
    y1 = rng.choice([-1.0, 1.0], size=(N, 1))
    z_xor = x1 * y1
    z_sum = x1 + y1
    xn = rng.normal(0, 1, (N, 12))
    yn = rng.normal(0, 1, (N, 12))
    zn = rng.normal(0, 1, (N, 4))

    for name, X, Y, Z in [("XOR", x1, y1, z_xor), ("Sum", x1, y1, z_sum), ("High-D Noise (12D)", xn, yn, zn)]:
        old = sense_higher_order_synergy(X, Y, Z)
        new = sense_higher_order_synergy_v51(X, Y, Z)
        print(f"  Trap {name:20s} | Old S3={old['synergy_S3']:.4f} ({old['regime']}) | New S3={new['synergy_S3']:.4f} d={new['d_used']} ({new['regime']})")

    # 2. Exact 4D SU(3) (E, B) -> i[B, E] in 18D real/imag embedding (where old max_d=6 failed!)
    E = random_su3_algebra(rng, 600, scale=0.6)
    B = random_su3_algebra(rng, 600, scale=0.6)
    C = 1j * (np.einsum("nij,njk->nik", B, E) - np.einsum("nij,njk->nik", E, B))

    def to_18d(M):
        return np.hstack([M.real.reshape(len(M), 9), M.imag.reshape(len(M), 9)])

    E18, B18, C18 = to_18d(E), to_18d(B), to_18d(C)
    old_su3 = sense_higher_order_synergy(E18, B18, C18)
    new_su3 = sense_higher_order_synergy_v51(E18, B18, C18)
    print(f"\n  4D SU(3) 18D (E,B)->i[B,E] | Old(cap=6) S3={old_su3['synergy_S3']:.4f} ({old_su3['regime']})")
    print(f"                             | New(adapt) S3={new_su3['synergy_S3']:.4f} d={new_su3['d_used']} ({new_su3['regime']})")

    # 3. 3D NS 9D (S, Omega) -> [Omega, S]
    A = rng.normal(0, 1, (600, 3, 3))
    S = 0.5 * (A + np.swapaxes(A, 1, 2))
    Om = 0.5 * (A - np.swapaxes(A, 1, 2))
    Comm = np.einsum("nij,njk->nik", Om, S) - np.einsum("nij,njk->nik", S, Om)
    old_ns = sense_higher_order_synergy(S.reshape(600, 9), Om.reshape(600, 9), Comm.reshape(600, 9))
    new_ns = sense_higher_order_synergy_v51(S.reshape(600, 9), Om.reshape(600, 9), Comm.reshape(600, 9))
    print(f"  3D NS 9D (S,Om)->[Om,S]    | Old(cap=6) S3={old_ns['synergy_S3']:.4f} | New(adapt) S3={new_ns['synergy_S3']:.4f} d={new_ns['d_used']}")


if __name__ == "__main__":
    t0 = time.time()
    run_125_1()
    run_125_2()
    run_125_3()
    print(f"\nPass 125 complete in {time.time() - t0:.2f}s.")
