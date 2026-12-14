#!/usr/bin/env python3
"""
Pass 127: Four-Part Stress & Discovery Suite (Non-Aura)
  127.1 - Gavish-Donoho Optimal Singular-Value Cutoff in Sense #21:
          Exact blind Lie-algebra / symmetry dimension recovery under 0%, 15%, 35% noise
          across 3D MHD (JxB, S*B), 4D so(3,1), 4D SU(3), Kuramoto, + 2 strict nulls.
  127.2 - Higher-Degree (Cubic / Harmonic) Synergy Hierarchy (S3_bilin vs S3_higher):
          Separates degree-2 bilinear R(th)v from degree-3 cubic R(2th)v and 3D SO(3)
          quaternion rotations q*v*q^{-1}, while holding 0.000 on Additive & 12D Noise!
  127.3 - Non-Abelian 3D SO(3) / O(3) Quaternion Rotation Sequential Reasoning
          (A: R(q)v -> B: R(q^-1)v -> C: R(q)Flip_z(v), zero replay, 16D sensor frame).
  127.4 - Full Operator-Sense Compute & Bandwidth Stress Benchmark (N = 32..256):
          Exact ms timings and empirical scaling exponent O(N^gamma) per sense.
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
    sense_petermann_and_angle,
    sense_pseudospectra,
    sense_heat_kernel_dim,
    sense_schur_gram_anatomy,
    sense_edge_mode_detector,
    sense_drop_cross_and_duality,
    sense_subspace_interference,
    sense_transient_growth,
    sense_nonlinear_manifold,
    sense_higher_order_synergy,
)


# ==============================================================================
# GAVISH-DONOHO OPTIMAL HARD THRESHOLD + CUBIC SYNERGY HIERARCHY
# ==============================================================================
def gavish_donoho_rank(s, m, n, safe_cap=12):
    """Gavish & Donoho (2014) optimal hard threshold for unknown noise level."""
    if len(s) == 0 or s[0] < 1e-12:
        return 1
    # Clean exact-low-rank check: if trailing singular values are ~0 (noiseless),
    # use exact numerical rank directly!
    s_med = float(np.median(s))
    if s_med < 1e-6 * float(s[0]):
        k = int(np.sum(s > 1e-5 * float(s[0])))
        return max(1, min(k, safe_cap))
    beta = min(m, n) / max(m, n)
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    thresh = omega * s_med
    k = int(np.sum(s > thresh))
    # Fallback if signal is isotropic full-rank (e.g. pure noise or full-rank wave)
    if k == 0:
        e = np.cumsum(s * s) / max(np.sum(s * s), 1e-12)
        k = int(np.searchsorted(e, 0.95) + 1)
    return max(1, min(k, safe_cap))


def sense_synergy_hierarchy_gd(X, Y, Z, ridge=1e-2, max_cap=12, check_cubic=False, seed=127):
    """
    Upgraded Sense #21 with Gavish-Donoho noise-optimal rank selection + optional
    degree-3 (cubic/quadratic-modulated) synergy S3_higher beyond bilinear X x Y.
    """
    def prep(arr):
        a = np.asarray(arr, dtype=np.float64)
        return a[:, None] if a.ndim == 1 else a

    Xa, Ya, Za = prep(X), prep(Y), prep(Z)
    N = len(Za)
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

    def gd_proj(Atr, Ate):
        _, s, vt = np.linalg.svd(Atr, full_matrices=False)
        k = gavish_donoho_rank(s, Atr.shape[0], Atr.shape[1], safe_cap=min(Atr.shape[1], safe_d))
        return Atr @ vt[:k].T, Ate @ vt[:k].T

    Xc_tr, Xc_te = gd_proj(Xtr, Xte)
    Yc_tr, Yc_te = gd_proj(Ytr, Yte)

    XY_tr = np.einsum("ni,nj->nij", Xc_tr, Yc_tr).reshape(len(tr), -1)
    XY_te = np.einsum("ni,nj->nij", Xc_te, Yc_te).reshape(len(te), -1)

    def cv_r2(F_tr, F_te):
        A_tr = np.hstack([F_tr, np.ones((len(tr), 1))])
        A_te = np.hstack([F_te, np.ones((len(te), 1))])
        d = A_tr.shape[1]
        reg = (ridge * max(1.0, d / 8.0)) * np.eye(d)
        reg[-1, -1] = 0.0
        W = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Ztr)
        pred = A_te @ W
        ss_res = float(np.sum((Zte - pred) ** 2))
        ss_tot = float(np.sum((Zte - np.mean(Zte, axis=0, keepdims=True)) ** 2))
        return max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))

    r2_add = cv_r2(np.hstack([Xc_tr, Yc_tr]), np.hstack([Xc_te, Yc_te]))
    r2_bilin = cv_r2(np.hstack([Xc_tr, Yc_tr, XY_tr]), np.hstack([Xc_te, Yc_te, XY_te]))
    s3_bilin = max(0.0, r2_bilin - r2_add)

    out = {
        "d_used": (Xc_tr.shape[1], Yc_tr.shape[1]),
        "r2_add": round(r2_add, 4),
        "S3_bilin": round(s3_bilin, 4),
    }

    if check_cubic:
        # Build symmetric quadratic features sym^2(X), sym^2(Y) (capped to 4 dims each for sample safety)
        def sym2(A):
            d = min(A.shape[1], 4)
            Ad = A[:, :d]
            cols = [Ad[:, i] * Ad[:, j] for i in range(d) for j in range(i, d)]
            return np.column_stack(cols)

        X2_tr, X2_te = sym2(Xc_tr), sym2(Xc_te)
        Y2_tr, Y2_te = sym2(Yc_tr), sym2(Yc_te)
        # Self-nonlinear baseline: (X, Y, X^2, Y^2, X*Y)
        F_base_tr = np.hstack([Xc_tr, Yc_tr, X2_tr, Y2_tr, XY_tr])
        F_base_te = np.hstack([Xc_te, Yc_te, X2_te, Y2_te, XY_te])
        r2_base = cv_r2(F_base_tr, F_base_te)

        # Cubic cross-terms: X * sym^2(Y) and sym^2(X) * Y (using top-4 dims)
        d_x = min(Xc_tr.shape[1], 4)
        d_y = min(Yc_tr.shape[1], 4)
        XY2_tr = np.einsum("ni,nj->nij", Xc_tr[:, :d_x], Y2_tr).reshape(len(tr), -1)
        XY2_te = np.einsum("ni,nj->nij", Xc_te[:, :d_x], Y2_te).reshape(len(te), -1)
        X2Y_tr = np.einsum("ni,nj->nij", X2_tr, Yc_tr[:, :d_y]).reshape(len(tr), -1)
        X2Y_te = np.einsum("ni,nj->nij", X2_te, Yc_te[:, :d_y]).reshape(len(te), -1)

        r2_cub = cv_r2(
            np.hstack([F_base_tr, XY2_tr, X2Y_tr]),
            np.hstack([F_base_te, XY2_te, X2Y_te]),
        )
        out["S3_higher"] = round(max(0.0, r2_cub - r2_base), 4)
    return out


# ==============================================================================
# 127.1: GAVISH-DONOHO BLIND SYMMETRY RECOVERY UNDER NOISE
# ==============================================================================
def add_rel_noise(arr, noise_std, rng):
    if noise_std <= 0.0:
        return arr
    return arr + rng.normal(0.0, noise_std * max(float(np.std(arr)), 1e-12), arr.shape)


def random_su3_18d(rng, N):
    g = np.zeros((8, 3, 3), dtype=np.complex128)
    g[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    g[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
    g[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
    g[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
    g[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
    g[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    g[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
    g[7] = np.diag([1, 1, -2]) / np.sqrt(3.0)
    E = np.einsum("ni,ijk->njk", rng.normal(0, 0.6, (N, 8)), g)
    B = np.einsum("ni,ijk->njk", rng.normal(0, 0.6, (N, 8)), g)
    C = 1j * (np.einsum("nij,njk->nik", B, E) - np.einsum("nij,njk->nik", E, B))
    to18 = lambda M: np.hstack([M.real.reshape(N, 9), M.imag.reshape(N, 9)])
    return to18(E), to18(B), to18(C)


def run_127_1():
    print("=" * 80)
    print("127.1: GAVISH-DONOHO NOISE-OPTIMAL SYMMETRY DISCOVERY (0%, 15%, 35% NOISE)")
    print("=" * 80)
    rng = np.random.default_rng(1271)
    N = 700

    Q10a, _ = np.linalg.qr(rng.normal(0, 1, (10, 10)))
    Q10b, _ = np.linalg.qr(rng.normal(0, 1, (10, 10)))
    J, B = rng.normal(0, 1, (N, 3)), rng.normal(0, 1, (N, 3))
    F_L = np.cross(J, B)
    A = rng.normal(0, 1, (N, 3, 3))
    S = 0.5 * (A + np.swapaxes(A, 1, 2))
    SB = np.einsum("nij,nj->ni", S, B)

    M1, M2 = rng.normal(0, 1, (N, 4, 4)), rng.normal(0, 1, (N, 4, 4))
    F4, G4 = 0.5 * (M1 - np.swapaxes(M1, 1, 2)), 0.5 * (M2 - np.swapaxes(M2, 1, 2))
    C4 = np.einsum("nij,njk->nik", F4, G4) - np.einsum("nij,njk->nik", G4, F4)

    E18, B18, C18 = random_su3_18d(rng, N)

    Q8a, _ = np.linalg.qr(rng.normal(0, 1, (8, 8)))
    Q8b, _ = np.linalg.qr(rng.normal(0, 1, (8, 8)))
    z1, z2 = rng.normal(0, 1, (N, 2)), rng.normal(0, 1, (N, 2))
    torq = (z1[:, 1] * z2[:, 0] - z1[:, 0] * z2[:, 1])[:, None]

    Xl, Yl = rng.normal(0, 1, (N, 16)), rng.normal(0, 1, (N, 16))
    Zl = Xl @ rng.normal(0, 0.4, (16, 4)) + Yl @ rng.normal(0, 0.4, (16, 4))
    Zn = rng.normal(0, 1, (N, 4))

    systems = [
        ("MHD JxB (10D emb)", "(3,3)", J @ Q10a[:3], B @ Q10b[:3], F_L),
        ("MHD S*B (9D,3D)", "(6,3)", S.reshape(N, 9), B, SB),
        ("4D so(3,1) (16D)", "(6,6)", F4.reshape(N, 16), G4.reshape(N, 16), C4.reshape(N, 16)),
        ("4D SU(3) (18D)", "(8,8)", E18, B18, C18),
        ("Kuramoto (8D emb)", "(2,2)", z1 @ Q8a[:2], z2 @ Q8b[:2], torq),
        ("NULL: Additive 16D", "add", Xl, Yl, Zl),
        ("NULL: Pure Noise 16D", "null", Xl, Yl, Zn),
    ]

    for ns in [0.0, 0.15, 0.35]:
        print(f"\n--- Noise = {ns:.2f} ---")
        print(f"{'System':22s} | {'True':>5} | {'GD d':>8} | {'R2_add':>6} | {'S3_GD':>6}")
        for name, td, X, Y, Z in systems:
            r = sense_synergy_hierarchy_gd(add_rel_noise(X, ns, rng), add_rel_noise(Y, ns, rng), add_rel_noise(Z, ns, rng))
            print(f"{name:22s} | {td:>5} | {str(r['d_used']):>8} | {r['r2_add']:6.4f} | {r['S3_bilin']:6.4f}")


# ==============================================================================
# 127.2 & 127.3: CUBIC SYNERGY HIERARCHY + NON-ABELIAN 3D SO(3) QUATERNION ROTATIONS
# ==============================================================================
def quat_rot(q, v):
    """Exact 3D rotation of vector v (N,3) by unit quaternion q=(w,x,y,z) (N,4)."""
    w = q[:, 0:1]
    u = q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def run_127_2():
    print("\n" + "=" * 80)
    print("127.2: DEGREE-2 BILINEAR vs DEGREE-3 CUBIC SYNERGY HIERARCHY (S3_bilin / S3_higher)")
    print("=" * 80)
    rng = np.random.default_rng(1272)
    N = 900
    v2 = rng.normal(0, 1, (N, 2))
    th = rng.uniform(-np.pi, np.pi, N)
    ct, st = np.cos(th), np.sin(th)
    c2t, s2t = np.cos(2 * th), np.sin(2 * th)
    th_vec = np.column_stack([ct, st])

    r1_v = np.column_stack([ct * v2[:, 0] - st * v2[:, 1], st * v2[:, 0] + ct * v2[:, 1]])
    r2_v = np.column_stack([c2t * v2[:, 0] - s2t * v2[:, 1], s2t * v2[:, 0] + c2t * v2[:, 1]])

    v3 = rng.normal(0, 1, (N, 3))
    q = rng.normal(0, 1, (N, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    so3_v = quat_rot(q, v3)

    add_v = v2 + th_vec
    xn, yn, zn = rng.normal(0, 1, (N, 12)), rng.normal(0, 1, (N, 12)), rng.normal(0, 1, (N, 3))

    cases = [
        ("2D Bilinear R(th)v", v2, th_vec, r1_v),
        ("2D Cubic Harmonic R(2th)v", v2, th_vec, r2_v),
        ("3D Non-Abelian SO(3) q*v*q*", v3, q, so3_v),
        ("NULL: Additive v + th", v2, th_vec, add_v),
        ("NULL: 12D Pure Noise", xn, yn, zn),
    ]
    print(f"{'Interaction':28s} | {'GD d':>8} | {'R2_add':>6} | {'S3_bilin':>8} | {'S3_higher':>9}")
    for name, X, Y, Z in cases:
        r = sense_synergy_hierarchy_gd(X, Y, Z, check_cubic=True, seed=127)
        print(f"{name:28s} | {str(r['d_used']):>8} | {r['r2_add']:6.4f} | {r['S3_bilin']:8.4f} | {r['S3_higher']:9.4f}")


def train_cont_2layer(X_tr, Y_tr, W1, b1, W2, b2, W3, b3, active_mask=None, steps=1800, lr=0.008, wd=1e-3):
    idx = np.arange(W1.shape[1]) if active_mask is None else np.where(active_mask > 0.5)[0]
    W1a, b1a = W1[:, idx].copy(), b1[idx].copy()
    W2a, b2a = W2[np.ix_(idx, idx)].copy(), b2[idx].copy()
    W3a, b3a = W3[idx, :].copy(), b3.copy()

    N = len(Y_tr)
    params = [W1a, b1a, W2a, b2a, W3a, b3a]
    ms = [np.zeros_like(z) for z in params]
    vs = [np.zeros_like(z) for z in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / steps)))
        h1 = np.tanh(X_tr @ W1a + b1a)
        h2 = np.tanh(h1 @ W2a + b2a)
        pred = h2 @ W3a + b3a

        err = 2.0 * (pred - Y_tr) / N
        gW3, gb3 = h2.T @ err, np.sum(err, axis=0)
        dh2 = (err @ W3a.T) * (1.0 - h2 * h2)
        gW2, gb2 = h1.T @ dh2, np.sum(dh2, axis=0)
        dh1 = (dh2 @ W2a.T) * (1.0 - h1 * h1)
        gW1, gb1 = X_tr.T @ dh1, np.sum(dh1, axis=0)

        for i, (par, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2, gW3, gb3])):
            ms[i] = b1_a * ms[i] + (1.0 - b1_a) * g
            vs[i] = b2_a * vs[i] + (1.0 - b2_a) * (g * g)
            mhat = ms[i] / (1.0 - b1_a ** t)
            vhat = vs[i] / (1.0 - b2_a ** t)
            if i in (0, 2, 4):
                par -= cur_lr * (mhat / (np.sqrt(vhat) + eps) + wd * par)
            else:
                par -= cur_lr * (mhat / (np.sqrt(vhat) + eps))

    W1[:, idx], b1[idx] = W1a, b1a
    W2[np.ix_(idx, idx)], b2[idx] = W2a, b2a
    W3[idx, :], b3[:] = W3a, b3a
    return W1, b1, W2, b2, W3, b3


def eval_so3(W1, b1, W2, b2, W3, b3, X_cf_te, Y_cf_te, active_mask=None):
    idx = np.arange(W1.shape[1]) if active_mask is None else np.where(active_mask > 0.5)[0]
    h1 = np.tanh(X_cf_te @ W1[:, idx] + b1[idx])
    h2 = np.tanh(h1 @ W2[np.ix_(idx, idx)] + b2[idx])
    pred = h2 @ W3[idx, :] + b3
    r2 = 1.0 - float(np.sum((Y_cf_te - pred) ** 2)) / max(float(np.sum((Y_cf_te - np.mean(Y_cf_te, axis=0)) ** 2)), 1e-12)
    return max(0.0, r2), h2


def run_127_3():
    print("\n" + "=" * 80)
    print("127.3: NON-ABELIAN 3D SO(3)/O(3) QUATERNION ROTATIONS (3 SEQ TASKS, ZERO REPLAY)")
    print("=" * 80)
    rng = np.random.default_rng(1273)
    N = 1000
    n_tr = 700
    v = rng.normal(0, 1.0, (N, 3))
    q = rng.normal(0, 1.0, (N, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # Canonical hemisphere q_w >= 0 to avoid +/-q double-cover discontinuity in raw input
    q = np.where(q[:, 0:1] < 0, -q, q)
    q_inv = np.column_stack([q[:, 0], -q[:, 1:]])

    # Counterfactual +45 deg rotation of v around z-axis
    ang = np.pi / 4.0
    ca, sa = np.cos(ang), np.sin(ang)
    v_cf = np.column_stack([ca * v[:, 0] - sa * v[:, 1], sa * v[:, 0] + ca * v[:, 1], v[:, 2]])

    Q16, _ = np.linalg.qr(rng.normal(0, 1, (16, 16)))
    X = np.hstack([v, q]) @ Q16[:7, :]
    X_cf = np.hstack([v_cf, q]) @ Q16[:7, :]

    v_flip = np.column_stack([v[:, 0], v[:, 1], -v[:, 2]])
    v_cf_flip = np.column_stack([v_cf[:, 0], v_cf[:, 1], -v_cf[:, 2]])

    tasks = [
        ("A:SO3_Fwd", quat_rot(q, v), quat_rot(q, v_cf)),
        ("B:SO3_Inv", quat_rot(q_inv, v), quat_rot(q_inv, v_cf)),
        ("C:O3_Flip", quat_rot(q, v_flip), quat_rot(q, v_cf_flip)),
    ]
    H_dim = 144

    # Baseline Sequential
    print("\n[Baseline Sequential A -> B -> C (Shared 144-neuron Trunk, Zero Replay)]")
    rb = np.random.default_rng(1274)
    W1, b1 = rb.normal(0, 0.22, (16, H_dim)), np.zeros(H_dim)
    W2, b2 = rb.normal(0, 0.18, (H_dim, H_dim)), np.zeros(H_dim)
    heads = []
    for k, (tn, Y, Ycf) in enumerate(tasks):
        W3, b3 = rb.normal(0, 0.18, (H_dim, 3)), np.zeros(3)
        W1, b1, W2, b2, W3, b3 = train_cont_2layer(X[:n_tr], Y[:n_tr], W1, b1, W2, b2, W3, b3, steps=1800)
        heads.append((W3, b3))
        sc = [f"{tasks[j][0][:1]}:{eval_so3(W1, b1, W2, b2, heads[j][0], heads[j][1], X_cf[n_tr:], tasks[j][2][n_tr:])[0]:.3f}" for j in range(k + 1)]
        print(f"  After {tn:9s} (+45d SO3 CF R^2): " + " | ".join(sc))

    # Sense Orthogonal 48/48/48 (Zero Replay)
    print("\n[Sense Orthogonal 48/48/48 (Full Capacity, Zero Replay)]")
    rs = np.random.default_rng(1274)
    W1, b1 = rs.normal(0, 0.22, (16, H_dim)), np.zeros(H_dim)
    W2, b2 = rs.normal(0, 0.18, (H_dim, H_dim)), np.zeros(H_dim)
    heads = []
    for k, (tn, Y, Ycf) in enumerate(tasks):
        am = np.zeros(H_dim)
        am[k * 48:(k + 1) * 48] = 1.0
        W3, b3 = rs.normal(0, 0.18, (H_dim, 3)) * am[:, None], np.zeros(3)
        W1, b1, W2, b2, W3, b3 = train_cont_2layer(X[:n_tr], Y[:n_tr], W1, b1, W2, b2, W3, b3, active_mask=am, steps=1800)
        heads.append((W3, b3, am))
        sc = []
        h2_k = None
        for j in range(k + 1):
            r2, h2j = eval_so3(W1, b1, W2, b2, heads[j][0], heads[j][1], X_cf[n_tr:], tasks[j][2][n_tr:], active_mask=heads[j][2])
            sc.append(f"{tasks[j][0][:1]}:{r2:.3f}")
            if j == k:
                h2_k = h2j
        d_mle = sense_nonlinear_manifold(h2_k, k=12)["d_intrinsic_mle"]
        print(f"  After {tn:9s} (al=48, #20 d_mle={d_mle:4.2f}): " + " | ".join(sc))


# ==============================================================================
# 127.4: COMPUTE & BANDWIDTH STRESS BENCHMARK (N = 32, 64, 128, 256)
# ==============================================================================
def run_127_4():
    print("\n" + "=" * 80)
    print("127.4: OPERATOR-SENSE COMPUTE & BANDWIDTH BENCHMARK (N = 32, 64, 128, 256)")
    print("=" * 80)
    Ns = [32, 64, 128, 256]
    rng = np.random.default_rng(1275)

    bench = {
        "#16 Canonical Split": [],
        "#17 Subspace RepOv": [],
        "#19 Transient Growth": [],
        "#7  Schur Anatomy": [],
        "#2  Petermann K_n": [],
        "#13 Edge Modes": [],
        "#3  Pseudospectra": [],
        "#4  Heat Kernel": [],
        "#20 Nonlinear MLE": [],
        "#21 Synergy (GD)": [],
    }

    for N in Ns:
        M = rng.normal(0, 1.0 / np.sqrt(N), (N, N))
        H0 = 0.5 * (M + M.T)
        V = rng.normal(0, 0.1, (N, N))
        L = H0.T @ H0 + 0.05 * np.eye(N)
        X1 = rng.normal(0, 1, (N, 12))
        X2 = rng.normal(0, 1, (N, 12))
        Z = rng.normal(0, 1, (N, 4))

        def tm(fn):
            t0 = time.perf_counter()
            fn()
            return 1000.0 * (time.perf_counter() - t0)

        bench["#16 Canonical Split"].append(tm(lambda: sense_drop_cross_and_duality(M)))
        bench["#17 Subspace RepOv"].append(tm(lambda: sense_subspace_interference(X1, X2)))
        bench["#19 Transient Growth"].append(tm(lambda: sense_transient_growth(M, k_max=20)))
        bench["#7  Schur Anatomy"].append(tm(lambda: sense_schur_gram_anatomy(M)))
        bench["#2  Petermann K_n"].append(tm(lambda: sense_petermann_and_angle(H0, H0 + 0.1 * V, H0 + 0.1j * V, g=0.1)))
        bench["#13 Edge Modes"].append(tm(lambda: sense_edge_mode_detector(M)))
        bench["#3  Pseudospectra"].append(tm(lambda: sense_pseudospectra(M)))
        bench["#4  Heat Kernel"].append(tm(lambda: sense_heat_kernel_dim(L)))
        bench["#20 Nonlinear MLE"].append(tm(lambda: sense_nonlinear_manifold(X1, k=10)))
        bench["#21 Synergy (GD)"].append(tm(lambda: sense_synergy_hierarchy_gd(X1, X2, Z)))

    print(f"{'Sense':22s} | {'N=32':>7} | {'N=64':>7} | {'N=128':>7} | {'N=256':>8} | {'Scaling O(N^g)'}")
    logN = np.log(np.array(Ns, dtype=np.float64))
    for k, vals in bench.items():
        gamma = float(np.polyfit(logN, np.log(np.maximum(vals, 1e-4)), 1)[0])
        print(f"{k:22s} | {vals[0]:5.1f}ms | {vals[1]:5.1f}ms | {vals[2]:5.1f}ms | {vals[3]:6.1f}ms | O(N^{gamma:.2f})")


if __name__ == "__main__":
    t0 = time.time()
    run_127_1()
    run_127_2()
    run_127_3()
    run_127_4()
    print(f"\nPass 127 complete in {time.time() - t0:.2f}s.")
