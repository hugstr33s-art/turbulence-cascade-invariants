#!/usr/bin/env python3
"""
Pass 126: Two New Frontier Explorations (Non-Aura)
  126.1 - Blind Symmetry & Coupling Discovery Under Noise (Sense #21 + Sense #20):
          3D MHD Lorentz force (J x B) & stretching (S B), 4D Relativistic so(3,1)
          Lie bracket [F, G] in 16D, Coupled Kuramoto/Stuart-Landau oscillators,
          plus strict Additive & Pure-Noise adversarial nulls across SNR=0.0, 0.15, 0.35.
  126.2 - Pushing Domain #8 Beyond Modular Arithmetic into Continuous O(2)/SO(2)
          Geometric Reasoning (3 sequential continuous tasks A->B->C, zero replay):
          Task A: R(theta) v (proper rotation), Task B: R(theta) Flip(v) (improper O(2)),
          Task C: R(2*theta) v (harmonic composition) in a 16D rotated sensor frame.
          Measures held-out R^2, strict continuous equivariance error, forgetting,
          Sense #20 d_mle capacity floor, and Sense #21 hidden-layer synergy S3!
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
    sense_higher_order_synergy,
    sense_nonlinear_manifold,
    sense_subspace_interference,
)


# ==============================================================================
# 126.1: BLIND SYMMETRY & COUPLING DISCOVERY UNDER NOISE
# ==============================================================================
def add_rel_noise(arr, noise_std, rng):
    if noise_std <= 0.0:
        return arr
    scale = np.std(arr)
    return arr + rng.normal(0.0, noise_std * max(scale, 1e-12), arr.shape)


def run_126_1():
    print("=" * 80)
    print("126.1: BLIND SYMMETRY & COUPLING DISCOVERY UNDER NOISE (SENSE #21 + #20)")
    print("=" * 80)
    rng = np.random.default_rng(1261)
    N = 700

    # 1. 3D MHD Lorentz Force: F_L = J x B (3D x 3D -> 3D, embedded in 10D random orthogonal frame)
    Q10_a, _ = np.linalg.qr(rng.normal(0, 1, (10, 10)))
    Q10_b, _ = np.linalg.qr(rng.normal(0, 1, (10, 10)))
    J = rng.normal(0, 1, (N, 3))
    B = rng.normal(0, 1, (N, 3))
    F_L = np.cross(J, B)
    J_emb = J @ Q10_a[:3, :]
    B_emb = B @ Q10_b[:3, :]

    # 2. 3D MHD Magnetic Stretching: S @ B (6D symmetric 3x3 -> 9D, B in 3D -> 3D)
    A = rng.normal(0, 1, (N, 3, 3))
    S = 0.5 * (A + np.swapaxes(A, 1, 2))
    SB = np.einsum("nij,nj->ni", S, B)
    S_flat = S.reshape(N, 9)

    # 3. 4D Relativistic Lorentz Algebra so(3,1): antisymmetric 4x4 in 16D -> [F, G]
    # True intrinsic dimension of so(3,1) is 6 (3 boosts + 3 rotations)
    def rand_so31(n):
        M = rng.normal(0, 1, (n, 4, 4))
        return 0.5 * (M - np.swapaxes(M, 1, 2))

    F4 = rand_so31(N)
    G4 = rand_so31(N)
    Comm4 = np.einsum("nij,njk->nik", F4, G4) - np.einsum("nij,njk->nik", G4, F4)
    F16, G16, C16 = F4.reshape(N, 16), G4.reshape(N, 16), Comm4.reshape(N, 16)

    # 4. Coupled Stuart-Landau / Kuramoto Oscillators in 8D sensor space: Im(z1 * conj(z2))
    Q8_a, _ = np.linalg.qr(rng.normal(0, 1, (8, 8)))
    Q8_b, _ = np.linalg.qr(rng.normal(0, 1, (8, 8)))
    z1 = rng.normal(0, 1, (N, 2))
    z2 = rng.normal(0, 1, (N, 2))
    torque = (z1[:, 1] * z2[:, 0] - z1[:, 0] * z2[:, 1])[:, None]
    z1_emb = z1 @ Q8_a[:2, :]
    z2_emb = z2 @ Q8_b[:2, :]

    # 5. Adversarial Null A: Pure Additive Linear Wave Superposition in 16D
    X_lin = rng.normal(0, 1, (N, 16))
    Y_lin = rng.normal(0, 1, (N, 16))
    W_x = rng.normal(0, 0.4, (16, 4))
    W_y = rng.normal(0, 0.4, (16, 4))
    Z_lin = X_lin @ W_x + Y_lin @ W_y

    # 6. Adversarial Null B: Pure Uncoupled 16D Noise
    Z_noi = rng.normal(0, 1, (N, 4))

    systems = [
        ("MHD Lorentz JxB (10D emb)", "(3,3)", J_emb, B_emb, F_L),
        ("MHD Stretch S*B (9D,3D)", "(6,3)", S_flat, B, SB),
        ("4D so(3,1) [F,G] (16D)", "(6,6)", F16, G16, C16),
        ("Kuramoto Torque (8D emb)", "(2,2)", z1_emb, z2_emb, torque),
        ("NULL: Additive 16D Wave", "add", X_lin, Y_lin, Z_lin),
        ("NULL: Pure 16D Noise", "null", X_lin, Y_lin, Z_noi),
    ]

    for noise_std in [0.0, 0.15, 0.35]:
        print(f"\n--- Measurement Noise SNR Level: noise_std = {noise_std:.2f} ---")
        print(f"{'System':26s} | {'True d':>6} | {'Disc d':>7} | {'R2_add':>6} | {'S3':>6} | {'Regime'}")
        for name, true_d, X, Y, Z in systems:
            Xn = add_rel_noise(X, noise_std, rng)
            Yn = add_rel_noise(Y, noise_std, rng)
            Zn = add_rel_noise(Z, noise_std, rng)
            # Use slightly lower variance threshold (0.95) when noisy so noise floor isn't included as signal dims
            vt = 0.99 if noise_std == 0.0 else 0.90
            res = sense_higher_order_synergy(Xn, Yn, Zn, var_thresh=vt, seed=126)
            print(f"{name:26s} | {true_d:>6} | {str(res['d_used']):>7} | {res['r2_additive']:6.4f} | {res['synergy_S3']:6.4f} | {res['regime']}")


# ==============================================================================
# 126.2: CONTINUOUS O(2)/SO(2) GEOMETRIC REASONING (3 SEQUENTIAL TASKS, ZERO REPLAY)
# ==============================================================================
def make_continuous_o2_data(N=800, emb_dim=16, seed=1262):
    """Generate continuous (v, theta) pairs embedded in an orthogonal 16D sensor frame."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1.0, (N, 2))
    theta = rng.uniform(-np.pi, np.pi, N)
    ct, st = np.cos(theta), np.sin(theta)
    c2t, s2t = np.cos(2 * theta), np.sin(2 * theta)

    raw_in = np.column_stack([v[:, 0], v[:, 1], ct, st])  # (N, 4)
    Q, _ = np.linalg.qr(rng.normal(0, 1, (emb_dim, emb_dim)))
    X = raw_in @ Q[:4, :]  # (N, 16) rotated continuous embedding

    # Also build exact +30 deg counterfactual input (v rotated by +30 deg, same theta)
    phi = np.pi / 6.0
    cp, sp = np.cos(phi), np.sin(phi)
    v_rot = np.column_stack([cp * v[:, 0] - sp * v[:, 1], sp * v[:, 0] + cp * v[:, 1]])
    X_cf = np.column_stack([v_rot[:, 0], v_rot[:, 1], ct, st]) @ Q[:4, :]

    # Task A: Proper rotation R(theta) v  (equivariant: R(+30) out)
    yA = np.column_stack([ct * v[:, 0] - st * v[:, 1], st * v[:, 0] + ct * v[:, 1]])
    yA_cf = np.column_stack([ct * v_rot[:, 0] - st * v_rot[:, 1], st * v_rot[:, 0] + ct * v_rot[:, 1]])

    # Task B: Improper O(2) reflection-rotation R(theta) Flip(v) (Flip: (x, -y))
    yB = np.column_stack([ct * v[:, 0] + st * v[:, 1], st * v[:, 0] - ct * v[:, 1]])
    yB_cf = np.column_stack([ct * v_rot[:, 0] + st * v_rot[:, 1], st * v_rot[:, 0] - ct * v_rot[:, 1]])

    # Task C: Nonlinear harmonic rotation R(2*theta) v
    yC = np.column_stack([c2t * v[:, 0] - s2t * v[:, 1], s2t * v[:, 0] + c2t * v[:, 1]])
    yC_cf = np.column_stack([c2t * v_rot[:, 0] - s2t * v_rot[:, 1], s2t * v_rot[:, 0] + c2t * v_rot[:, 1]])

    return X, X_cf, v, np.column_stack([ct, st]), [("A:R(th)v", yA, yA_cf), ("B:O(2)Flip", yB, yB_cf), ("C:R(2th)v", yC, yC_cf)]


def train_cont_2layer(X_tr, Y_tr, W1, b1, W2, b2, W3, b3, active_mask=None, steps=1800, lr=0.008, wd=1e-3):
    """Pure-NumPy AdamW MSE trainer on full network or exact orthogonal neuron slice."""
    if active_mask is None:
        idx = np.arange(W1.shape[1])
    else:
        idx = np.where(active_mask > 0.5)[0]

    W1a = W1[:, idx].copy()
    b1a = b1[idx].copy()
    W2a = W2[np.ix_(idx, idx)].copy()
    b2a = b2[idx].copy()
    W3a = W3[idx, :].copy()
    b3a = b3.copy()

    N = len(Y_tr)
    params = [W1a, b1a, W2a, b2a, W3a, b3a]
    ms = [np.zeros_like(z) for z in params]
    vs = [np.zeros_like(z) for z in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        # Cosine LR decay for clean continuous convergence
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / steps)))
        z1 = X_tr @ W1a + b1a
        h1 = np.tanh(z1)
        z2 = h1 @ W2a + b2a
        h2 = np.tanh(z2)
        pred = h2 @ W3a + b3a

        err = 2.0 * (pred - Y_tr) / N
        gW3 = h2.T @ err
        gb3 = np.sum(err, axis=0)
        dh2 = (err @ W3a.T) * (1.0 - h2 * h2)
        gW2 = h1.T @ dh2
        gb2 = np.sum(dh2, axis=0)
        dh1 = (dh2 @ W2a.T) * (1.0 - h1 * h1)
        gW1 = X_tr.T @ dh1
        gb1 = np.sum(dh1, axis=0)

        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        for i, (par, g) in enumerate(zip(params, grads)):
            ms[i] = b1_a * ms[i] + (1.0 - b1_a) * g
            vs[i] = b2_a * vs[i] + (1.0 - b2_a) * (g * g)
            mhat = ms[i] / (1.0 - b1_a ** t)
            vhat = vs[i] / (1.0 - b2_a ** t)
            if i in (0, 2, 4):
                par -= cur_lr * (mhat / (np.sqrt(vhat) + eps) + wd * par)
            else:
                par -= cur_lr * (mhat / (np.sqrt(vhat) + eps))

    W1[:, idx] = W1a
    b1[idx] = b1a
    W2[np.ix_(idx, idx)] = W2a
    b2[idx] = b2a
    W3[idx, :] = W3a
    b3[:] = b3a
    return W1, b1, W2, b2, W3, b3


def eval_cont(W1, b1, W2, b2, W3, b3, X_te, Y_te, X_cf_te, Y_cf_te, active_mask=None):
    idx = np.arange(W1.shape[1]) if active_mask is None else np.where(active_mask > 0.5)[0]
    def fwd(Xin):
        h1 = np.tanh(Xin @ W1[:, idx] + b1[idx])
        h2 = np.tanh(h1 @ W2[np.ix_(idx, idx)] + b2[idx])
        return h2 @ W3[idx, :] + b3, h2

    p1, h2 = fwd(X_te)
    p2, _ = fwd(X_cf_te)
    r2 = 1.0 - float(np.sum((Y_te - p1) ** 2)) / max(float(np.sum((Y_te - np.mean(Y_te, axis=0)) ** 2)), 1e-12)
    r2_cf = 1.0 - float(np.sum((Y_cf_te - p2) ** 2)) / max(float(np.sum((Y_cf_te - np.mean(Y_cf_te, axis=0)) ** 2)), 1e-12)
    return max(0.0, r2), max(0.0, r2_cf), h2


def run_126_2():
    print("\n" + "=" * 80)
    print("126.2: CONTINUOUS O(2)/SO(2) GEOMETRIC REASONING — 3 SEQUENTIAL TASKS (ZERO REPLAY)")
    print("=" * 80)
    X, X_cf, v_raw, th_raw, tasks = make_continuous_o2_data(N=800, emb_dim=16, seed=1262)
    n_tr = 500
    X_tr, X_te = X[:n_tr], X[n_tr:]
    X_cf_te = X_cf[n_tr:]
    v_te, th_te = v_raw[n_tr:], th_raw[n_tr:]
    H_dim = 96

    # 1. Baseline Sequential (Shared trunk, zero replay)
    print("\n[Baseline Sequential A -> B -> C (Shared 96-neuron Trunk, Zero Replay)]")
    rng = np.random.default_rng(1263)
    W1 = rng.normal(0, 0.25, (16, H_dim))
    b1 = np.zeros(H_dim)
    W2 = rng.normal(0, 0.20, (H_dim, H_dim))
    b2 = np.zeros(H_dim)
    heads = []
    for k, (tname, Y, Y_cf) in enumerate(tasks):
        W3 = rng.normal(0, 0.20, (H_dim, 2))
        b3 = np.zeros(2)
        W1, b1, W2, b2, W3, b3 = train_cont_2layer(X_tr, Y[:n_tr], W1, b1, W2, b2, W3, b3, active_mask=None, steps=1600)
        heads.append((W3, b3))
        scores = []
        for j in range(k + 1):
            r2, r2_cf, _ = eval_cont(W1, b1, W2, b2, heads[j][0], heads[j][1], X_te, tasks[j][1][n_tr:], X_cf_te, tasks[j][2][n_tr:])
            scores.append(f"{tasks[j][0][:1]}:{r2_cf:.3f}")
        print(f"  After {tname:10s} (CF Equiv R^2): " + " | ".join(scores))

    # 2. Sense-Guided Orthogonal Sequential (32/task = 96) vs. Squeezed Capacity Wall (46, 46, 4)
    for allocs, label in [
        ([32, 32, 32], "Sense Orthogonal 32/32/32 (Full Capacity, Zero Replay)"),
        ([46, 46, 4],  "Sense Orthogonal 46/46/4  (Squeezed 4-Neuron Wall on Task C!)"),
    ]:
        print(f"\n[{label}]")
        rng = np.random.default_rng(1263)
        W1 = rng.normal(0, 0.25, (16, H_dim))
        b1 = np.zeros(H_dim)
        W2 = rng.normal(0, 0.20, (H_dim, H_dim))
        b2 = np.zeros(H_dim)
        heads = []
        cursor = 0
        for k, (tname, Y, Y_cf) in enumerate(tasks):
            al = allocs[k]
            am = np.zeros(H_dim)
            am[cursor:cursor + al] = 1.0
            cursor += al
            W3 = rng.normal(0, 0.20, (H_dim, 2)) * am[:, None]
            b3 = np.zeros(2)
            W1, b1, W2, b2, W3, b3 = train_cont_2layer(X_tr, Y[:n_tr], W1, b1, W2, b2, W3, b3, active_mask=am, steps=1600)
            heads.append((W3, b3, am))

            scores = []
            h2_k = None
            for j in range(k + 1):
                r2, r2_cf, h2j = eval_cont(W1, b1, W2, b2, heads[j][0], heads[j][1], X_te, tasks[j][1][n_tr:], X_cf_te, tasks[j][2][n_tr:], active_mask=heads[j][2])
                scores.append(f"{tasks[j][0][:1]}:{r2_cf:.3f}")
                if j == k:
                    h2_k = h2j
            d_mle = sense_nonlinear_manifold(h2_k, k=12)["d_intrinsic_mle"] if h2_k.shape[1] >= 4 else 0.0
            s21 = sense_higher_order_synergy(v_te, th_te, h2_k, seed=126)
            print(f"  After {tname:10s} (al={al:2d}, #20 d_mle={d_mle:4.2f}, #21 S3={s21['synergy_S3']:.3f}): " + " | ".join(scores))


if __name__ == "__main__":
    t0 = time.time()
    run_126_1()
    run_126_2()
    print(f"\nPass 126 complete in {time.time() - t0:.2f}s.")
