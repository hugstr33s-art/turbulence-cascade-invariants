#!/usr/bin/env python3
"""
Pass 125B: Grokked 5-Task Sequential Zero-Replay Capacity Wall (p=23, H=200)
+ Zero-Regression Check on Upgraded Sense #21 (v5.1).

Uses the exact Pass 118B/123 2-layer ReLU MLP + annealed (lr: 0.012->0.001, wd: 0.90->0.02)
schedule on orthogonal sequential neuron slices (zero replay of earlier tasks):
  1. Exact-Fit 40/task (5 x 40 = 200): all 5 modular tasks A->B->C->D->E sequentially
  2. Over-Allocated 64/task (3 x 64 = 192 -> Task D squeezed to 8, Task E hits 0 free)
Tracks held-out strict counterfactual flip-rate, forgetting, and Sense #20 d_mle!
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
    sense_nonlinear_manifold,
    sense_higher_order_synergy,
)


def make_modular_tasks(p=23):
    coeffs = [(1, 1), (1, -2), (2, 1), (1, 3), (3, -1)]
    names = ["A(a+b)", "B(a-2b)", "C(2a+b)", "D(a+3b)", "E(3a-b)"]
    pairs = [(a, b) for a in range(p) for b in range(p)]
    X = np.zeros((len(pairs), 2 * p), dtype=np.float64)
    for idx, (a, b) in enumerate(pairs):
        X[idx, a] = 1.0
        X[idx, p + b] = 1.0
    ys = [np.array([(ca * a + cb * b) % p for (a, b) in pairs], dtype=np.int64) for ca, cb in coeffs]
    return names, pairs, X, ys


def schedule_lr_wd(step, steps_grok, steps_settle, lr_hi=0.012, lr_lo=0.001, wd_hi=0.90, wd_lo=0.02):
    if step < steps_grok:
        return lr_hi, wd_hi
    frac = min(1.0, (step - steps_grok) / max(1, steps_settle))
    cos = 0.5 * (1.0 + np.cos(np.pi * frac))
    return lr_lo + (lr_hi - lr_lo) * cos, wd_lo + (wd_hi - wd_lo) * cos


def train_2layer_slot(X_tr, y_tr, W1, b1, W2, b2, W3, b3, active_mask,
                      steps_grok=2400, steps_settle=600):
    """2-layer ReLU MLP trained strictly on the active orthogonal slice (exact 0.0% drift on locked slices)."""
    idx = np.where(active_mask > 0.5)[0]
    W1a = W1[:, idx].copy()
    b1a = b1[idx].copy()
    W2a = W2[np.ix_(idx, idx)].copy()
    b2a = b2[idx].copy()
    W3a = W3[idx, :].copy()
    b3a = b3.copy()

    N = len(y_tr)
    params = [W1a, b1a, W2a, b2a, W3a, b3a]
    ms = [np.zeros_like(z) for z in params]
    vs = [np.zeros_like(z) for z in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8
    total = steps_grok + steps_settle

    for t in range(1, total + 1):
        lr, wd = schedule_lr_wd(t - 1, steps_grok, steps_settle)
        z1 = X_tr @ W1a + b1a
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ W2a + b2a
        h2 = np.maximum(0.0, z2)
        logits = h2 @ W3a + b3a
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=1, keepdims=True)

        dlog = probs
        dlog[np.arange(N), y_tr] -= 1.0
        dlog /= N

        gW3 = h2.T @ dlog
        gb3 = np.sum(dlog, axis=0)
        dh2 = (dlog @ W3a.T) * (z2 > 0.0)
        gW2 = h1.T @ dh2
        gb2 = np.sum(dh2, axis=0)
        dh1 = (dh2 @ W2a.T) * (z1 > 0.0)
        gW1 = X_tr.T @ dh1
        gb1 = np.sum(dh1, axis=0)

        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        for i, (par, g) in enumerate(zip(params, grads)):
            ms[i] = b1_a * ms[i] + (1.0 - b1_a) * g
            vs[i] = b2_a * vs[i] + (1.0 - b2_a) * (g * g)
            mhat = ms[i] / (1.0 - b1_a ** t)
            vhat = vs[i] / (1.0 - b2_a ** t)
            if i in (0, 2, 4):
                par -= lr * (mhat / (np.sqrt(vhat) + eps) + wd * par)
            else:
                par -= lr * (mhat / (np.sqrt(vhat) + eps))

    W1[:, idx] = W1a
    b1[idx] = b1a
    W2[np.ix_(idx, idx)] = W2a
    b2[idx] = b2a
    W3[idx, :] = W3a
    b3[:] = b3a
    return W1, b1, W2, b2, W3, b3


def eval_2layer_cf(W1, b1, W2, b2, W3, b3, active_mask, X, y, pairs, te_idx, p=23):
    idx = np.where(active_mask > 0.5)[0]
    h1 = np.maximum(0.0, X @ W1[:, idx] + b1[idx])
    h2 = np.maximum(0.0, h1 @ W2[np.ix_(idx, idx)] + b2[idx])
    preds = np.argmax(h2 @ W3[idx, :] + b3, axis=1)
    p2i = {pr: i for i, pr in enumerate(pairs)}
    cb = sum(1 for i in te_idx if preds[i] == y[i] and preds[p2i[((pairs[i][0] + 1) % p, pairs[i][1])]] == y[p2i[((pairs[i][0] + 1) % p, pairs[i][1])]])
    return 100.0 * cb / len(te_idx), h2[te_idx]


def main():
    t0 = time.time()
    p = 23
    H_dim = 200
    names, pairs, X, ys = make_modular_tasks(p)
    rng = np.random.default_rng(1258)
    perm = rng.permutation(len(pairs))
    n_tr = int(0.65 * len(pairs))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    print("=" * 78)
    print("PASS 125B: GROKKED 5-TASK SEQUENTIAL ZERO-REPLAY CAPACITY WALL (p=23, H=200)")
    print("=" * 78)

    for slot_w, label in [
        (40, "Exact-Fit 40/task (5x40=200, Full Orthogonal Capacity)"),
        (64, "Over-Allocated 64/task (3x64=192 -> Wall at Task D=8 & Task E=0!)"),
    ]:
        print(f"\n[{label}]")
        rng_s = np.random.default_rng(1259)
        W1 = rng_s.normal(0, 0.15, (2 * p, H_dim))
        b1 = np.zeros(H_dim)
        W2 = rng_s.normal(0, 0.15, (H_dim, H_dim))
        b2 = np.zeros(H_dim)
        heads = []
        cursor = 0
        for k in range(5):
            free_rem = H_dim - cursor
            alloc = min(slot_w, free_rem)
            active_mask = np.zeros(H_dim, dtype=np.float64)
            if alloc > 0:
                active_mask[cursor:cursor + alloc] = 1.0
                cursor += alloc
            else:
                active_mask[H_dim - 8:H_dim] = 1.0

            W3_k = rng_s.normal(0, 0.15, (H_dim, p)) * active_mask[:, None]
            b3_k = np.zeros(p)
            W1, b1, W2, b2, W3_k, b3_k = train_2layer_slot(
                X[tr_idx], ys[k][tr_idx], W1, b1, W2, b2, W3_k, b3_k,
                active_mask, steps_grok=2400, steps_settle=600
            )
            heads.append((W3_k, b3_k, active_mask.copy()))

            flips = []
            H_new = None
            for j in range(k + 1):
                W3j, b3j, amj = heads[j]
                fl, Hj = eval_2layer_cf(W1, b1, W2, b2, W3j, b3j, amj, X, ys[j], pairs, te_idx, p)
                flips.append(fl)
                if j == k:
                    H_new = Hj

            d_mle = sense_nonlinear_manifold(H_new, k=12)["d_intrinsic_mle"] if H_new.shape[1] >= 4 else 0.0
            f_str = " | ".join(f"{names[j][:1]}:{flips[j]:5.1f}%" for j in range(k + 1))
            print(f"  After {names[k]} (alloc={alloc:2d}, free_after={H_dim-cursor:3d}, #20 d_mle={d_mle:4.2f}): {f_str}")

    print("\n--- Upgraded Sense #21 (v5.1) Zero-Regression Check ---")
    rng2 = np.random.default_rng(123)
    x = rng2.choice([-1.0, 1.0], (500, 1))
    y = rng2.choice([-1.0, 1.0], (500, 1))
    s_xor = sense_higher_order_synergy(x, y, x * y)
    s_sum = sense_higher_order_synergy(x, y, x + y)
    s_noi = sense_higher_order_synergy(rng2.normal(0, 1, (500, 12)), rng2.normal(0, 1, (500, 12)), rng2.normal(0, 1, (500, 4)))
    assert s_xor["synergy_S3"] > 0.99 and s_sum["synergy_S3"] == 0.0 and s_noi["synergy_S3"] == 0.0
    print(f"  PASS: XOR={s_xor['synergy_S3']}, Sum={s_sum['synergy_S3']}, High-D Noise={s_noi['synergy_S3']} d={s_noi['d_used']}")
    print(f"\nPass 125B complete in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
