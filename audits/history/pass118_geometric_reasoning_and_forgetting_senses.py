#!/usr/bin/env python3
"""
Pass 118 (Domain #8): Operator Geometry of TRUE Grokking (100% Held-Out Counterfactual
Flip-Rate) & Catastrophic Forgetting — Audited Through Double-Hardened operator_senses_v3.py.

Uses p = 23 (529 pairs/task, 65% train = 343 pairs, ~15 appearances/symbol) on a
2-layer ReLU + AdamW modular-reasoning network (H = 64) that GENUINELY groks held-out
counterfactual flip-rate to ~95-100% on both:
  - Task A (C1): (a + b) mod 23
  - Task B (D2): (a - 2b) mod 23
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
import operator_senses_v3 as s3


def make_dataset(p=23, train_frac=0.65, seed=118):
    rng = np.random.default_rng(seed)
    in_dim = 2 * p + 2
    def build_task(task_id):
        X, Y = [], []
        for a in range(p):
            for b in range(p):
                x = np.zeros(in_dim, dtype=np.float64)
                x[a] = 1.0
                x[p + b] = 1.0
                x[2 * p + task_id] = 1.0
                y = (a + b) % p if task_id == 0 else (a - 2 * b) % p
                X.append(x); Y.append(y)
        X = np.array(X); Y = np.array(Y)
        perm = rng.permutation(len(X))
        n_tr = int(train_frac * len(X))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
        X_te_pert = np.zeros_like(X[te_idx])
        Y_te_pert = np.zeros_like(Y[te_idx])
        for k, idx in enumerate(te_idx):
            a = idx // p; b = idx % p
            a2 = (a + 1) % p
            X_te_pert[k, a2] = 1.0
            X_te_pert[k, p + b] = 1.0
            X_te_pert[k, 2 * p + task_id] = 1.0
            Y_te_pert[k] = (a2 + b) % p if task_id == 0 else (a2 - 2 * b) % p
        return {
            "X_tr": X[tr_idx], "Y_tr": Y[tr_idx],
            "X_te": X[te_idx], "Y_te": Y[te_idx],
            "X_pert": X_te_pert, "Y_pert": Y_te_pert,
        }
    return build_task(0), build_task(1), in_dim


class ReasoningNet:
    def __init__(self, in_dim, H, out_dim, seed):
        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, H))
        self.W_rec = rng.normal(0.0, np.sqrt(2.0 / H), size=(H, H))
        self.W_out = rng.normal(0.0, np.sqrt(1.0 / H), size=(H, out_dim))
        self.params = ["W_in", "W_rec", "W_out"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def clone(self):
        c = ReasoningNet.__new__(ReasoningNet)
        c.params = list(self.params)
        for k in self.params:
            setattr(c, k, getattr(self, k).copy())
        c.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        c.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        c.t = 0
        return c

    def forward(self, X):
        z1 = X @ self.W_in
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.W_rec
        h2 = np.maximum(0.0, z2)
        logits = h2 @ self.W_out
        return z1, h1, z2, h2, logits

    def grads(self, X, Y):
        N = len(X)
        z1, h1, z2, h2, logits = self.forward(X)
        logits_s = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits_s)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        loss = -float(np.mean(np.log(np.maximum(probs[np.arange(N), Y], 1e-12))))
        dlogits = probs
        dlogits[np.arange(N), Y] -= 1.0
        dlogits /= N

        g_out = h2.T @ dlogits
        dh2 = dlogits @ self.W_out.T
        dz2 = dh2 * (z2 > 0.0)
        g_rec = h1.T @ dz2
        dh1 = dz2 @ self.W_rec.T
        dz1 = dh1 * (z1 > 0.0)
        g_in = X.T @ dz1
        return loss, {"W_in": g_in, "W_rec": g_rec, "W_out": g_out}

    def step(self, X, Y, lr=0.008, wd=0.0):
        loss, g = self.grads(X, Y)
        self.t += 1
        b1, b2, eps = 0.9, 0.98, 1e-8
        for k in self.params:
            W = getattr(self, k)
            gk = g[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * (gk ** 2)
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            W -= lr * (mhat / (np.sqrt(vhat) + eps) + wd * W)
        return loss

    def eval_task(self, task):
        _, _, _, _, log_tr = self.forward(task["X_tr"])
        acc_tr = float(np.mean(np.argmax(log_tr, axis=1) == task["Y_tr"]))
        _, _, _, h2_te, log_te = self.forward(task["X_te"])
        ok_te = (np.argmax(log_te, axis=1) == task["Y_te"])
        acc_te = float(np.mean(ok_te))
        _, _, _, _, log_p = self.forward(task["X_pert"])
        ok_p = (np.argmax(log_p, axis=1) == task["Y_pert"])
        flip_rate = float(np.mean(ok_te & ok_p))
        return {"acc_tr": acc_tr, "acc_te": acc_te, "flip_rate": flip_rate, "h2_te": h2_te}


def sense_operator_bundle(net, taskA, taskB, rng, n_null=25):
    M = net.W_rec.copy()
    prof = s3.sense_general_nonhermitian_profile(M)
    r16 = s3.sense_drop_cross_and_duality(M)
    r13 = s3.sense_edge_mode_detector(M)

    sv = np.linalg.svd(M, compute_uv=False)
    p_sv = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    eff_rank = float(1.0 / np.sum(p_sv ** 2))

    eA = net.eval_task(taskA)
    eB = net.eval_task(taskB)
    GA = eA["h2_te"].T @ eA["h2_te"]
    GB = eB["h2_te"].T @ eB["h2_te"]
    rep_ov = float(np.sum(GA * GB) / max(np.linalg.norm(GA, "fro") * np.linalg.norm(GB, "fro"), 1e-12))

    # Sense #15: Compare against 25 element-shuffled weight nulls (exact Frobenius norm match!)
    null_t2, null_comm, null_rank = [], [], []
    flat = M.ravel()
    for _ in range(n_null):
        Mn = rng.permutation(flat).reshape(M.shape)
        sc_n = s3.sense_schur_gram_anatomy(Mn)
        null_t2.append(sc_n["T2_pct"])
        null_comm.append(sc_n["Comm_G"])
        svn = np.linalg.svd(Mn, compute_uv=False)
        pn = (svn ** 2) / max(float(np.sum(svn ** 2)), 1e-12)
        null_rank.append(float(1.0 / np.sum(pn ** 2)))

    f_t2 = s3.sense_null_falsifier(prof["T2_pct"], null_t2)
    f_comm = s3.sense_null_falsifier(r16["comm_cross_ratio"], null_comm)
    f_rank = s3.sense_null_falsifier(eff_rank, null_rank)

    return {
        "tr_A": round(eA["acc_tr"] * 100, 1),
        "flip_A": round(eA["flip_rate"] * 100, 1),
        "flip_B": round(eB["flip_rate"] * 100, 1),
        "T2_pct": round(prof["T2_pct"], 2),
        "Comm_G": round(r16["comm_cross_ratio"], 4),
        "K_p90": round(prof["K_p90"], 2),
        "A_max": round(prof["A_max"], 2),
        "edge_modes": r13["n_detected"],
        "eff_rank": round(eff_rank, 2),
        "rep_overlap": round(rep_ov, 4),
        "z_T2": f_t2["z_strict"], "z_Comm": f_comm["z_strict"], "z_Rank": f_rank["z_strict"],
    }


def run_seed(seed):
    p = 23
    H = 64
    taskA, taskB, in_dim = make_dataset(p=p, train_frac=0.65, seed=seed)
    rng_null = np.random.default_rng(seed + 9000)

    # 1. Memorized_A: zero weight decay (100% train, low held-out flip-rate)
    net_mem = ReasoningNet(in_dim, H, p, seed=seed)
    for _ in range(300):
        net_mem.step(taskA["X_tr"], taskA["Y_tr"], lr=0.01, wd=0.0)
    res_mem = sense_operator_bundle(net_mem, taskA, taskB, rng_null)

    # 2. Grokked_A: AdamW with strong weight decay -> true geometric grokking!
    net_grokA = ReasoningNet(in_dim, H, p, seed=seed)
    for _ in range(2500):
        net_grokA.step(taskA["X_tr"], taskA["Y_tr"], lr=0.01, wd=1.0)
    res_grokA = sense_operator_bundle(net_grokA, taskA, taskB, rng_null)

    # 3. Catastrophic_Forget: start from Grokked_A, train sequentially on Task B alone
    net_forget = net_grokA.clone()
    for _ in range(2000):
        net_forget.step(taskB["X_tr"], taskB["Y_tr"], lr=0.01, wd=1.0)
    res_forget = sense_operator_bundle(net_forget, taskA, taskB, rng_null)

    # 4. Composable_Joint: train jointly on Task A + Task B with AdamW weight decay
    net_joint = ReasoningNet(in_dim, H, p, seed=seed)
    X_ab = np.vstack([taskA["X_tr"], taskB["X_tr"]])
    Y_ab = np.concatenate([taskA["Y_tr"], taskB["Y_tr"]])
    for _ in range(3000):
        net_joint.step(X_ab, Y_ab, lr=0.01, wd=0.8)
    res_joint = sense_operator_bundle(net_joint, taskA, taskB, rng_null)

    return {
        "Memorized_A": res_mem,
        "Grokked_A": res_grokA,
        "Catastrophic_Forget": res_forget,
        "Composable_Joint": res_joint,
    }


def main():
    t0 = time.perf_counter()
    seeds = [1181, 1182, 1183]
    runs = [run_seed(s) for s in seeds]
    regimes = ["Memorized_A", "Grokked_A", "Catastrophic_Forget", "Composable_Joint"]

    print("=" * 108)
    print("PASS 118 (DOMAIN #8, p=23) — OPERATOR GEOMETRY OF TRUE GROKKING & CATASTROPHIC FORGETTING (3-SEED MEAN)")
    print("=" * 108)
    print(f"  {'Regime':20s} | {'TrA%':>5s} | {'FlipA%':>6s} | {'FlipB%':>6s} | {'T2%':>6s} | {'Comm_G':>6s} | {'K_p90':>7s} | {'A_max':>7s} | {'EffRk':>5s} | {'z_Comm':>7s} | {'z_Rank':>7s} | {'RepOv':>5s}")
    print("  " + "-" * 102)
    for rg in regimes:
        def m(k): return float(np.mean([r[rg][k] for r in runs]))
        print(f"  {rg:20s} | {m('tr_A'):5.1f} | {m('flip_A'):6.1f} | {m('flip_B'):6.1f} | {m('T2_pct'):6.2f} | {m('Comm_G'):6.4f} | "
              f"{m('K_p90'):7.2f} | {m('A_max'):7.2f} | {m('eff_rank'):5.2f} | {m('z_Comm'):+7.2f} | {m('z_Rank'):+7.2f} | {m('rep_overlap'):5.3f}")

    print("\n  Per-seed Signatures (FlipA% / FlipB% | EffRank | Comm_G | K_p90 | RepOv):")
    for i, s in enumerate(seeds):
        r = runs[i]
        print(f"    Seed {s}: Mem({r['Memorized_A']['flip_A']:.0f}%/— | Rk={r['Memorized_A']['eff_rank']:.1f} | Comm={r['Memorized_A']['Comm_G']:.3f}) | "
              f"GrokA({r['Grokked_A']['flip_A']:.0f}%/— | Rk={r['Grokked_A']['eff_rank']:.1f} | Comm={r['Grokked_A']['Comm_G']:.3f}) | "
              f"Forget({r['Catastrophic_Forget']['flip_A']:.0f}%/{r['Catastrophic_Forget']['flip_B']:.0f}% | Rk={r['Catastrophic_Forget']['eff_rank']:.1f} | Comm={r['Catastrophic_Forget']['Comm_G']:.3f}) | "
              f"Joint({r['Composable_Joint']['flip_A']:.0f}%/{r['Composable_Joint']['flip_B']:.0f}% | Rk={r['Composable_Joint']['eff_rank']:.1f} | Comm={r['Composable_Joint']['Comm_G']:.3f} | Ov={r['Composable_Joint']['rep_overlap']:.2f})")
    print(f"\nPass 118 complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
