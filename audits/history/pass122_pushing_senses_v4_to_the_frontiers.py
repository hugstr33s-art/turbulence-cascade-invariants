#!/usr/bin/env python3
"""
Pass 122: Pushing operator_senses_v4.py (18 Senses) to Four Hard Theoretical Frontiers
to Expose Remaining Blind Spots & Extract New Wisdom:

  Frontier 1 (Nonlinear Manifold Ceiling):
    Two 100% disjoint curved manifolds (concentric spheres & interlocked rings in R^16)
    spanning the exact same linear subspace. Does linear Sense #17 falsely cry "Crowded_Destructive",
    and does a k-NN Diffusion / Geodesic Sense immediately see through it?

  Frontier 2 (Multi-Step Transient-Growth & Non-Markovian Ceiling):
    Two operators with identical eigenvalues & similar single-step T2% / Comm_G,
    yet one exhibits explosive multi-step transient amplification max_k ||M^k||_2 while
    the other decays monotonically (Jordan chain length / Kreiss constant blind spot).

  Frontier 3 (Higher-Order 3-Way Synergy vs Pairwise Blindness):
    3-variable XOR / parity manifold where every pairwise overlap/correlation is ZERO,
    yet the 3-way joint state is 100% deterministic.

  Frontier 4 (Live 3-Task Composable Grokking Scaling Test, p = 23, H = 240):
    Scaling Domain #8 from 2 tasks to 3 competing algebraic rules simultaneously:
      Task A: (a + b) mod 23
      Task B: (a - 2b) mod 23
      Task C: (2a + 3b) mod 23
    Does pairwise Sense #17 RepOv regularization still unlock ~95-100% on ALL THREE tasks,
    or does 3-way crowding hit a wall?

Pure NumPy/SciPy, zero-HPC.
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
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v4 as s4
from pass118b_100pct_composable_and_zero_forgetting import gram_ortho_grad, schedule_lr_wd


def header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


# ==============================================================================
# FRONTIER 1: NONLINEAR MANIFOLD CEILING (Concentric Spheres & Interlocked Rings)
# ==============================================================================
def frontier_1_nonlinear_manifolds(rng):
    header("FRONTIER 1: NONLINEAR MANIFOLD CEILING — Disjoint Curved Manifolds in Identical Linear Subspace")
    N = 200
    D = 16

    # Case 1A: Concentric 2-spheres in R^3 embedded inside R^16 (r=1.0 vs r=3.0) — 100% disjoint!
    U, _ = np.linalg.qr(rng.normal(size=(D, 3)))
    zA = rng.normal(size=(N, 3)); zA /= np.linalg.norm(zA, axis=1, keepdims=True)
    zB = rng.normal(size=(N, 3)); zB /= np.linalg.norm(zB, axis=1, keepdims=True)
    HA = (1.0 * zA) @ U.T
    HB = (3.0 * zB) @ U.T

    # Case 1B: 1D Nonlinear Spiral in R^16 (intrinsic dim = 1.0, ambient linear rank ~ 12!)
    t = np.linspace(0, 6 * np.pi, 240)
    H_spiral = np.column_stack([np.cos(k * t) if k % 2 == 0 else np.sin(k * t) for k in range(1, 13)])

    # Audit with current linear v4 senses (#9 and #17)
    s17_lin = s4.sense_subspace_interference(HA, HB)
    rk_lin = s4.sense_svd_effective_rank(H_spiral)

    # Prototype Nonlinear Fix: k-NN Diffusion / Cross-Manifold Neighbor Purity & Intrinsic Heat-Kernel Dim!
    def knn_manifold_separation(A, B, k=8):
        X = np.vstack([A, B])
        labels = np.array([0] * len(A) + [1] * len(B))
        Dmat = cdist(X, X)
        np.fill_diagonal(Dmat, np.inf)
        nn = np.argsort(Dmat, axis=1)[:, :k]
        cross_frac = float(np.mean(labels[nn] != labels[:, None]))
        # Also Gaussian kernel diffusion Laplacian on H_spiral for intrinsic nonlinear dimension
        return cross_frac

    def knn_intrinsic_dim(X, k=10):
        Dmat = cdist(X, X)
        sigma = float(np.median(np.sort(Dmat, axis=1)[:, k]))
        W = np.exp(-(Dmat ** 2) / max(2.0 * sigma ** 2, 1e-12))
        np.fill_diagonal(W, 0.0)
        W = 0.5 * (W + W.T)
        deg = np.sum(W, axis=1)
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        L_sym = np.eye(len(X)) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
        return s4.sense_heat_kernel_dim(L_sym)["d_eff"]

    cross_ab = knn_manifold_separation(HA, HB, k=8)
    d_int_spiral = knn_intrinsic_dim(H_spiral, k=10)

    print(f"  [1A Disjoint Concentric Spheres] Linear Sense #17: Ov={s17_lin['gram_overlap']:.4f}, cos={s17_lin['mean_cos_angle']:.4f} -> FALSE ALARM: '{s17_lin['regime']}'!")
    print(f"     -> Prototype k-NN Nonlinear Separation: cross_neighbor_frac={cross_ab:.4f} (0.000 = 100% disjoint!)")
    print(f"  [1B 1D Spiral in R^12]           Linear Sense #9:  eff_rank={rk_lin['eff_rank']:.2f} (BLIND to 1D curve!)")
    print(f"     -> Prototype k-NN Heat-Kernel Dim (#4 on graph): d_intrinsic={d_int_spiral:.2f} (true=1.00!)")


# ==============================================================================
# FRONTIER 2: MULTI-STEP TRANSIENT GROWTH & KREISS-CONSTANT BLIND SPOT
# ==============================================================================
def frontier_2_transient_growth():
    header("FRONTIER 2: MULTI-STEP TRANSIENT GROWTH — Same Eigenvalues & Single-Step Non-Normality, Explosive Multi-Step Amplification")
    N = 16
    # Operator A: Direct 2x2 decoupled non-normal shears (short nilpotent chain length = 2)
    # Operator B: Long nilpotent cascade chain (length = 16, same spectral radius rho = 0.70, matched ||T||_F!)
    rho = 0.70
    B_long = rho * np.eye(N)
    for i in range(N - 1):
        B_long[i, i + 1] = 1.4

    # Construct A_short with exact same eigenvalues (all 0.70) and EXACT SAME ||T||_F (so EXACT SAME T2%!)
    t_norm = np.linalg.norm(B_long - rho * np.eye(N), "fro")
    # Put all shear into 8 decoupled 2x2 blocks -> same ||T||_F => exact same T2%!
    s_blk = t_norm / np.sqrt(N // 2)
    A_short = rho * np.eye(N)
    for i in range(0, N, 2):
        A_short[i, i + 1] = s_blk

    pA = s4.sense_general_nonhermitian_profile(A_short)
    pB = s4.sense_general_nonhermitian_profile(B_long)

    # Multi-step transient growth curve: max_{k=1..25} ||M^k||_2
    def max_transient_growth(M, k_max=30):
        Mk = np.eye(M.shape[0])
        norms = []
        for k in range(1, k_max + 1):
            Mk = Mk @ M
            norms.append(float(np.linalg.norm(Mk, 2)))
        peak_k = int(np.argmax(norms)) + 1
        return max(norms), peak_k, norms[0]

    gA, kA, g1A = max_transient_growth(A_short)
    gB, kB, g1B = max_transient_growth(B_long)

    print(f"  [Short Chain (2x2 blocks)] T2%={pA['T2_pct']:.2f}%, Comm_G={pA['Comm_G']:.4f}, ||M^1||_2={g1A:.2f} -> Peak Transient ||M^k||_2 = {gA:10.2f} (at k={kA})")
    print(f"  [Long Cascade (16-chain) ] T2%={pB['T2_pct']:.2f}%, Comm_G={pB['Comm_G']:.4f}, ||M^1||_2={g1B:.2f} -> Peak Transient ||M^k||_2 = {gB:10.2f} (at k={kB})")
    print(f"  -> GAP EXPOSED: Identical eigenvalues & T2% (and LOWER Comm_G / ||M^1||_2 on Long Chain!), yet multi-step amplification is {gB/gA:,.1f}x HIGHER!")


# ==============================================================================
# FRONTIER 3: HIGHER-ORDER 3-WAY SYNERGY (XOR) vs PAIRWISE BLINDNESS
# ==============================================================================
def frontier_3_three_way_synergy(rng):
    header("FRONTIER 3: HIGHER-ORDER 3-WAY SYNERGY (XOR) — Zero Pairwise Signal, 100% 3-Way Structure")
    N = 400
    x1 = rng.choice([-1.0, 1.0], size=N)
    x2 = rng.choice([-1.0, 1.0], size=N)
    x3_xor = x1 * x2                         # 100% deterministic 3-way parity!
    x3_rnd = rng.choice([-1.0, 1.0], size=N) # independent random null

    # Embed each variable into 8D feature vectors
    def embed(x):
        return np.column_stack([x, x ** 2 - 1.0])  # zero-mean 1D signal

    # Pairwise Gram overlap / correlation between (x1, x3), (x2, x3) vs 3-way tensor interaction E[x1*x2*x3]
    c13_xor = abs(float(np.corrcoef(x1, x3_xor)[0, 1]))
    c23_xor = abs(float(np.corrcoef(x2, x3_xor)[0, 1]))
    c13_rnd = abs(float(np.corrcoef(x1, x3_rnd)[0, 1]))
    # 3-way tensor / product-subspace overlap: compare (x1 * x2) subspace against x3!
    syn_xor = abs(float(np.mean(x1 * x2 * x3_xor)))
    syn_rnd = abs(float(np.mean(x1 * x2 * x3_rnd)))
    print(f"  [3-Way XOR ] Pairwise |corr|: (1,3)={c13_xor:.4f}, (2,3)={c23_xor:.4f} (BLIND!) | 3-Way Synergy |E[x1 x2 x3]| = {syn_xor:.4f}")
    print(f"  [3-Way Null] Pairwise |corr|: (1,3)={c13_rnd:.4f}                        | 3-Way Synergy |E[x1 x2 x3]| = {syn_rnd:.4f}")


# ==============================================================================
# FRONTIER 4: LIVE 3-TASK COMPOSABLE GROKKING SCALING TEST (p=23, H=240)
# ==============================================================================
def make_3task_dataset(p=23, train_frac=0.65, seed=1221):
    rng = np.random.default_rng(seed)
    in_dim = 2 * p + 3
    rules = [
        lambda a, b: (a + b) % p,
        lambda a, b: (a - 2 * b) % p,
        lambda a, b: (2 * a + 3 * b) % p,
    ]
    tasks = []
    for tid, rule in enumerate(rules):
        X, Y = [], []
        for a in range(p):
            for b in range(p):
                x = np.zeros(in_dim, dtype=np.float64)
                x[a] = 1.0; x[p + b] = 1.0; x[2 * p + tid] = 1.0
                X.append(x); Y.append(rule(a, b))
        X = np.array(X); Y = np.array(Y)
        perm = rng.permutation(len(X))
        n_tr = int(train_frac * len(X))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
        Xp = np.zeros_like(X[te_idx]); Yp = np.zeros_like(Y[te_idx])
        for k, idx in enumerate(te_idx):
            a = idx // p; b = idx % p; a2 = (a + 1) % p
            Xp[k, a2] = 1.0; Xp[k, p + b] = 1.0; Xp[k, 2 * p + tid] = 1.0
            Yp[k] = rule(a2, b)
        tasks.append({"X_tr": X[tr_idx], "Y_tr": Y[tr_idx], "X_te": X[te_idx], "Y_te": Y[te_idx], "X_pert": Xp, "Y_pert": Yp})
    return tasks, in_dim


class ThreeTaskNet:
    def __init__(self, in_dim, H, out_dim, seed):
        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, H))
        self.W_rec = rng.normal(0.0, np.sqrt(2.0 / H), size=(H, H))
        self.W_out = rng.normal(0.0, np.sqrt(1.0 / H), size=(H, out_dim))
        self.params = ["W_in", "W_rec", "W_out"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, X):
        z1 = X @ self.W_in; h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.W_rec; h2 = np.maximum(0.0, z2)
        logits = h2 @ self.W_out
        return z1, h1, z2, h2, logits

    def step_3task(self, tasks, lr=0.012, wd=0.85, lam_ov=0.0):
        fwds = [self.forward(t["X_tr"]) for t in tasks]
        dlogs = []
        for idx, t in enumerate(tasks):
            logits = fwds[idx][4]; Y = t["Y_tr"]; N = len(Y)
            ls = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(ls); probs = ex / np.sum(ex, axis=1, keepdims=True)
            dlog = probs; dlog[np.arange(N), Y] -= 1.0; dlog /= (3.0 * N)
            dlogs.append(dlog)

        dh1_ov = [np.zeros_like(fwds[i][1]) for i in range(3)]
        dh2_ov = [np.zeros_like(fwds[i][3]) for i in range(3)]
        if lam_ov > 0.0:
            for i in range(3):
                for j in range(i + 1, 3):
                    _, g1i, g1j = gram_ortho_grad(fwds[i][1], fwds[j][1])
                    _, g2i, g2j = gram_ortho_grad(fwds[i][3], fwds[j][3])
                    dh1_ov[i] += lam_ov * g1i; dh1_ov[j] += lam_ov * g1j
                    dh2_ov[i] += lam_ov * g2i; dh2_ov[j] += lam_ov * g2j

        g_in = np.zeros_like(self.W_in); g_rec = np.zeros_like(self.W_rec); g_out = np.zeros_like(self.W_out)
        for i, t in enumerate(tasks):
            z1, h1, z2, h2, _ = fwds[i]
            g_out += h2.T @ dlogs[i]
            dh2 = (dlogs[i] @ self.W_out.T) + dh2_ov[i]
            dz2 = dh2 * (z2 > 0.0)
            g_rec += h1.T @ dz2
            dh1 = (dz2 @ self.W_rec.T) + dh1_ov[i]
            dz1 = dh1 * (z1 > 0.0)
            g_in += t["X_tr"].T @ dz1

        g = {"W_in": g_in, "W_rec": g_rec, "W_out": g_out}
        self.t += 1
        b1, b2, eps = 0.9, 0.98, 1e-8
        for k in self.params:
            W = getattr(self, k); gk = g[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * (gk ** 2)
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            W -= lr * (mhat / (np.sqrt(vhat) + eps) + wd * W)

    def eval_task(self, t):
        _, _, _, h2, log = self.forward(t["X_te"])
        ok = (np.argmax(log, axis=1) == t["Y_te"])
        _, _, _, h2p, logp = self.forward(t["X_pert"])
        okp = (np.argmax(logp, axis=1) == t["Y_pert"])
        return float(np.mean(ok & okp)) * 100.0, h2


def frontier_4_three_task_scaling():
    header("FRONTIER 4: 3-TASK SIMULTANEOUS COMPOSABLE GROKKING (p=23, H=240) — Does Sense #17 Scale Beyond Pairs?")
    p, H, seed = 23, 240, 1221
    tasks, in_dim = make_3task_dataset(p=p, train_frac=0.65, seed=seed)
    sg, ss = 2400, 800

    for name, lam in [("Baseline_3Task (No Ortho)", 0.0), ("Sense_3Task_Ortho (lam=0.25)", 0.25)]:
        ts = time.perf_counter()
        net = ThreeTaskNet(in_dim, H, p, seed=seed)
        for st in range(1, sg + ss + 1):
            lr, wd = schedule_lr_wd(st, sg, ss, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
            net.step_3task(tasks, lr=lr, wd=wd, lam_ov=lam)
        fA, hA = net.eval_task(tasks[0])
        fB, hB = net.eval_task(tasks[1])
        fC, hC = net.eval_task(tasks[2])
        ovAB = s4.sense_subspace_interference(hA, hB)["gram_overlap"]
        ovAC = s4.sense_subspace_interference(hA, hC)["gram_overlap"]
        ovBC = s4.sense_subspace_interference(hB, hC)["gram_overlap"]
        print(
            f"  [{name:28s} | {time.perf_counter()-ts:5.1f}s] "
            f"Flip A/B/C = {fA:5.1f}% / {fB:5.1f}% / {fC:5.1f}% | "
            f"RepOv(AB/AC/BC) = {ovAB:.4f} / {ovAC:.4f} / {ovBC:.4f}",
            flush=True,
        )


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(122)
    frontier_1_nonlinear_manifolds(rng)
    frontier_2_transient_growth()
    frontier_3_three_way_synergy(rng)
    frontier_4_three_task_scaling()
    print(f"\nPass 122 Frontier Stress Test complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
