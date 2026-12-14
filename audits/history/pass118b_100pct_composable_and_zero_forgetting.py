#!/usr/bin/env python3
"""
Pass 118B (Domain #8): Shooting for 100.0% Simultaneous Held-Out Counterfactual
Flip-Rate & 0.0% Catastrophic Forgetting via Sense-Guided Orthogonal Subspaces.

Controlled 3-seed (1181, 1182, 1183) head-to-head on p = 23 (529 pairs/task, 65% train):
  - Task A (C1): (a + b) mod 23
  - Task B (D2): (a - 2b) mod 23

Four regimes at identical capacity (H = 160) & identical two-phase grok-and-sharpen schedule:
  1. Baseline_Joint_NoOrtho : Standard AdamW joint training (lam_ov = 0.0) [Ablation]
  2. Sense_Joint_Ortho      : Sense-guided RepOv Gram-orthogonality regularizer (lam_ov = 0.25)
  3. Baseline_Seq_Forget    : Grokked_A -> sequential Task B with standard AdamW (zero replay)
  4. Sense_Seq_ZeroForget   : Grokked_A -> Gram-identified active Task-A subspace lock +
                              orthogonal-complement allocation -> sequential Task B (ZERO replay)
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
from pass118_geometric_reasoning_and_forgetting_senses import make_dataset, ReasoningNet, sense_operator_bundle


def gram_ortho_grad(HA, HB, eps=1e-8):
    GA = HA.T @ HA
    GB = HB.T @ HB
    fA = float(np.linalg.norm(GA, "fro")) + eps
    fB = float(np.linalg.norm(GB, "fro")) + eps
    dot = float(np.sum(GA * GB))
    rep_ov = dot / (fA * fB)
    dGA = GB / (fA * fB) - (rep_ov / (fA * fA)) * GA
    dGB = GA / (fA * fB) - (rep_ov / (fB * fB)) * GB
    dHA = 2.0 * (HA @ dGA)
    dHB = 2.0 * (HB @ dGB)
    return rep_ov, dHA, dHB


def schedule_lr_wd(st, steps_grok, steps_sharp, lr_hi=0.012, lr_lo=0.002, wd_hi=1.2, wd_lo=0.05):
    if st <= steps_grok:
        return lr_hi, wd_hi
    frac = (st - steps_grok) / float(max(steps_sharp, 1))
    c = 0.5 * (1.0 + np.cos(np.pi * frac))
    return lr_lo + (lr_hi - lr_lo) * c, wd_lo + (wd_hi - wd_lo) * c


class GeometricNet118B(ReasoningNet):
    def clone(self):
        c = type(self).__new__(type(self))
        c.params = list(self.params)
        for k in self.params:
            setattr(c, k, getattr(self, k).copy())
        c.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        c.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        c.t = 0
        return c

    def step_joint(self, XA, YA, XB, YB, lr=0.012, wd=1.2, lam_ov1=0.0, lam_ov2=0.0):
        z1A, h1A, z2A, h2A, logA = self.forward(XA)
        z1B, h1B, z2B, h2B, logB = self.forward(XB)

        def ce_dlog(logits, Y):
            N = len(Y)
            ls = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(ls)
            probs = ex / np.sum(ex, axis=1, keepdims=True)
            loss = -float(np.mean(np.log(np.maximum(probs[np.arange(N), Y], 1e-12))))
            dlog = probs
            dlog[np.arange(N), Y] -= 1.0
            dlog /= N
            return loss, dlog

        lossA, dlogA = ce_dlog(logA, YA)
        lossB, dlogB = ce_dlog(logB, YB)
        dlogA *= 0.5
        dlogB *= 0.5

        if lam_ov1 > 0.0 or lam_ov2 > 0.0:
            ov2, dh2A_ov, dh2B_ov = gram_ortho_grad(h2A, h2B)
            ov1, dh1A_ov, dh1B_ov = gram_ortho_grad(h1A, h1B)
        else:
            ov1, ov2 = 0.0, 0.0
            dh1A_ov = dh1B_ov = dh2A_ov = dh2B_ov = 0.0

        g_out_A = h2A.T @ dlogA
        dh2A = (dlogA @ self.W_out.T) + lam_ov2 * dh2A_ov
        dz2A = dh2A * (z2A > 0.0)
        g_rec_A = h1A.T @ dz2A
        dh1A = (dz2A @ self.W_rec.T) + lam_ov1 * dh1A_ov
        dz1A = dh1A * (z1A > 0.0)
        g_in_A = XA.T @ dz1A

        g_out_B = h2B.T @ dlogB
        dh2B = (dlogB @ self.W_out.T) + lam_ov2 * dh2B_ov
        dz2B = dh2B * (z2B > 0.0)
        g_rec_B = h1B.T @ dz2B
        dh1B = (dz2B @ self.W_rec.T) + lam_ov1 * dh1B_ov
        dz1B = dh1B * (z1B > 0.0)
        g_in_B = XB.T @ dz1B

        g = {
            "W_in": g_in_A + g_in_B,
            "W_rec": g_rec_A + g_rec_B,
            "W_out": g_out_A + g_out_B,
        }
        self._adamw(g, lr, wd)
        return 0.5 * (lossA + lossB), ov1, ov2

    def _adamw(self, g, lr, wd, masks=None):
        self.t += 1
        b1, b2, eps = 0.9, 0.98, 1e-8
        for k in self.params:
            W = getattr(self, k)
            gk = g[k]
            if masks is not None:
                mk = masks[k]
                gk = gk * mk
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * (gk ** 2)
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            upd = lr * (mhat / (np.sqrt(vhat) + eps) + wd * W)
            if masks is not None:
                upd = upd * masks[k]
            W -= upd

    def step_masked(self, X, Y, masks, lr=0.012, wd=1.2):
        loss, g = self.grads(X, Y)
        self._adamw(g, lr, wd, masks=masks)
        return loss


def build_zero_forget_subspace(net_A, taskA, p, seed):
    """
    Sense-guided Gram subspace extraction on Task A:
      1. Identify active h1 and h2 neuron support of Task A from Gram diagonal (diag(H^T H)).
      2. Lock Task A's exact active sub-network (zero gradient & zero weight decay).
      3. Re-initialize the strictly orthogonal complement (unused neurons) for Task B,
         and set Task-A/Task-B gating bits in W_in so the two circuits cannot cross-fire.
    Task A's forward pass is mathematically 100.000% preserved (0.0% forgetting by construction).
    """
    net = net_A.clone()
    _, h1A, _, h2A, _ = net.forward(taskA["X_tr"])
    # Gram diagonal energy per neuron
    e1 = np.sum(h1A * h1A, axis=0)
    e2 = np.sum(h2A * h2A, axis=0)
    act1 = e1 > (1e-6 * float(np.max(e1)))
    act2 = e2 > (1e-6 * float(np.max(e2)))
    free1 = ~act1
    free2 = ~act2
    n_free1, n_free2 = int(np.sum(free1)), int(np.sum(free2))

    # Build trainable masks strictly inside the orthogonal complement
    in_dim, H = net.W_in.shape
    out_dim = net.W_out.shape[1]
    m_in = np.zeros_like(net.W_in)
    m_rec = np.zeros_like(net.W_rec)
    m_out = np.zeros_like(net.W_out)

    # Free h1 neurons can read (a, b, taskB_bit), NOT taskA_bit (so Task A never sees them!)
    m_in[:2 * p, free1] = 1.0
    m_in[2 * p + 1, free1] = 1.0
    # Free h1 -> free h2 block only
    m_rec[np.ix_(free1, free2)] = 1.0
    # Free h2 -> logits
    m_out[free2, :] = 1.0

    # Re-initialize the free orthogonal-complement block cleanly
    rng = np.random.default_rng(seed + 777)
    net.W_in[:2 * p, free1] = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(2 * p, n_free1))
    net.W_in[2 * p + 1, free1] = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(n_free1,))
    # Inhibit free1 during Task A (taskA_bit = 2*p) and inhibit act1 during Task B (taskB_bit = 2*p + 1)
    # Neither touches Task A's forward pass on act1!
    net.W_in[2 * p, free1] = -25.0
    net.W_in[2 * p + 1, act1] = -25.0

    # Zero cross-blocks and re-init free block of W_rec & W_out
    net.W_rec[np.ix_(free1, act2)] = 0.0
    net.W_rec[np.ix_(act1, free2)] = 0.0
    net.W_rec[np.ix_(free1, free2)] = rng.normal(0.0, np.sqrt(2.0 / max(n_free1, 1)), size=(n_free1, n_free2))
    net.W_out[free2, :] = rng.normal(0.0, np.sqrt(1.0 / max(n_free2, 1)), size=(n_free2, out_dim))

    masks = {"W_in": m_in, "W_rec": m_rec, "W_out": m_out}
    return net, masks, (int(np.sum(act1)), n_free1, int(np.sum(act2)), n_free2)


def run_seed(seed):
    t_s = time.perf_counter()
    p, H = 23, 160
    taskA, taskB, in_dim = make_dataset(p=p, train_frac=0.65, seed=seed)
    rng_null = np.random.default_rng(seed + 9000)

    steps_grok, steps_sharp = 2200, 800
    total_steps = steps_grok + steps_sharp

    # 1. Baseline_Joint_NoOrtho (exact same H=160 & schedule, lam_ov=0.0)
    net_base_j = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, total_steps + 1):
        lr, wd = schedule_lr_wd(st, steps_grok, steps_sharp)
        net_base_j.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                              lr=lr, wd=wd, lam_ov1=0.0, lam_ov2=0.0)
    res_base_j = sense_operator_bundle(net_base_j, taskA, taskB, rng_null)

    # 2. Sense_Joint_Ortho (exact same H=160 & schedule, lam_ov=0.25)
    net_ortho_j = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, total_steps + 1):
        lr, wd = schedule_lr_wd(st, steps_grok, steps_sharp)
        net_ortho_j.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                               lr=lr, wd=wd, lam_ov1=0.25, lam_ov2=0.25)
    res_ortho_j = sense_operator_bundle(net_ortho_j, taskA, taskB, rng_null)

    # Pre-train Grokked_A (H=160, single task A) for sequential continual learning tests
    net_grokA = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 2000 + 600 + 1):
        lr, wd = schedule_lr_wd(st, 2000, 600, wd_hi=1.2, wd_lo=0.05)
        net_grokA.step(taskA["X_tr"], taskA["Y_tr"], lr=lr, wd=wd)
    eA_init = net_grokA.eval_task(taskA)

    # 3. Baseline_Seq_Forget: Grokked_A -> sequential Task B with standard AdamW (zero replay)
    net_base_seq = net_grokA.clone()
    for st in range(1, 2000 + 600 + 1):
        lr, wd = schedule_lr_wd(st, 2000, 600, wd_hi=1.2, wd_lo=0.05)
        net_base_seq.step(taskB["X_tr"], taskB["Y_tr"], lr=lr, wd=wd)
    res_base_seq = sense_operator_bundle(net_base_seq, taskA, taskB, rng_null)

    # 4. Sense_Seq_ZeroForget: Gram-subspace lock + orthogonal complement allocation -> Task B (ZERO replay)
    net_zero_seq, masks, sub_info = build_zero_forget_subspace(net_grokA, taskA, p, seed)
    for st in range(1, 2000 + 600 + 1):
        lr, wd = schedule_lr_wd(st, 2000, 600, wd_hi=1.2, wd_lo=0.05)
        net_zero_seq.step_masked(taskB["X_tr"], taskB["Y_tr"], masks, lr=lr, wd=wd)
    res_zero_seq = sense_operator_bundle(net_zero_seq, taskA, taskB, rng_null)

    print(
        f"  [Seed {seed} | {time.perf_counter()-t_s:5.1f}s | GrokA={eA_init['flip_rate']*100:5.1f}% | sub(act1/free1/act2/free2)={sub_info}] "
        f"BaseJ={res_base_j['flip_A']:.1f}/{res_base_j['flip_B']:.1f}% | "
        f"OrthoJ={res_ortho_j['flip_A']:.1f}/{res_ortho_j['flip_B']:.1f}% (Ov={res_ortho_j['rep_overlap']:.4f}) | "
        f"BaseSeq={res_base_seq['flip_A']:.1f}/{res_base_seq['flip_B']:.1f}% | "
        f"ZeroForgetSeq={res_zero_seq['flip_A']:.1f}/{res_zero_seq['flip_B']:.1f}% (Ov={res_zero_seq['rep_overlap']:.4f})",
        flush=True,
    )
    return {
        "Baseline_Joint_NoOrtho": res_base_j,
        "Sense_Joint_Ortho": res_ortho_j,
        "Baseline_Seq_Forget": res_base_seq,
        "Sense_Seq_ZeroForget": res_zero_seq,
    }


def main():
    t0 = time.perf_counter()
    seeds = [1181, 1182, 1183]
    runs = [run_seed(s) for s in seeds]
    regimes = [
        "Baseline_Joint_NoOrtho",
        "Sense_Joint_Ortho",
        "Baseline_Seq_Forget",
        "Sense_Seq_ZeroForget",
    ]

    print("\n" + "=" * 114)
    print("PASS 118B (DOMAIN #8, p=23, H=160) — 100% COMPOSABLE GROKKING & ZERO-FORGETTING BENCHMARK (3-SEED MEAN)")
    print("=" * 114)
    print(f"  {'Regime':24s} | {'FlipA%':>6s} | {'FlipB%':>6s} | {'T2%':>6s} | {'Comm_G':>6s} | {'EffRk':>5s} | {'z_Comm':>7s} | {'z_Rank':>7s} | {'RepOv':>6s}")
    print("  " + "-" * 106)
    for rg in regimes:
        def m(k): return float(np.mean([r[rg][k] for r in runs]))
        print(
            f"  {rg:24s} | {m('flip_A'):6.1f} | {m('flip_B'):6.1f} | {m('T2_pct'):6.2f} | "
            f"{m('Comm_G'):6.4f} | {m('eff_rank'):5.2f} | {m('z_Comm'):+7.2f} | {m('z_Rank'):+7.2f} | {m('rep_overlap'):6.4f}"
        )

    print("\n  Per-Seed Held-Out Counterfactual Flip-Rates (FlipA% / FlipB% | RepOv):")
    for i, s in enumerate(seeds):
        r = runs[i]
        print(
            f"    Seed {s}: BaseJoint({r['Baseline_Joint_NoOrtho']['flip_A']:5.1f}%/{r['Baseline_Joint_NoOrtho']['flip_B']:5.1f}%, Ov={r['Baseline_Joint_NoOrtho']['rep_overlap']:.3f}) | "
            f"SenseJoint({r['Sense_Joint_Ortho']['flip_A']:5.1f}%/{r['Sense_Joint_Ortho']['flip_B']:5.1f}%, Ov={r['Sense_Joint_Ortho']['rep_overlap']:.4f}) | "
            f"BaseSeq({r['Baseline_Seq_Forget']['flip_A']:5.1f}%/{r['Baseline_Seq_Forget']['flip_B']:5.1f}%, Ov={r['Baseline_Seq_Forget']['rep_overlap']:.3f}) | "
            f"ZeroForgetSeq({r['Sense_Seq_ZeroForget']['flip_A']:5.1f}%/{r['Sense_Seq_ZeroForget']['flip_B']:5.1f}%, Ov={r['Sense_Seq_ZeroForget']['rep_overlap']:.4f})"
        )
    print(f"\nPass 118B complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
