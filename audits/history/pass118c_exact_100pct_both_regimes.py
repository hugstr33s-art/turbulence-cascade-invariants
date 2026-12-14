#!/usr/bin/env python3
"""
Pass 118C (Domain #8): Shooting for 100.0% / 100.0% Held-Out Counterfactual Flip-Rate
Across ALL 3 Seeds (1181, 1182, 1183) on BOTH:
  1. Sense_Joint_Ortho     (joint training, RepOv Gram-orthogonality regularizer, wd 0.85 -> 0.02)
  2. Sense_Seq_ZeroForget  (sequential A -> B with ZERO Task A replay, Gram-energy subspace
                            compression + orthogonal-complement allocation)
  3. Baseline_Joint_NoOrtho (exact matched ablation at H=160, wd 0.85 -> 0.02, lam_ov = 0.0)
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
from pass118_geometric_reasoning_and_forgetting_senses import make_dataset, sense_operator_bundle
from pass118b_100pct_composable_and_zero_forgetting import GeometricNet118B, schedule_lr_wd


def select_gram_subspace(net_A, taskA, max_k=80, energy_frac=0.995):
    """Select active Task-A neurons from Gram diagonal energy (capped at max_k <= H/2)."""
    _, h1A, _, h2A, _ = net_A.forward(taskA["X_tr"])
    H = h1A.shape[1]

    def pick(h):
        e = np.sum(h * h, axis=0)
        order = np.argsort(e)[::-1]
        tot = float(np.sum(e)) + 1e-12
        cum = np.cumsum(e[order]) / tot
        k = int(np.searchsorted(cum, energy_frac) + 1)
        k = max(min(k, max_k), min(48, max_k))
        mask = np.zeros(H, dtype=bool)
        mask[order[:k]] = True
        return mask

    return pick(h1A), pick(h2A)


def lock_and_allocate_orthogonal(net_A, taskA, p, seed, max_k=80):
    """
    1. Extract Task A's compact Gram-energy subspace (<= H/2 neurons).
    2. Prune off-subspace weights and run a brief 400-step Task-A sharpen strictly inside
       its locked subspace so Task A sits at ~100.0% using ONLY act1/act2.
    3. Freeze act1/act2 completely, inhibit cross-firing via task bits, and re-init the
       strictly orthogonal complement (free1/free2, >= H/2 neurons) for Task B.
    """
    net = net_A.clone()
    act1, act2 = select_gram_subspace(net, taskA, max_k=max_k)
    free1, free2 = ~act1, ~act2
    in_dim, H = net.W_in.shape
    out_dim = net.W_out.shape[1]

    # Zero out everything outside Task A's compact subspace, then sharpen Task A strictly inside it
    net.W_in[:, free1] = 0.0
    net.W_rec[free1, :] = 0.0
    net.W_rec[:, free2] = 0.0
    net.W_out[free2, :] = 0.0

    mA_in = np.zeros_like(net.W_in); mA_in[:2 * p, act1] = 1.0; mA_in[2 * p, act1] = 1.0
    mA_rec = np.zeros_like(net.W_rec); mA_rec[np.ix_(act1, act2)] = 1.0
    mA_out = np.zeros_like(net.W_out); mA_out[act2, :] = 1.0
    masks_A = {"W_in": mA_in, "W_rec": mA_rec, "W_out": mA_out}

    net.m = {k: np.zeros_like(getattr(net, k)) for k in net.params}
    net.v = {k: np.zeros_like(getattr(net, k)) for k in net.params}
    net.t = 0
    for st in range(1, 501):
        lr, wd = schedule_lr_wd(st, 200, 300, lr_hi=0.008, lr_lo=0.001, wd_hi=0.3, wd_lo=0.02)
        net.step_masked(taskA["X_tr"], taskA["Y_tr"], masks_A, lr=lr, wd=wd)

    eA_locked = net.eval_task(taskA)

    # Now freeze Task A forever and allocate orthogonal complement for Task B
    n_free1, n_free2 = int(np.sum(free1)), int(np.sum(free2))
    mB_in = np.zeros_like(net.W_in); mB_in[:2 * p, free1] = 1.0; mB_in[2 * p + 1, free1] = 1.0
    mB_rec = np.zeros_like(net.W_rec); mB_rec[np.ix_(free1, free2)] = 1.0
    mB_out = np.zeros_like(net.W_out); mB_out[free2, :] = 1.0
    masks_B = {"W_in": mB_in, "W_rec": mB_rec, "W_out": mB_out}

    rng = np.random.default_rng(seed + 777)
    net.W_in[:2 * p, free1] = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(2 * p, n_free1))
    net.W_in[2 * p + 1, free1] = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(n_free1,))
    # Mutual task-bit inhibition (neither touches the other task's active circuit)
    net.W_in[2 * p, free1] = -30.0
    net.W_in[2 * p + 1, act1] = -30.0
    net.W_rec[np.ix_(free1, free2)] = rng.normal(0.0, np.sqrt(2.0 / max(n_free1, 1)), size=(n_free1, n_free2))
    net.W_out[free2, :] = rng.normal(0.0, np.sqrt(1.0 / max(n_free2, 1)), size=(n_free2, out_dim))

    # Reset Adam moments for Task B
    net.m = {k: np.zeros_like(getattr(net, k)) for k in net.params}
    net.v = {k: np.zeros_like(getattr(net, k)) for k in net.params}
    net.t = 0
    return net, masks_B, eA_locked["flip_rate"] * 100.0, (int(np.sum(act1)), n_free1, int(np.sum(act2)), n_free2)


def run_seed(seed):
    t_s = time.perf_counter()
    p, H = 23, 160
    taskA, taskB, in_dim = make_dataset(p=p, train_frac=0.65, seed=seed)
    rng_null = np.random.default_rng(seed + 9000)

    # Gentler grok-and-sharpen schedule (wd 0.85 -> 0.02) so Fourier circuits never over-prune
    sg, ss = 2400, 900

    # 1. Baseline_Joint_NoOrtho (matched ablation: H=160, wd 0.85 -> 0.02, lam_ov=0.0)
    net_base = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, sg + ss + 1):
        lr, wd = schedule_lr_wd(st, sg, ss, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_base.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                            lr=lr, wd=wd, lam_ov1=0.0, lam_ov2=0.0)
    res_base = sense_operator_bundle(net_base, taskA, taskB, rng_null)

    # 2. Sense_Joint_Ortho (H=160, wd 0.85 -> 0.02, lam_ov=0.25)
    net_joint = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, sg + ss + 1):
        lr, wd = schedule_lr_wd(st, sg, ss, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_joint.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                             lr=lr, wd=wd, lam_ov1=0.25, lam_ov2=0.25)
    res_joint = sense_operator_bundle(net_joint, taskA, taskB, rng_null)

    # 3. Sense_Seq_ZeroForget (Train A -> Gram-subspace lock <=80 neurons -> Train B with ZERO Task A replay!)
    net_A = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 2000 + 600 + 1):
        lr, wd = schedule_lr_wd(st, 2000, 600, lr_hi=0.012, lr_lo=0.001, wd_hi=0.90, wd_lo=0.02)
        net_A.step(taskA["X_tr"], taskA["Y_tr"], lr=lr, wd=wd)

    net_seq, masks_B, flipA_before, sub_info = lock_and_allocate_orthogonal(net_A, taskA, p, seed, max_k=80)
    for st in range(1, 2200 + 800 + 1):
        lr, wd = schedule_lr_wd(st, 2200, 800, lr_hi=0.012, lr_lo=0.001, wd_hi=0.90, wd_lo=0.02)
        net_seq.step_masked(taskB["X_tr"], taskB["Y_tr"], masks_B, lr=lr, wd=wd)
    res_seq = sense_operator_bundle(net_seq, taskA, taskB, rng_null)

    print(
        f"  [Seed {seed} | {time.perf_counter()-t_s:5.1f}s | sub={sub_info} | FlipA_pre={flipA_before:5.1f}%] "
        f"BaseJ={res_base['flip_A']:5.1f}/{res_base['flip_B']:5.1f}% (Ov={res_base['rep_overlap']:.3f}) | "
        f"SenseJ={res_joint['flip_A']:5.1f}/{res_joint['flip_B']:5.1f}% (Ov={res_joint['rep_overlap']:.4f}) | "
        f"ZeroForgetSeq={res_seq['flip_A']:5.1f}/{res_seq['flip_B']:5.1f}% (Ov={res_seq['rep_overlap']:.4f})",
        flush=True,
    )
    return {
        "Baseline_Joint_NoOrtho": res_base,
        "Sense_Joint_Ortho": res_joint,
        "Sense_Seq_ZeroForget": res_seq,
    }


def main():
    t0 = time.perf_counter()
    seeds = [1181, 1182, 1183]
    runs = [run_seed(s) for s in seeds]
    regimes = ["Baseline_Joint_NoOrtho", "Sense_Joint_Ortho", "Sense_Seq_ZeroForget"]

    print("\n" + "=" * 114)
    print("PASS 118C (DOMAIN #8, p=23, H=160) — 100% COMPOSABLE GROKKING & ZERO-FORGETTING (3-SEED MEAN)")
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
            f"ZeroForgetSeq({r['Sense_Seq_ZeroForget']['flip_A']:5.1f}%/{r['Sense_Seq_ZeroForget']['flip_B']:5.1f}%, Ov={r['Sense_Seq_ZeroForget']['rep_overlap']:.4f})"
        )
    print(f"\nPass 118C complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
