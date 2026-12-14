#!/usr/bin/env python3
"""
Pass 123: Quadruple-Hardening Red-Team (31 Adversarial Traps: 10 R1 + 7 R2 + 6 R3 + 8 R4)
for operator_senses_v5.py (22 Senses) + Live Flux-Balanced 3-Task Composable Grokking Proof.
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
import operator_senses_v5 as s5
import pass119_senses_v4_redteam_and_retest as p119
from pass122_pushing_senses_v4_to_the_frontiers import make_3task_dataset, ThreeTaskNet
from pass118b_100pct_composable_and_zero_forgetting import gram_ortho_grad, schedule_lr_wd


def run_round4_adversarial_traps():
    rng = np.random.default_rng(123)
    results = []

    # Trap 4.1: Sense #19 — Normal/Hermitian matrix must have normalized_peak_growth == 1.000
    A = rng.normal(size=(16, 16))
    H_norm = 0.5 * (A + A.T)
    r_n = s5.sense_transient_growth(H_norm)
    ok_41 = (abs(r_n["normalized_peak_growth"] - 1.0) < 1e-6 and r_n["regime"] == "Normal_or_Monotonic")
    results.append(("4.1 Normal Matrix Transient Guard (#19)", ok_41,
                    f"norm_peak={r_n['normalized_peak_growth']:.6f}, regime={r_n['regime']}"))

    # Trap 4.2: Sense #19 — Scale invariance (10x rescaling) + Short Chain vs Long Cascade separation
    N = 16; rho = 0.70
    B_long = rho * np.eye(N)
    for i in range(N - 1):
        B_long[i, i + 1] = 1.4
    t_norm = np.linalg.norm(B_long - rho * np.eye(N), "fro")
    A_short = rho * np.eye(N)
    for i in range(0, N, 2):
        A_short[i, i + 1] = t_norm / np.sqrt(N // 2)
    r_sh = s5.sense_transient_growth(A_short)
    r_lg = s5.sense_transient_growth(B_long)
    r_lg10 = s5.sense_transient_growth(10.0 * B_long)
    scale_err = abs(r_lg["normalized_peak_growth"] - r_lg10["normalized_peak_growth"]) / max(r_lg["normalized_peak_growth"], 1e-12)
    ok_42 = (r_lg["normalized_peak_growth"] > 1e6 * r_sh["normalized_peak_growth"]
             and r_lg["regime"] == "Deep_Cascade_Amplifier"
             and r_sh["regime"] == "Short_Local_Shear"
             and scale_err < 1e-9)
    results.append(("4.2 Cascade Depth & 10x Scale-Inv (#19)", ok_42,
                    f"short={r_sh['normalized_peak_growth']:.1f} ({r_sh['regime']}) vs long={r_lg['normalized_peak_growth']:.1e} ({r_lg['regime']}), sc_err={scale_err:.1e}"))

    # Trap 4.3: Sense #20 — Disjoint concentric spheres (Curved_Disjoint_Nested) vs True Collision
    U, _ = np.linalg.qr(rng.normal(size=(16, 3)))
    zA = rng.normal(size=(200, 3)); zA /= np.linalg.norm(zA, axis=1, keepdims=True)
    zB = rng.normal(size=(200, 3)); zB /= np.linalg.norm(zB, axis=1, keepdims=True)
    HA = (1.0 * zA) @ U.T
    HB_disj = (3.0 * zB) @ U.T
    HB_coll = (1.0 * zB) @ U.T
    m_disj = s5.sense_nonlinear_manifold(HA, HB_disj, k=8)
    m_coll = s5.sense_nonlinear_manifold(HA, HB_coll, k=8)
    ok_43 = (m_disj["manifold_regime"] == "Curved_Disjoint_Nested" and m_disj["knn_cross_purity"] == 0.0
             and m_coll["manifold_regime"] == "True_Manifold_Collision" and m_coll["knn_cross_purity"] > 0.35)
    results.append(("4.3 Curved Disjoint vs Collision (#20)", ok_43,
                    f"disj={m_disj['manifold_regime']} (cross={m_disj['knn_cross_purity']}) | coll={m_coll['manifold_regime']} (cross={m_coll['knn_cross_purity']})"))

    # Trap 4.4: Sense #20 — 1D Spiral in R^12 (Levina-Bickel MLE ~ 1.0 vs linear eff_rank = 12.0, scale invariant!)
    t = np.linspace(0, 6 * np.pi, 300)
    H_sp = np.column_stack([np.cos(k * t) if k % 2 == 0 else np.sin(k * t) for k in range(1, 13)])
    m_sp = s5.sense_nonlinear_manifold(H_sp, k=8)
    m_sp100 = s5.sense_nonlinear_manifold(100.0 * H_sp, k=8)
    ok_44 = (0.75 <= m_sp["d_intrinsic_mle"] <= 1.35 and m_sp["nonlinearity_ratio"] > 8.0
             and abs(m_sp["d_intrinsic_mle"] - m_sp100["d_intrinsic_mle"]) < 1e-6)
    results.append(("4.4 1D Spiral MLE & 100x Scale-Inv (#20)", ok_44,
                    f"d_mle={m_sp['d_intrinsic_mle']} (100x={m_sp100['d_intrinsic_mle']}), lin_rk={m_sp['linear_eff_rank']}, ratio={m_sp['nonlinearity_ratio']}x"))

    # Trap 4.5: Sense #21 — 3-Way XOR Synergy (S_3 ~ 1.0) vs Additive Sum (S_3 ~ 0.0)
    N = 400
    x1 = rng.choice([-1.0, 1.0], size=N)
    x2 = rng.choice([-1.0, 1.0], size=N)
    syn_xor = s5.sense_higher_order_synergy(x1, x2, x1 * x2)
    syn_add = s5.sense_higher_order_synergy(x1, x2, x1 + x2)
    ok_45 = (syn_xor["synergy_S3"] > 0.95 and syn_xor["regime"] == "Strong_3Way_Synergy"
             and syn_add["synergy_S3"] < 0.02 and syn_add["regime"] == "Additive_Pairwise_Dominated")
    results.append(("4.5 3-Way XOR vs Additive Sum (#21)", ok_45,
                    f"XOR(S3={syn_xor['synergy_S3']}, {syn_xor['regime']}) | Sum(S3={syn_add['synergy_S3']}, {syn_add['regime']})"))

    # Trap 4.6: Sense #21 — High-D Random Noise Anti-Overfitting Trap (must stay ~0.0 on held-out!)
    X_rnd = rng.normal(size=(300, 6))
    Y_rnd = rng.normal(size=(300, 6))
    Z_rnd = rng.normal(size=(300, 2))
    syn_null = s5.sense_higher_order_synergy(X_rnd, Y_rnd, Z_rnd)
    ok_46 = (syn_null["synergy_S3"] < 0.05 and syn_null["regime"] == "Independent_or_Null")
    results.append(("4.6 High-D Noise Held-Out Guard (#21)", ok_46,
                    f"S3={syn_null['synergy_S3']}, regime={syn_null['regime']}"))

    # Trap 4.7: Sense #22 — Starved vs Balanced vs Imbalanced Subspace Flux
    f_starv = s5.sense_flux_balance([0.05, 0.04, 0.06], [1.0, 1.0, 1.0])
    f_imbal = s5.sense_flux_balance([0.30, 2.50, 2.40], [1.0, 1.0, 1.0])
    f_bal = s5.sense_flux_balance([2.10, 2.05, 1.95], [1.0, 1.0, 1.0])
    ok_47 = (f_starv["regime"] == "Starved_Collapse_Risk"
             and f_imbal["regime"] == "Imbalanced_Subspace_Flux"
             and f_bal["regime"] == "Balanced_Vital_Flux")
    results.append(("4.7 Flux Starvation/Imbalance Guard (#22)", ok_47,
                    f"starv={f_starv['regime']} | imbal={f_imbal['regime']} | bal={f_bal['regime']}"))

    # Trap 4.8: Sense #22 — Overdriven Memorization Guard
    f_over = s5.sense_flux_balance([40.0, 38.0], [0.5, 0.5])
    ok_48 = (f_over["regime"] == "Overdriven_Memorization_Risk")
    results.append(("4.8 Overdriven Memorization Guard (#22)", ok_48, f"phi_max={f_over['phi_max']}, regime={f_over['regime']}"))

    return results


def live_flux_balanced_3task_proof():
    """
    Frontier 4 Follow-Up guided by Sense #22:
    In Pass 122, dividing CE by 3*N starved each of the 3 orthogonal subspaces relative to wd.
    Using full per-task CE (dlog /= N, matching 1-task driving flux per orthogonal subspace!)
    with H=240, wd: 0.90 -> 0.02, lam_ov=0.25 -> test if ALL THREE tasks hit ~95-100%!
    """
    ts = time.perf_counter()
    p, H, seed = 23, 240, 1221
    tasks, in_dim = make_3task_dataset(p=p, train_frac=0.65, seed=seed)
    net = ThreeTaskNet(in_dim, H, p, seed=seed)
    sg, ss = 2400, 800

    for st in range(1, sg + ss + 1):
        lr, wd = schedule_lr_wd(st, sg, ss, lr_hi=0.012, lr_lo=0.001, wd_hi=0.90, wd_lo=0.02)
        fwds = [net.forward(t["X_tr"]) for t in tasks]
        dlogs = []
        for idx, t in enumerate(tasks):
            logits = fwds[idx][4]; Y = t["Y_tr"]; N = len(Y)
            ls = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(ls); probs = ex / np.sum(ex, axis=1, keepdims=True)
            dlog = probs; dlog[np.arange(N), Y] -= 1.0; dlog /= N  # FULL per-subspace driving flux!
            dlogs.append(dlog)

        dh1_ov = [np.zeros_like(fwds[i][1]) for i in range(3)]
        dh2_ov = [np.zeros_like(fwds[i][3]) for i in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                _, g1i, g1j = gram_ortho_grad(fwds[i][1], fwds[j][1])
                _, g2i, g2j = gram_ortho_grad(fwds[i][3], fwds[j][3])
                dh1_ov[i] += 0.25 * g1i; dh1_ov[j] += 0.25 * g1j
                dh2_ov[i] += 0.25 * g2i; dh2_ov[j] += 0.25 * g2j

        g_in = np.zeros_like(net.W_in); g_rec = np.zeros_like(net.W_rec); g_out = np.zeros_like(net.W_out)
        for i, t in enumerate(tasks):
            z1, h1, z2, h2, _ = fwds[i]
            g_out += h2.T @ dlogs[i]
            dh2 = (dlogs[i] @ net.W_out.T) + dh2_ov[i]
            dz2 = dh2 * (z2 > 0.0)
            g_rec += h1.T @ dz2
            dh1 = (dz2 @ net.W_rec.T) + dh1_ov[i]
            dz1 = dh1 * (z1 > 0.0)
            g_in += t["X_tr"].T @ dz1

        g = {"W_in": g_in, "W_rec": g_rec, "W_out": g_out}
        net.t += 1
        b1, b2, eps = 0.9, 0.98, 1e-8
        for k in net.params:
            W = getattr(net, k); gk = g[k]
            net.m[k] = b1 * net.m[k] + (1 - b1) * gk
            net.v[k] = b2 * net.v[k] + (1 - b2) * (gk ** 2)
            mhat = net.m[k] / (1 - b1 ** net.t)
            vhat = net.v[k] / (1 - b2 ** net.t)
            W -= lr * (mhat / (np.sqrt(vhat) + eps) + wd * W)

    fA, hA = net.eval_task(tasks[0])
    fB, hB = net.eval_task(tasks[1])
    fC, hC = net.eval_task(tasks[2])
    ovAB = s5.sense_subspace_interference(hA, hB)["gram_overlap"]
    ovAC = s5.sense_subspace_interference(hA, hC)["gram_overlap"]
    ovBC = s5.sense_subspace_interference(hB, hC)["gram_overlap"]
    tg = s5.sense_transient_growth(net.W_rec)
    print(
        f"  [Flux-Balanced 3-Task Ortho | {time.perf_counter()-ts:5.1f}s] "
        f"Flip A/B/C = {fA:5.1f}% / {fB:5.1f}% / {fC:5.1f}% | "
        f"RepOv = {ovAB:.4f}/{ovAC:.4f}/{ovBC:.4f} | "
        f"Sense #19 Transient: norm_peak={tg['normalized_peak_growth']:.1f}, depth={tg['cascade_depth']} ({tg['regime']})",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    # Part 1: Zero-regression check on all 6 Round-3 traps using s5
    p119.s4 = s5
    r3 = p119.run_round3_adversarial_traps()
    r3_pass = sum(1 for _, ok, _ in r3 if ok)
    print("=" * 104)
    print(f"PASS 123 PART 1: ZERO-REGRESSION CHECK ON ROUND-3 (v4) TRAPS -> {r3_pass}/{len(r3)} PASS")
    print("=" * 104)

    print("\n" + "=" * 104)
    print("PASS 123 PART 2: 8 NEW ROUND-4 ADVERSARIAL TRAPS (SENSES #19-#22)")
    print("=" * 104)
    r4 = run_round4_adversarial_traps()
    r4_pass = 0
    for name, ok, detail in r4:
        r4_pass += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} -> {detail}")
    print(f"  Round-4 Score: {r4_pass}/{len(r4)} PASS")

    print("\n" + "=" * 104)
    print("PASS 123 PART 3: LIVE FLUX-BALANCED 3-TASK COMPOSABLE GROKKING PROOF (SENSE #17 + SENSE #22)")
    print("=" * 104)
    live_flux_balanced_3task_proof()
    print(f"\nPass 123 complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
