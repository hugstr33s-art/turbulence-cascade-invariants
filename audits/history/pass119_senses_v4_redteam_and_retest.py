#!/usr/bin/env python3
"""
Pass 119: Triple-Hardening Red-Team & Live Retest of operator_senses_v4.py (18 Senses).
  Part 1: Zero-regression verification on all 10 Round-1 + 7 Round-2 traps (Passes 115/115B).
  Part 2: 6 NEW Round-3 adversarial traps targeting v4 upgrades & Senses #17-#18.
  Part 3: Live Domain #8 retest (Memorized vs Grokked vs Baseline Joint vs Sense Joint Ortho)
          audited through Senses #1-#18.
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
import operator_senses_v4 as s4
import pass115b_verify_and_round2_redteam as p115b
from pass118_geometric_reasoning_and_forgetting_senses import make_dataset
from pass118b_100pct_composable_and_zero_forgetting import GeometricNet118B, schedule_lr_wd


def run_round3_adversarial_traps():
    rng = np.random.default_rng(119)
    results = []

    # Trap 3.1: Zero-matrix / weight-decay collapse (caught in Pass 118B: EffRk = 4.8e26)
    M_zero = np.ones((32, 32)) * 1e-16
    rk_z = s4.sense_svd_effective_rank(M_zero)
    prof_z = s4.sense_general_nonhermitian_profile(M_zero)
    ok_31 = (rk_z["collapsed"] is True and rk_z["eff_rank"] == 0.0 and np.isfinite(prof_z["K_p90_active"]))
    results.append(("3.1 Zero-Matrix Collapse Guard", ok_31, f"collapsed={rk_z['collapsed']}, eff_rank={rk_z['eff_rank']}"))

    # Trap 3.2: Dead-neuron Jordan-block Petermann contamination (caught in Pass 118B: K_p90 = 95,599)
    # Build a healthy 16x16 non-normal block (K_p90 ~ 5-50) padded with 16 dead/zero neurons + tiny nilpotent dust
    A_blk = rng.normal(0.0, 1.0, size=(16, 16))
    p_clean = s4.sense_general_nonhermitian_profile(A_blk)
    M_pad = np.zeros((32, 32))
    M_pad[:16, :16] = A_blk
    # Add tiny nilpotent Jordan dust in dead block
    for i in range(16, 31):
        M_pad[i, i + 1] = 1e-8
    p_pad = s4.sense_general_nonhermitian_profile(M_pad)
    ok_32 = (p_pad["K_p90"] > 1e5 and abs(p_pad["K_p90_active"] - p_clean["K_p90_active"]) / max(p_clean["K_p90_active"], 1e-9) < 0.05)
    results.append(("3.2 Dead-Block Jordan Petermann Guard", ok_32,
                    f"K_raw={p_pad['K_p90']:.0f} vs K_act={p_pad['K_p90_active']:.2f} (clean={p_clean['K_p90_active']:.2f})"))

    # Trap 3.3: Signed/zero-mean orthogonal vs identical subspaces (Sense #17)
    Q, _ = np.linalg.qr(rng.normal(size=(40, 12)))
    QA, QB = Q[:, :6], Q[:, 6:12]
    HA = rng.normal(size=(100, 6)) @ QA.T  # signed, zero-mean!
    HB_orth = rng.normal(size=(100, 6)) @ QB.T
    HB_same = rng.normal(size=(100, 6)) @ QA.T
    r_orth = s4.sense_subspace_interference(HA, HB_orth)
    r_same = s4.sense_subspace_interference(HA, HB_same)
    ok_33 = (r_orth["max_cos_angle"] < 1e-6 and r_orth["regime"] == "Orthogonal_Composable"
             and r_same["mean_cos_angle"] > 0.999 and r_same["regime"] == "Crowded_Destructive")
    results.append(("3.3 Signed/Zero-Mean Subspace Angles (#17)", ok_33,
                    f"orth_cos={r_orth['max_cos_angle']:.5f} ({r_orth['regime']}) | same_cos={r_same['mean_cos_angle']:.4f} ({r_same['regime']})"))

    # Trap 3.4: 1000x amplitude scale-mismatch invariance in Sense #17
    r_sc = s4.sense_subspace_interference(HA, 1000.0 * HB_same)
    ok_34 = (abs(r_sc["gram_overlap"] - r_same["gram_overlap"]) < 1e-6 and abs(r_sc["mean_cos_angle"] - r_same["mean_cos_angle"]) < 1e-6)
    results.append(("3.4 1000x Scale-Mismatch Invariance (#17)", ok_34,
                    f"gram_ov={r_sc['gram_overlap']:.4f}, mean_cos={r_sc['mean_cos_angle']:.4f}"))

    # Trap 3.5: Operator cross-block leakage (block-diagonal W vs coupled W)
    W_diag = QA @ rng.normal(size=(6, 6)) @ QA.T + QB @ rng.normal(size=(6, 6)) @ QB.T
    W_coup = QA @ rng.normal(size=(6, 6)) @ QB.T + QB @ rng.normal(size=(6, 6)) @ QA.T
    r_wdiag = s4.sense_subspace_interference(HA, HB_orth, W=W_diag)
    r_wcoup = s4.sense_subspace_interference(HA, HB_orth, W=W_coup)
    ok_35 = (r_wdiag["cross_block_leakage"] < 1e-6 and r_wcoup["cross_block_leakage"] > 0.99)
    results.append(("3.5 Operator Cross-Block Leakage (#17)", ok_35,
                    f"diag_leak={r_wdiag['cross_block_leakage']:.5f} vs coup_leak={r_wcoup['cross_block_leakage']:.4f}"))

    # Trap 3.6: Sense #18 Counterfactual Latent Shift Coherence (geometric rotation vs isotropic memorization)
    theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    H_circ = np.zeros((180, 32))
    H_circ_pert = np.zeros((180, 32))
    dth = 2 * np.pi / 23.0
    H_circ[:, 0] = np.cos(theta); H_circ[:, 1] = np.sin(theta)
    H_circ_pert[:, 0] = np.cos(theta + dth); H_circ_pert[:, 1] = np.sin(theta + dth)
    H_mem = rng.normal(size=(180, 32))
    H_mem_pert = rng.normal(size=(180, 32))
    c_geo = s4.sense_counterfactual_coherence(H_circ, H_circ_pert, ok_base=np.ones(180, dtype=bool), ok_pert=np.ones(180, dtype=bool))
    c_mem = s4.sense_counterfactual_coherence(H_mem, H_mem_pert, ok_base=np.ones(180, dtype=bool), ok_pert=np.zeros(180, dtype=bool))
    ok_36 = (c_geo["shift_eff_rank"] < 2.5 and c_geo["shift_top2_concentration"] > 0.99 and c_geo["fragility_gap_pct"] == 0.0
             and c_mem["shift_eff_rank"] > 15.0 and c_mem["fragility_gap_pct"] == 100.0)
    results.append(("3.6 Counterfactual Shift Coherence (#18)", ok_36,
                    f"geo(rk={c_geo['shift_eff_rank']}, top2={c_geo['shift_top2_concentration']}) vs mem(rk={c_mem['shift_eff_rank']}, gap={c_mem['fragility_gap_pct']}%)"))

    return results


def run_live_domain8_v4_audit():
    p, H, seed = 23, 160, 1183
    taskA, taskB, in_dim = make_dataset(p=p, train_frac=0.65, seed=seed)

    def audit(name, net):
        eA = net.eval_task(taskA)
        eB = net.eval_task(taskB)
        _, _, _, h2A_p, logA_p = net.forward(taskA["X_pert"])
        okA = (np.argmax(net.forward(taskA["X_te"])[4], axis=1) == taskA["Y_te"])
        okA_p = (np.argmax(logA_p, axis=1) == taskA["Y_pert"])
        prof = s4.sense_general_nonhermitian_profile(net.W_rec)
        s17 = s4.sense_subspace_interference(eA["h2_te"], eB["h2_te"], W=net.W_rec)
        s18 = s4.sense_counterfactual_coherence(eA["h2_te"], h2A_p, ok_base=okA, ok_pert=okA_p)
        print(
            f"  {name:22s} | FlipA/B={eA['flip_rate']*100:5.1f}/{eB['flip_rate']*100:5.1f}% | "
            f"K_act={prof['K_p90_active']:6.1f} (raw={prof['K_p90']:7.1f}) | "
            f"S17[Ov={s17['gram_overlap']:.3f}, cos={s17['mean_cos_angle']:.3f}, leak={s17['cross_block_leakage']:.3f}, {s17['regime'][:10]}] | "
            f"S18[dH_rk={s18['shift_eff_rank']:4.1f}, top2={s18['shift_top2_concentration']:.2f}, gap={s18['fragility_gap_pct']:4.1f}%]",
            flush=True,
        )

    # 1. Memorized A
    net_mem = GeometricNet118B(in_dim, H, p, seed=seed)
    for _ in range(300):
        net_mem.step(taskA["X_tr"], taskA["Y_tr"], lr=0.01, wd=0.0)
    audit("Memorized_A", net_mem)

    # 2. Baseline Joint (No Ortho)
    net_base = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 3301):
        lr, wd = schedule_lr_wd(st, 2400, 900, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_base.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                            lr=lr, wd=wd, lam_ov1=0.0, lam_ov2=0.0)
    audit("Baseline_Joint", net_base)

    # 3. Sense Joint Ortho (100% / 100% Seed 1183)
    net_ortho = GeometricNet118B(in_dim, H, p, seed=seed)
    for st in range(1, 3301):
        lr, wd = schedule_lr_wd(st, 2400, 900, lr_hi=0.012, lr_lo=0.001, wd_hi=0.85, wd_lo=0.02)
        net_ortho.step_joint(taskA["X_tr"], taskA["Y_tr"], taskB["X_tr"], taskB["Y_tr"],
                             lr=lr, wd=wd, lam_ov1=0.25, lam_ov2=0.25)
    audit("Sense_Joint_Ortho", net_ortho)


def main():
    t0 = time.perf_counter()
    # Swap s3 -> s4 inside pass115b to run ALL 10 Round-1 + 7 Round-2 traps against v4!
    p115b.s3 = s4
    print("=" * 108)
    print("PASS 119 PART 1: ZERO-REGRESSION VERIFICATION OF operator_senses_v4.py ON ROUND-1 (10) & ROUND-2 (7)")
    print("=" * 108)
    p115b.main()

    print("\n" + "=" * 108)
    print("PASS 119 PART 2: 6 NEW ROUND-3 ADVERSARIAL TRAPS (v4 FIXES + SENSES #17 & #18)")
    print("=" * 108)
    r3 = run_round3_adversarial_traps()
    r3_pass = 0
    for name, ok, detail in r3:
        r3_pass += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} -> {detail}")
    print(f"  Round-3 Score: {r3_pass}/{len(r3)} PASS")

    print("\n" + "=" * 108)
    print("PASS 119 PART 3: LIVE DOMAIN #8 AUDIT THROUGH operator_senses_v4.py (SENSES #1-#18, SEED 1183)")
    print("=" * 108)
    run_live_domain8_v4_audit()
    print(f"\nPass 119 complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
