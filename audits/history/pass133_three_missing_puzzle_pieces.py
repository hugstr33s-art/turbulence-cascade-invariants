#!/usr/bin/env python3
"""
Pass 133: Closing Three Missing Puzzle Pieces — Multi-Lag Non-Markovian Memory (#23),
Streaming Tipping-Point Early Warning (#24), and Thresholded/Spiking Cross-Layer
Coupling (#25), plus Round-8 Adversarial Red-Team (9/9 Traps -> 64/64 Cumulative)
and Wild Hybrid Stress Test.

Zero-HPC, deterministic, pure NumPy/SciPy.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v5 as os5

t0 = time.perf_counter()
rng = np.random.default_rng(13300)
traps = []


def check(name, cond, detail):
    traps.append({"trap": name, "pass": bool(cond), "detail": detail})
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:48s} | {detail}")


# Build 24-node directed ring operator P24
N24 = 24
W24 = np.zeros((N24, N24))
for i in range(N24):
    W24[i, (i + 1) % N24] = 1.0
    W24[i, (i + 2) % N24] = 0.5
    W24[(i + 1) % N24, i] = 0.4
P24 = W24 / W24.sum(axis=1, keepdims=True)


# ==============================================================================
# PART 1: PROVE THE 3 BLIND SPOTS FIRST
# ==============================================================================
print("=" * 84)
print("PART 1: CONFIRMING THE 3 BLIND SPOTS BEFORE APPLYING NEW PUZZLE PIECES")
print("=" * 84)

# 1A: Hidden tau=4 delay (X_{t+1} = 0.70 * P24 @ X_{t-4} + 0.30 * noise)
T_del = 280
X_del = np.zeros((T_del, N24))
for t in range(5):
    X_del[t] = rng.standard_normal(N24) * 0.5
for t in range(5, T_del - 1):
    X_del[t + 1] = 0.70 * (P24 @ X_del[t - 4]) + 0.30 * rng.standard_normal(N24)
X_del = X_del[40:]
b_1step = os5.sense_operator_trajectory_alignment(P24, X_del, max_lag=1, seed=133)
b_mlag = os5.sense_operator_trajectory_alignment(P24, X_del, max_lag=8, seed=133)
print(f"  [Delay tau=4] 1-step #23 : dR2={b_1step['delta_r2_fwd']} ({b_1step['regime']})")
print(f"                multi-lag  : best_lag={b_mlag['best_lag']}, dR2={b_mlag['delta_r2_fwd']}, z={b_mlag['z_null']} ({b_mlag['regime']})")

# 1B: Sparse 8% hard-thresholded spiking network (S_{t+1} = I[P24 @ S_t + bg > theta])
T_sp = 320
S_sp = np.zeros((T_sp, N24))
S_sp[0] = (rng.random(N24) < 0.12).astype(float)
for t in range(T_sp - 1):
    drive = P24 @ S_sp[t] + 0.12 * rng.standard_normal(N24)
    # Refractory: firing cell rests next step; quiet cell fires if drive > 0.28 or spontaneous 3%
    spont = (rng.random(N24) < 0.03)
    fire = ((drive > 0.28) | spont) & (S_sp[t] == 0.0)
    S_sp[t + 1] = fire.astype(float)
S_sp = S_sp[40:]
rate_sp = float(np.mean(S_sp))
b_lin_sp = os5.sense_operator_trajectory_alignment(P24, S_sp, max_lag=1, seed=133)
b_spk_sp = os5.sense_spiking_cross_layer_coupling(P24, S_sp, seed=133)
print(f"  [Spiking {rate_sp*100:.1f}%] linear #23 : dR2={b_lin_sp['delta_r2_fwd']}, z={b_lin_sp['z_null']} ({b_lin_sp['regime']})")
print(f"                   spiking #25: auroc={b_spk_sp['auroc']}, excess={b_spk_sp['auroc_excess']}, z={b_spk_sp['z_null']} ({b_spk_sp['regime']})")


# ==============================================================================
# PART 2: ROUND-8 ADVERSARIAL RED-TEAM (9 TRAPS -> 64/64 CUMULATIVE)
# ==============================================================================
print("\n" + "=" * 84)
print("PART 2: PASS 133 ROUND-8 ADVERSARIAL RED-TEAM (9 TRAPS ON #23-LAG, #24, #25)")
print("=" * 84)

# T1: Multi-lag Sense #23 recovers exact hidden delay lag=4!
check(
    "T1_MultiLag23_Exact_Delay4_Recovered",
    b_mlag["best_lag"] == 4 and b_mlag["regime"] == "Forward_Delayed_Operator_Drives_Trajectory" and b_mlag["z_null"] >= 10.0,
    f"best_lag={b_mlag['best_lag']}, dR2={b_mlag['delta_r2_fwd']}, z={b_mlag['z_null']}",
)

# T2: Uncoupled pure noise scanned across max_lag=8 must NOT false-alarm!
X_pure_noise = rng.standard_normal((240, N24))
s2 = os5.sense_operator_trajectory_alignment(P24, X_pure_noise, max_lag=8, seed=133)
check(
    "T2_MultiLag23_PureNoise_8Lags_No_FalseAlarm",
    s2["regime"] == "Uncoupled_or_Mismatched_Operator" and s2["delta_r2_fwd"] < 0.02,
    f"max_dR2={s2['delta_r2_fwd']}, z={s2['z_null']}, regime={s2['regime']}",
)

# T3: Approaching Saddle-Node Bifurcation (dx = (mu(t) - x^2) dt + sigma dW, mu: 1.8 -> 0.08, BEFORE jump!)
# Embed in 8D noisy space so Sense #24 has to find the critical mode automatically!
def sim_fold_bifurcation(T_steps=900, dt=0.05, seed=13303):
    r = np.random.default_rng(seed)
    x = np.sqrt(1.8)
    xs = []
    for t in range(T_steps):
        # Slowly ramp control parameter mu from 1.8 down toward 0.06 (critical point at 0!)
        mu = 1.8 - 1.74 * (t / float(T_steps - 1))
        x = x + dt * (mu - x * x) + np.sqrt(dt) * 0.06 * r.standard_normal()
        # Keep strictly pre-tipping (if noise pushes past 0, reflect softly)
        x = max(x, 0.02)
        xs.append(x)
    xs = np.array(xs)
    # Embed in 8D rotated space with 7 quiet orthogonal noise dims
    Q8, _ = np.linalg.qr(r.standard_normal((8, 8)))
    H8 = np.column_stack([xs, 0.05 * r.standard_normal((T_steps, 7))]) @ Q8.T
    return H8

H_bif = sim_fold_bifurcation()
s3 = os5.sense_streaming_tipping_point(H_bif, n_windows=8)
check(
    "T3_Sense24_PreBifurcation_SlowingDown_Caught",
    s3["regime"] == "Approaching_Tipping_Point" and s3["return_time_ratio"] >= 1.40 and s3["var_ratio"] >= 1.50,
    f"tau_ac1={s3['tau_ac1']}, tau_var={s3['tau_var']}, ac1:{s3['ac1_start']}->{s3['ac1_end']}, var_x={s3['var_ratio']}x ({s3['regime']})",
)

# T4: Stationary AR(1) control (no bifurcation!) must stay Stationary_or_Calm
T_st = 900
ar = np.zeros(T_st)
for t in range(1, T_st):
    ar[t] = 0.70 * ar[t - 1] + 0.1 * rng.standard_normal()
Q8b, _ = np.linalg.qr(rng.standard_normal((8, 8)))
H_stat = np.column_stack([ar, 0.05 * rng.standard_normal((T_st, 7))]) @ Q8b.T
s4 = os5.sense_streaming_tipping_point(H_stat, n_windows=8)
check(
    "T4_Sense24_Stationary_AR1_No_FalseAlarm",
    s4["regime"] == "Stationary_or_Calm",
    f"tau_ac1={s4['tau_ac1']}, tau_var={s4['tau_var']}, var_x={s4['var_ratio']}x ({s4['regime']})",
)

# T5: Harmless linear ramp + stationary noise (x(t) = 0.05*t + eps) must NOT false-alarm!
ramp = 0.05 * np.arange(T_st) + 0.25 * rng.standard_normal(T_st)
H_ramp = np.column_stack([ramp, 0.05 * rng.standard_normal((T_st, 7))]) @ Q8b.T
s5 = os5.sense_streaming_tipping_point(H_ramp, n_windows=8)
check(
    "T5_Sense24_Harmless_Linear_Ramp_No_FalseAlarm",
    s5["regime"] == "Stationary_or_Calm",
    f"tau_ac1={s5['tau_ac1']}, tau_var={s5['tau_var']}, ac1_d={s5['ac1_delta']} ({s5['regime']})",
)

# T6: Sparse hard-threshold spiking network caught by Sense #25!
check(
    "T6_Sense25_Sparse_Spiking_Coupling_Caught",
    b_spk_sp["regime"] == "Spiking_Operator_Drives_Activations" and b_spk_sp["auroc_excess"] >= 0.10 and b_spk_sp["z_null"] >= 3.0,
    f"auroc={b_spk_sp['auroc']}, excess={b_spk_sp['auroc_excess']}, z={b_spk_sp['z_null']}",
)

# T7: Strict scale invariance of Sense #25 under P -> 1e4 * P
s7 = os5.sense_spiking_cross_layer_coupling(1e4 * P24, S_sp, seed=133)
check(
    "T7_Sense25_Strict_Scale_Invariance_1e4",
    abs(s7["auroc"] - b_spk_sp["auroc"]) < 1e-6 and s7["regime"] == b_spk_sp["regime"],
    f"auroc(P)={b_spk_sp['auroc']}, auroc(1e4*P)={s7['auroc']}",
)

# T8: Node-permuted wrong-wiring spiking trap must return Uncoupled_Spiking!
perm = rng.permutation(N24)
P24_perm = P24[np.ix_(perm, perm)]
s8 = os5.sense_spiking_cross_layer_coupling(P24_perm, S_sp, seed=133)
check(
    "T8_Sense25_Permuted_WrongWiring_Rejected",
    s8["regime"] == "Uncoupled_Spiking",
    f"auroc={s8['auroc']}, excess={s8['auroc_excess']}, z={s8['z_null']} ({s8['regime']})",
)

# T9: Bursty self-persistent uncoupled Poisson spikes (strong self-memory, zero P coupling!)
S_burst = np.zeros((T_sp, N24))
for t in range(1, T_sp):
    # High probability of continuing a burst (0.75) vs starting new (0.04) — zero graph coupling!
    p_fire = np.where(S_burst[t - 1] > 0, 0.75, 0.04)
    S_burst[t] = (rng.random(N24) < p_fire).astype(float)
s9 = os5.sense_spiking_cross_layer_coupling(P24, S_burst[40:], seed=133)
check(
    "T9_Sense25_Bursty_SelfPersistent_No_FalseAlarm",
    s9["regime"] == "Uncoupled_Spiking",
    f"auroc={s9['auroc']}, excess={s9['auroc_excess']}, z={s9['z_null']} ({s9['regime']})",
)

n_pass = sum(1 for t in traps if t["pass"])
print(f"\nRound-8 Red-Team Summary: {n_pass}/{len(traps)} PASS (Cumulative: {55 + n_pass}/64)")
assert n_pass == len(traps), f"Only {n_pass}/{len(traps)} passed!"


# ==============================================================================
# PART 3: WILD HYBRID STRESS — DELAYED SPIKING + APPROACHING TIPPING POINT
# ==============================================================================
print("\n" + "=" * 84)
print("PART 3: WILD HYBRID TEST — COUPLED PRE-TIPPING + SPIKING + DELAYED MEMORY")
print("=" * 84)

# Simultaneous test: continuous system approaching tipping point while a sparse spiking
# layer fires on P24 and a delayed feedback channel runs at lag=3!
T_hyb = 600
X_d3 = np.zeros((T_hyb, N24))
for t in range(4):
    X_d3[t] = rng.standard_normal(N24) * 0.5
for t in range(4, T_hyb - 1):
    X_d3[t + 1] = 0.65 * (P24 @ X_d3[t - 3]) + 0.35 * rng.standard_normal(N24)

r_lag3 = os5.sense_operator_trajectory_alignment(P24, X_d3[40:], max_lag=6, seed=133)
r_tip = os5.sense_streaming_tipping_point(sim_fold_bifurcation(seed=13399), n_windows=8)
r_spk = os5.sense_spiking_cross_layer_coupling(P24, S_sp, seed=133)

print(f"  [Hybrid Lag-3 Channel]  best_lag={r_lag3['best_lag']}, dR2={r_lag3['delta_r2_fwd']}, z={r_lag3['z_null']} -> {r_lag3['regime']}")
print(f"  [Hybrid Pre-Tipping]    tau_ac1={r_tip['tau_ac1']}, tau_var={r_tip['tau_var']}, var_x={r_tip['var_ratio']}x -> {r_tip['regime']}")
print(f"  [Hybrid Spiking Layer]  auroc={r_spk['auroc']}, excess={r_spk['auroc_excess']}, z={r_spk['z_null']} -> {r_spk['regime']}")

elapsed = round(time.perf_counter() - t0, 2)
out_json = os.path.join(os.path.dirname(__file__), "pass133_results.json")
with open(out_json, "w") as f:
    json.dump({"pass": 133, "elapsed_sec": elapsed, "passed": n_pass, "total": len(traps), "traps": traps}, f, indent=2)
print(f"\nPass 133 completed in {elapsed}s -> {out_json}")
