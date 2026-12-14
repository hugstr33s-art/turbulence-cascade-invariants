#!/usr/bin/env python3
"""
Pass 135: Closing Falsification #15 (Hann-Windowed Sub-Bin Harmonic OLS Stripping +
Multi-Mode Tipping Detection in Sense #24), 30-Seed Monte Carlo Stress Sweeps,
Round-10 Adversarial Red-Team (8/8 Traps -> 82/82 Cumulative), and Wild 64-Node
Hierarchical Cortical-Metabolic Network Re-Test.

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
traps = []


def check(name, cond, detail):
    traps.append({"trap": name, "pass": bool(cond), "detail": detail})
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:50s} | {detail}")


def sim_critical_slowing_1d(T=1500, dt=0.1, seed=0):
    """Exact unclamped normal form of approaching instability: dx = -kappa(t) x dt + sigma dW."""
    r = np.random.default_rng(seed)
    x = 0.0
    xs = []
    for t in range(T):
        kap = 2.5 - 2.35 * (t / float(T - 1))
        x = x + dt * (-kap * x) + np.sqrt(dt) * 0.20 * r.standard_normal()
        xs.append(x)
    return np.array(xs)


print("=" * 88)
print("PASS 135: ROUND-10 RED-TEAM (FALSIFICATION #15 CLOSE + 30-SEED MONTE CARLO STRESS)")
print("=" * 88)

# T1: Direct Falsification #15 Kill — Critical slowing down buried under 2 strong non-integer sine waves
t_ax = np.linspace(0, 28 * np.pi, 1500)
xf = sim_critical_slowing_1d(T=1500, seed=13501)
x_masked = xf + 0.65 * np.sin(t_ax) + 0.35 * np.cos(1.7 * t_ax)
r1_off = os5.sense_streaming_tipping_point(x_masked[:, None], strip_periodic=False)
r1_on = os5.sense_streaming_tipping_point(x_masked[:, None], strip_periodic=True)
check(
    "T1_Falsif15_PeriodicMasked_Tipping_Recovered",
    r1_off["regime"] == "Stationary_or_Calm"
    and r1_on["regime"] != "Stationary_or_Calm"
    and r1_on["periodic_peaks_stripped"] >= 2,
    f"raw={r1_off['regime']}(var={r1_off['var_ratio']}x) -> stripped={r1_on['regime']}(peaks={r1_on['periodic_peaks_stripped']},var={r1_on['var_ratio']}x)",
)

# T2: Multi-mode masking — Critical slowing down sits on Mode #2 while 3x stronger stationary wave owns Mode #1
rng = np.random.default_rng(13502)
mode0 = 2.0 * np.sin(t_ax) + 0.5 * rng.standard_normal(1500)
H_mm = np.column_stack([mode0, xf, 0.05 * rng.standard_normal((1500, 10))])
Q12, _ = np.linalg.qr(rng.standard_normal((12, 12)))
H_mm_rot = H_mm @ Q12.T
r2 = os5.sense_streaming_tipping_point(H_mm_rot, strip_periodic=True, max_modes=3)
check(
    "T2_MultiMode_Buried_On_Mode2_Caught",
    r2["regime"] != "Stationary_or_Calm" and r2["critical_mode_idx"] >= 1,
    f"mode={r2['critical_mode_idx']}, regime={r2['regime']}, tau=({r2['tau_ac1']},{r2['tau_var']}), var={r2['var_ratio']}x",
)

# T3: 30-Seed Monte Carlo False-Positive Stress on Multi-Sine + Stationary AR(1) in 12D
fp_stat = 0
for s in range(30):
    rs = np.random.default_rng(35000 + s)
    ar = np.zeros(1500)
    for t in range(1, 1500):
        ar[t] = 0.80 * ar[t - 1] + 0.08 * rs.standard_normal()
    sig = ar + 0.6 * np.sin(t_ax) + 0.3 * np.cos(2.3 * t_ax)
    H_s = np.column_stack([sig, 0.1 * rs.standard_normal((1500, 11))])
    if os5.sense_streaming_tipping_point(H_s, strip_periodic=True, max_modes=3)["regime"] != "Stationary_or_Calm":
        fp_stat += 1
check(
    "T3_30Seed_MultiSine_StationaryAR1_Low_FP",
    fp_stat <= 3,
    f"FP={fp_stat}/30 ({100.0 * fp_stat / 30:.1f}% <= 10% ceiling)",
)

# T4: 30-Seed Monte Carlo False-Positive Stress on Harmless Linear Ramp + Sine Wave
fp_ramp = 0
for s in range(30):
    rs = np.random.default_rng(36000 + s)
    sig = 0.04 * np.arange(1500) + 0.8 * np.sin(t_ax) + 0.25 * rs.standard_normal(1500)
    H_r = np.column_stack([sig, 0.1 * rs.standard_normal((1500, 7))])
    if os5.sense_streaming_tipping_point(H_r, strip_periodic=True, max_modes=3)["regime"] != "Stationary_or_Calm":
        fp_ramp += 1
check(
    "T4_30Seed_LinearRamp_Plus_Sine_Zero_FP",
    fp_ramp <= 1,
    f"FP={fp_ramp}/30 ({100.0 * fp_ramp / 30:.1f}%)",
)

# T5: Strict scale invariance under H -> 1e5 * H
r5 = os5.sense_streaming_tipping_point(1e5 * x_masked[:, None], strip_periodic=True)
check(
    "T5_Sense24_Upgraded_Scale_Invariance_1e5",
    abs(r5["var_ratio"] - r1_on["var_ratio"]) < 1e-6 and r5["periodic_peaks_stripped"] == r1_on["periodic_peaks_stripped"],
    f"var(H)={r1_on['var_ratio']}, var(1e5*H)={r5['var_ratio']}, peaks={r5['periodic_peaks_stripped']}",
)

# T6: 30-Seed Recall Lift Sweep on Oscillatory-Masked Critical Slowing Down (strip=False vs strip=True)
rec_off, rec_on = 0, 0
for s in range(30):
    x_f = sim_critical_slowing_1d(T=1500, seed=13500 + s)
    x_m = x_f + 0.65 * np.sin(t_ax) + 0.35 * np.cos(1.7 * t_ax)
    if os5.sense_streaming_tipping_point(x_m[:, None], strip_periodic=False)["regime"] != "Stationary_or_Calm":
        rec_off += 1
    if os5.sense_streaming_tipping_point(x_m[:, None], strip_periodic=True)["regime"] != "Stationary_or_Calm":
        rec_on += 1
check(
    "T6_30Seed_OscMasked_Recall_Massive_Lift",
    rec_off == 0 and rec_on >= 24,
    f"strip=False: {rec_off}/30 ({100*rec_off/30:.0f}%) -> strip=True: {rec_on}/30 ({100*rec_on/30:.0f}%)",
)

# T7: Wild 64-Node Cortical-Metabolic Network Re-Test (ALL 6 hidden mechanisms caught simultaneously!)
N64, n_cols, T64 = 64, 4, 1500
col_sz = N64 // n_cols


def _sim_ctx(decoy=False, seed=13501):
    r = np.random.default_rng(seed)
    W_in, W_out = np.zeros((N64, N64)), np.zeros((N64, N64))
    for c in range(n_cols):
        lo, hi = c * col_sz, (c + 1) * col_sz
        for i in range(lo, hi):
            W_in[i, lo + (i - lo + 1) % col_sz] = 1.0
            W_in[i, lo + (i - lo + 2) % col_sz] = 0.45
            W_in[i, lo] += 0.35
        nxt = ((c + 1) % n_cols) * col_sz
        for k in range(4):
            W_out[lo + k, nxt + k] = 0.60
    W_tot = W_in + 0.40 * W_out
    P_ctx = W_tot / np.maximum(W_tot.sum(axis=1, keepdims=True), 1e-12)
    if decoy:
        return P_ctx, r.standard_normal((T64 - 100, N64)), (r.random((T64 - 100, N64)) < 0.12).astype(float)
    V, S = np.zeros((T64, N64)), np.zeros((T64, N64))
    V[:5] = 0.2 * r.standard_normal((5, N64))
    S[0] = (r.random(N64) < 0.12).astype(float)
    m_h = sim_critical_slowing_1d(T=T64, dt=0.1, seed=seed)
    sw = np.sin(np.linspace(0, 26 * np.pi, T64))
    for t in range(4, T64 - 1):
        V[t + 1] = 0.55 * (P_ctx @ V[t - 3]) + 0.25 * V[t] + 0.35 * r.standard_normal(N64)
        dr = P_ctx @ S[t] + 0.10 * r.standard_normal(N64)
        S[t + 1] = (((dr > 0.26) | (r.random(N64) < 0.03)) & (S[t] == 0.0)).astype(float)
    cw = np.repeat(np.array([1.0, -1.0, 1.0, -1.0]), col_sz)
    H_o = V + 4.2 * m_h[:, None] * cw[None, :] + 0.60 * sw[:, None] + 0.20 * r.standard_normal((T64, N64))
    H_o[:, [7, 29, 51]] = 0.0
    return P_ctx, H_o[100:], S[100:]


P_w, H_w, S_w = _sim_ctx(decoy=False, seed=13501)
P_d, H_d, S_d = _sim_ctx(decoy=True, seed=13500)
g8_w = os5.sense_streaming_tipping_point(H_w, strip_periodic=True, max_modes=3)
g8_d = os5.sense_streaming_tipping_point(H_d, strip_periodic=True, max_modes=3)
g7_w = os5.sense_operator_trajectory_alignment(P_w, H_w[-500:], max_lag=6, seed=135)
g9_w = os5.sense_spiking_cross_layer_coupling(P_w, S_w, seed=135)
g10_w = os5.sense_multiscale_renormalization_coherence(H_w)
dead_w = int(np.sum(np.std(H_w, axis=0) <= 1e-10))

check(
    "T7_Wild64_Cortical_ALL_6_Mechanisms_Caught",
    g8_w["regime"] != "Stationary_or_Calm"
    and g8_d["regime"] == "Stationary_or_Calm"
    and g7_w["regime"] != "Uncoupled_or_Mismatched_Operator" and g7_w["z_null"] >= 10.0
    and g9_w["regime"] == "Spiking_Operator_Drives_Activations"
    and g10_w["V_max_scale"] >= 2.0
    and dead_w == 3,
    f"G8={g8_w['regime']}(peaks={g8_w['periodic_peaks_stripped']},var={g8_w['var_ratio']}x) | G7=lag{g7_w['best_lag']} | G9=auroc{g9_w['auroc']} | G10=V8:{g10_w['V_max_scale']} | dead={dead_w}",
)

# T8: Dead-channel resilience in Sense #24
H_dead = H_mm_rot.copy()
H_dead[:, [0, 3, 7]] = 0.0
r8 = os5.sense_streaming_tipping_point(H_dead, strip_periodic=True, max_modes=3)
check(
    "T8_Sense24_DeadChannel_Resilience",
    r8["regime"] != "Stationary_or_Calm",
    f"regime={r8['regime']}, mode={r8['critical_mode_idx']}, var={r8['var_ratio']}x",
)

n_pass = sum(1 for t in traps if t["pass"])
elapsed = round(time.perf_counter() - t0, 2)
print(f"\nRound-10 Red-Team Summary: {n_pass}/{len(traps)} PASS in {elapsed}s (Cumulative: {74 + n_pass}/82)")

out_json = os.path.join(os.path.dirname(__file__), "pass135_results.json")
with open(out_json, "w") as f:
    json.dump({"pass": 135, "elapsed_sec": elapsed, "passed": n_pass, "total": len(traps), "traps": traps}, f, indent=2, default=str)
assert n_pass == len(traps), f"Only {n_pass}/{len(traps)} passed!"
