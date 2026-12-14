#!/usr/bin/env python3
"""
Pass 132 (Public Math/Physics Verification): Sense #23 Operator-Trajectory Causal Alignment
Round-7 Adversarial Red-Team & 32-Variable Lorenz-96 Atmospheric Chaos Benchmark.

Verifies:
  1. Forward operator driving vs. uncoupled dynamics (chronological 70/30 innovation split)
  2. Strict scale invariance under P -> 1e4 * P
  3. Autocorrelation immunity on slow 0.98-persistence random walks
  4. Node-permuted iso-spectral wrong-wiring rejection
  5. Nonlinear Kuramoto coupled oscillator detection (dt-invariant innovation regression)
  6. 32-variable Lorenz-96 chaotic advection with 15% sensor noise (Sense #21 + Sense #23)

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
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v5 as os5

t0 = time.perf_counter()
rng = np.random.default_rng(13200)
traps = []


def check(name, cond, detail):
    traps.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:46s} | {detail}")


print("=" * 80)
print("PASS 132 (PUBLIC): SENSE #23 RED-TEAM & LORENZ-96 PHYSICS BENCHMARK")
print("=" * 80)

# Build 24-node directed circulant ring operator
N24 = 24
W24 = np.zeros((N24, N24))
for i in range(N24):
    W24[i, (i + 1) % N24] = 1.0
    W24[i, (i + 2) % N24] = 0.5
    W24[(i + 1) % N24, i] = 0.4
P24 = W24 / W24.sum(axis=1, keepdims=True)


def run_traj(mode, T=240, seed=13201):
    r = np.random.default_rng(seed)
    x = r.standard_normal(N24) * 0.5
    xs = []
    for t in range(T):
        if mode == "graph_drives":
            x = 0.75 * (P24 @ x) + 0.25 * r.standard_normal(N24)
        elif mode == "uncoupled_roll":
            x = 0.75 * np.roll(x, 7) + 0.25 * r.standard_normal(N24)
        elif mode == "slow_random_walk":
            x = 0.98 * x + 0.15 * r.standard_normal(N24)
        if t >= 40:
            xs.append(x.copy())
    return np.array(xs)


X_drv = run_traj("graph_drives", seed=13201)
X_unc = run_traj("uncoupled_roll", seed=13202)
X_rw = run_traj("slow_random_walk", seed=13203)

s1a = os5.sense_operator_trajectory_alignment(P24, X_drv, seed=132)
s1b = os5.sense_operator_trajectory_alignment(P24, X_unc, seed=132)
check(
    "T1_Forward_Driving_vs_Uncoupled",
    s1a["regime"] == "Forward_Operator_Drives_Trajectory" and s1b["regime"] == "Uncoupled_or_Mismatched_Operator",
    f"drv=(dR2={s1a['delta_r2_fwd']},z={s1a['z_null']}) | unc=(dR2={s1b['delta_r2_fwd']})",
)

s2 = os5.sense_operator_trajectory_alignment(1e4 * P24, X_drv, seed=132)
check(
    "T2_Strict_Scale_Invariance_1e4",
    abs(s2["delta_r2_fwd"] - s1a["delta_r2_fwd"]) < 1e-6 and s2["regime"] == s1a["regime"],
    f"dR2(P)={s1a['delta_r2_fwd']}, dR2(1e4*P)={s2['delta_r2_fwd']}",
)

s3 = os5.sense_operator_trajectory_alignment(P24, X_rw, seed=132)
check(
    "T3_Autocorrelation_0.98_No_FalseAlarm",
    s3["regime"] == "Uncoupled_or_Mismatched_Operator" and s3["delta_r2_fwd"] < 0.02,
    f"dR2={s3['delta_r2_fwd']}, z={s3['z_null']}",
)

perm = rng.permutation(N24)
P24_wrong = P24[np.ix_(perm, perm)]
s4 = os5.sense_operator_trajectory_alignment(P24_wrong, X_drv, seed=132)
check(
    "T4_Permuted_IsoSpectral_WrongWiring",
    s4["regime"] == "Uncoupled_or_Mismatched_Operator" and s4["delta_r2_fwd"] < 0.03,
    f"dR2={s4['delta_r2_fwd']}, z={s4['z_null']}",
)

th = rng.uniform(-0.8, 0.8, N24)
om = rng.normal(0.0, 0.03, N24)
th_hist = []
for t in range(260):
    diff = th[None, :] - th[:, None]
    th = th + 0.18 * (om + 1.2 * np.sum(P24 * np.sin(diff), axis=1) - 0.1 * th + 0.05 * rng.standard_normal(N24))
    if t >= 40:
        th_hist.append(np.sin(th).copy())
s5 = os5.sense_operator_trajectory_alignment(P24, np.array(th_hist), seed=132)
check(
    "T5_Nonlinear_Kuramoto_Innovation_Caught",
    s5["regime"] == "Forward_Operator_Drives_Trajectory" and s5["z_null"] >= 3.0,
    f"dR2={s5['delta_r2_fwd']}, z={s5['z_null']}",
)

# Lorenz-96 32-variable chaotic advection with 15% measurement noise
N32, dt = 32, 0.02
r_l96 = np.random.default_rng(13296)
x = np.full(N32, 2.0) + 0.1 * r_l96.standard_normal(N32)


def l96_rhs(st, F=8.0):
    return (np.roll(st, -1) - np.roll(st, 2)) * np.roll(st, 1) - st + F


for _ in range(400):
    k1 = l96_rhs(x, 8.0)
    k2 = l96_rhs(x + 0.5 * dt * k1, 8.0)
    k3 = l96_rhs(x + 0.5 * dt * k2, 8.0)
    k4 = l96_rhs(x + dt * k3, 8.0)
    x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

hist = []
for t in range(600):
    k1 = l96_rhs(x, 8.0)
    k2 = l96_rhs(x + 0.5 * dt * k1, 8.0)
    k3 = l96_rhs(x + 0.5 * dt * k2, 8.0)
    k4 = l96_rhs(x + dt * k3, 8.0)
    x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    if t % 3 == 0:
        hist.append(x.copy())

H_l96 = np.array(hist)
H_l96_obs = H_l96 + 0.15 * float(np.std(H_l96)) * r_l96.standard_normal(H_l96.shape)
P_l96 = np.zeros((N32, N32))
for i in range(N32):
    P_l96[i, (i + 1) % N32] = 1.0
    P_l96[i, (i - 2) % N32] = -1.0
    P_l96[i, (i - 1) % N32] = 0.5

s6 = os5.sense_operator_trajectory_alignment(P_l96, H_l96_obs, seed=132)
dx = np.diff(H_l96_obs, axis=0) / (3 * dt)
X_adv = (np.roll(H_l96_obs[:-1], -1, axis=1) - np.roll(H_l96_obs[:-1], 2, axis=1))[:, :4]
Y_adv = np.roll(H_l96_obs[:-1], 1, axis=1)[:, :4]
s7 = os5.sense_higher_order_synergy(X_adv, Y_adv, dx[:, :4], check_cubic=True, seed=132)

check(
    "T6_Lorenz96_15pctNoise_Causal_Alignment",
    s6["regime"] == "Forward_Operator_Drives_Trajectory" and s6["z_null"] >= 10.0,
    f"dR2={s6['delta_r2_fwd']}, z={s6['z_null']}, asym={s6['causal_asymmetry']}",
)
check(
    "T7_Lorenz96_15pctNoise_Quadratic_Advection",
    s7["synergy_S3"] >= 0.20 and s7["synergy_S3_higher"] < 0.05,
    f"S3_bilin={s7['synergy_S3']}, S3_higher={s7['synergy_S3_higher']}",
)

n_pass = sum(1 for _, ok, _ in traps if ok)
print(f"\nPublic Pass 132 Summary: {n_pass}/{len(traps)} PASS in {time.perf_counter() - t0:.2f}s")
assert n_pass == len(traps)
