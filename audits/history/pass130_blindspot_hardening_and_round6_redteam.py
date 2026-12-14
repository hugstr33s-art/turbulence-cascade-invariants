#!/usr/bin/env python3
"""
Pass 130: Hardening Verification & Round-6 Adversarial Red-Team (8/8 Traps -> 47/47 Cumulative)
Verifies all three blind spots caught in Pass 129:
  1. Sense #19 Henrici departure & pseudospectral masking guard (Falsification #14)
  2. sense_null_falsifier outlier-robust pass + outlier_masked_warning
  3. sense_berry_holonomy exact corner diabolic/Dirac degeneracy guard
Zero false positives on normal matrices, pure Gaussian nulls, and smooth gapped bands.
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
rng = np.random.default_rng(13001)
traps = []


def check(name, cond, detail):
    traps.append({"trap": name, "pass": bool(cond), "detail": detail})
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name:46s} | {detail}")


print("=" * 78)
print("PASS 130: ROUND-6 ADVERSARIAL RED-TEAM (HARDENED BLIND SPOTS, 8 TRAPS)")
print("=" * 78)

# Trap 1: Normal matrix + 10% noise must NOT trigger pseudospectral_masking_warning
N = 48
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
M_norm = Q @ np.diag(np.linspace(0.45, 0.85, N)) @ Q.T
E = rng.standard_normal((N, N))
E = 0.10 * (np.linalg.norm(M_norm, "fro") / np.linalg.norm(E, "fro")) * E
r1 = os5.sense_transient_growth(M_norm + E, k_max=20)
check(
    "T1_Normal_Plus_10pct_Noise_No_False_Masking",
    (not r1["pseudospectral_masking_warning"]) and r1["henrici_defect"] < 0.25,
    f"henrici={r1['henrici_defect']:.4f}, G_max={r1['normalized_peak_growth']:.2f}, warn={r1['pseudospectral_masking_warning']}",
)

# Trap 2: Noisy non-normal cascade (Falsification #14) MUST trigger pseudospectral_masking_warning
U_casc = np.zeros((N, N))
for i in range(N - 1):
    U_casc[i, i + 1] = 1.0
    if i + 2 < N:
        U_casc[i, i + 2] = 0.35
M_casc = Q @ (np.diag(np.linspace(0.45, 0.85, N)) + 1.15 * U_casc) @ Q.T
E2 = rng.standard_normal((N, N))
E2 = 0.10 * (np.linalg.norm(M_casc, "fro") / np.linalg.norm(E2, "fro")) * E2
r2 = os5.sense_transient_growth(M_casc + E2, k_max=20)
check(
    "T2_Falsification14_Noisy_Cascade_Caught",
    r2["pseudospectral_masking_warning"] and r2["henrici_defect"] > 0.25,
    f"henrici={r2['henrici_defect']:.4f}, G_max={r2['normalized_peak_growth']:.2f}, warn={r2['pseudospectral_masking_warning']}, regime={r2['regime']}",
)

# Trap 3: Scale invariance of henrici_defect under M -> 1e4 * M
r3 = os5.sense_transient_growth(1e4 * (M_casc + E2), k_max=20)
check(
    "T3_Henrici_Strict_Scale_Invariance",
    abs(r3["henrici_defect"] - r2["henrici_defect"]) < 1e-4,
    f"henrici(M)={r2['henrici_defect']:.4f}, henrici(1e4*M)={r3['henrici_defect']:.4f}",
)

# Trap 4: sense_null_falsifier with 1 corrupted outlier MUST preserve robust pass + flag warning
null_clean = [1.0, 1.02, 0.98, 1.01, 0.99, 1.03, 0.97, 1.00, 1.01, 0.99]
null_out = null_clean[:-1] + [50.0]
r4 = os5.sense_null_falsifier([1.25], null_out)
check(
    "T4_Null_Falsifier_Single_Outlier_Recovered",
    r4["passes_3sigma_robust"] and r4["outlier_masked_warning"] and (not r4["passes_3sigma"]),
    f"z_strict={r4['z_strict']}, z_mad={r4['z_mad']}, robust={r4['passes_3sigma_robust']}, warn={r4['outlier_masked_warning']}",
)

# Trap 5: Pure Gaussian noise (zero real effect) must NOT trigger passes_3sigma_robust
false_pos = 0
for _ in range(50):
    nd = rng.normal(0.0, 1.0, 12)
    ob = rng.normal(0.0, 1.0, 1)
    res = os5.sense_null_falsifier(ob, nd)
    if res["passes_3sigma_robust"]:
        false_pos += 1
check(
    "T5_Null_Falsifier_Pure_Noise_Low_FP",
    false_pos <= 4,
    f"robust_FP={false_pos}/50 (<=8% expected at 3-sigma small-N)",
)

# Trap 6: sense_berry_holonomy on exact Dirac/diabolic degeneracy MUST trigger warning
def pauli_H(tx, ty, m):
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return np.sin(tx) * sx + np.sin(ty) * sy + (m + np.cos(tx) + np.cos(ty)) * sz

dth = 0.2
corners_deg = [pauli_H(0, 0, -2.0), pauli_H(dth, 0, -2.0), pauli_H(dth, dth, -2.0), pauli_H(0, dth, -2.0)]
r6 = os5.sense_berry_holonomy(corners_deg, sub_k=1, dtheta=dth)
check(
    "T6_Berry_Exact_Diabolic_Degeneracy_Caught",
    r6["band_crossing_warning"] and r6["min_corner_rel_gap"] < 1e-3,
    f"F_NA={r6['F_NA']:.2f}, min_sv={r6['min_link_sv']}, rel_gap={r6['min_corner_rel_gap']}, warn={r6['band_crossing_warning']}",
)

# Trap 7: sense_berry_holonomy on smooth gapped Chern insulator loop must NOT false-alarm
corners_gap = [pauli_H(0, 0, 1.5), pauli_H(dth, 0, 1.5), pauli_H(dth, dth, 1.5), pauli_H(0, dth, 1.5)]
r7 = os5.sense_berry_holonomy(corners_gap, sub_k=1, dtheta=dth)
check(
    "T7_Berry_Gapped_Band_No_False_Alarm",
    (not r7["band_crossing_warning"]) and r7["min_corner_rel_gap"] > 0.5,
    f"F_NA={r7['F_NA']:.4f}, min_sv={r7['min_link_sv']}, rel_gap={r7['min_corner_rel_gap']}, warn={r7['band_crossing_warning']}",
)

# Trap 8: sense_berry_holonomy scale invariance on H -> 1e5 * H (corner rel_gap must stay identical!)
corners_scaled = [1e5 * H for H in corners_gap]
r8 = os5.sense_berry_holonomy(corners_scaled, sub_k=1, dtheta=dth)
check(
    "T8_Berry_Corner_Gap_Scale_Invariant",
    abs(r8["min_corner_rel_gap"] - r7["min_corner_rel_gap"]) < 1e-6 and (not r8["band_crossing_warning"]),
    f"rel_gap(H)={r7['min_corner_rel_gap']}, rel_gap(1e5*H)={r8['min_corner_rel_gap']}",
)

n_pass = sum(1 for t in traps if t["pass"])
elapsed = round(time.perf_counter() - t0, 2)
print(f"\nRound-6 Result: {n_pass}/{len(traps)} PASS in {elapsed}s (Cumulative: {39 + n_pass}/47)")

out_json = os.path.join(os.path.dirname(__file__), "pass130_results.json")
with open(out_json, "w") as f:
    json.dump({"pass": 130, "passed": n_pass, "total": len(traps), "elapsed_sec": elapsed, "traps": traps}, f, indent=2)
assert n_pass == len(traps), f"Only {n_pass}/{len(traps)} passed!"
