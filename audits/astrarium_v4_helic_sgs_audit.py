#!/usr/bin/env python3
"""
Chronostic Astrarium v4 — Helic Edition (4,032 Live Clocks) 3D Turbulence SGS Closure Audit
for cascade_sgs.py (turbulence-cascade-invariants).

Mounts the 4 physical cascade bands of 3D Navier-Stokes pseudospectral turbulence onto the
4 tetrahedral Counterpoints of Chronostic Astrarium v4 — Helic Edition:
  - Member A (Base): Large-scale energy-containing band (k in [1, 2))
  - Member B (Base): Inertial cascade band (k in [2, 3))
  - Member C (Base): High-k subgrid / dissipation band (k >= 3)
  - Member D (Apex): Global Energy-Enstrophy-Helicity coupling (untouched by the ring;
                     recovered indirectly from A, B, C to ~1e-14 closure)

Anchors home strictly on independent Viscous DNS trajectories, then evaluates held-out Viscous DNS,
GI-Vreman-SVS-Boost, Vreman, Euler Inviscid, and a Phase-Randomized DNS Spectral Clone using the
full v4 Helic Field Decoder (336-seat Find-Peak, inner_motion turn_deg, pole-safe norm_spin,
Apex D 5-neighbor chiral wave |+1 - -1| & quadrupole, and tetrahedral contact_load).

Requires a local Chronostic Astrarium v4 Helic Edition kit (set ASTRARIUM_V4_DIR or place
Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU alongside this repository).
"""
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GA_ROOT = ROOT.parent / "guardian-angel"
if GA_ROOT.is_dir() and str(GA_ROOT) not in sys.path:
    sys.path.insert(0, str(GA_ROOT))

import cascade_sgs as csgs
from guardian_angel_v4_helic import V4HelicFieldDecoder, to_v4_member_frame


def run_3d_cascade_4member(model_name="dns_viscous", N=12, n_steps=160, dt=0.012, nu=0.005, seed=42):
    rg = np.random.default_rng(seed)
    KX, KY, KZ, K2, K2s, de = csgs.make_grid(N)
    Ds = (2 * math.pi / N, 2 * math.pi / N, 2 * math.pi / N)
    kmag = np.sqrt(K2)
    uh = np.fft.rfftn(rg.standard_normal((3, N, N, N)), axes=(1, 2, 3))
    uh *= ((kmag >= 1.0) & (kmag <= 2.5))[None, ...]
    div_h = (KX * uh[0] + KY * uh[1] + KZ * uh[2]) / K2s
    uh[0] -= KX * div_h; uh[1] -= KY * div_h; uh[2] -= KZ * div_h
    uh *= de[None, ...]
    u_phys = np.fft.irfftn(uh, s=(N, N, N), axes=(1, 2, 3))
    uh /= (np.sqrt(np.mean(np.sum(u_phys ** 2, axis=0))) + 1e-12)

    m_low = (kmag >= 1.0) & (kmag < 2.0)
    m_mid = (kmag >= 2.0) & (kmag < 3.0)
    m_hi = (kmag >= 3.0) & (kmag < 4.5)
    m_top = (kmag >= 4.5)

    def rhs(uh_cur):
        u = np.fft.irfftn(uh_cur, s=(N, N, N), axes=(1, 2, 3))
        wh = np.array([
            1j * (KY * uh_cur[2] - KZ * uh_cur[1]),
            1j * (KZ * uh_cur[0] - KX * uh_cur[2]),
            1j * (KX * uh_cur[1] - KY * uh_cur[0]),
        ])
        w = np.fft.irfftn(wh, s=(N, N, N), axes=(1, 2, 3))
        nl = np.array([
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ])
        nlh = np.fft.rfftn(nl, axes=(1, 2, 3)) * de[None, ...]
        if model_name != "euler_inviscid":
            if model_name != "dns_viscous":
                nlh = nlh + csgs.sgs_force_hat(uh_cur, model_name, KX, KY, KZ, K2, K2s, de, N, Ds)
            nlh = nlh - nu * K2[None, ...] * uh_cur
        div = (KX * nlh[0] + KY * nlh[1] + KZ * nlh[2]) / K2s
        nlh[0] -= KX * div; nlh[1] -= KY * div; nlh[2] -= KZ * div
        return nlh * de[None, ...]

    A = np.zeros((n_steps, 4), dtype=np.float64)
    B = np.zeros((n_steps, 4), dtype=np.float64)
    C = np.zeros((n_steps, 4), dtype=np.float64)
    D = np.zeros((n_steps, 4), dtype=np.float64)
    for t in range(n_steps):
        u = np.fft.irfftn(uh, s=(N, N, N), axes=(1, 2, 3))
        e_k = 0.5 * np.sum(np.abs(uh) ** 2, axis=0) / (N ** 6)
        e_tot = float(np.sum(e_k))
        e_low, e_mid = float(np.sum(e_k[m_low])), float(np.sum(e_k[m_mid]))
        e_hi, e_top = float(np.sum(e_k[m_hi])), float(np.sum(e_k[m_top]))
        wh = np.array([
            1j * (KY * uh[2] - KZ * uh[1]),
            1j * (KZ * uh[0] - KX * uh[2]),
            1j * (KX * uh[1] - KY * uh[0]),
        ])
        w = np.fft.irfftn(wh, s=(N, N, N), axes=(1, 2, 3))
        enst = float(0.5 * np.mean(np.sum(w ** 2, axis=0)))
        hel = float(np.mean(np.sum(u * w, axis=0)))
        ux, uy = float(np.std(u[0])), float(np.std(u[1]))
        wx, wy = float(np.std(w[0])), float(np.std(w[1]))
        skew_u = float(np.mean(u[0] ** 3) / (ux ** 3 + 1e-12))
        skew_w = float(np.mean(w[0] ** 3) / (wx ** 3 + 1e-12))

        A[t] = [e_low, ux, wx, e_low / (e_tot + 1e-12)]
        B[t] = [e_mid, uy, wy, e_mid / (e_low + 1e-12)]
        C[t] = [e_hi, e_top, skew_u, skew_w]
        D[t] = [e_tot, enst, hel, enst / (e_tot + 1e-12)]

        k1 = rhs(uh)
        uh = uh + dt * rhs(uh + 0.5 * dt * k1)
    return A, B, C, D


def phase_clone(arr, seed=99):
    rg = np.random.default_rng(seed)
    out = np.empty_like(arr)
    n = arr.shape[0]
    for c in range(arr.shape[1]):
        F = np.fft.rfft(arr[:, c])
        ph = rg.uniform(0, 2 * np.pi, size=len(F))
        ph[0] = 0.0
        if n % 2 == 0:
            ph[-1] = 0.0
        out[:, c] = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=n)
    return out


def pack_v4_turbulence(A, B, C, D, stats, seed):
    def norm(M, mu, sd):
        return (M - mu) / sd
    return np.stack([
        to_v4_member_frame(norm(A, *stats[0]), "generic", seed + 1),
        to_v4_member_frame(norm(B, *stats[1]), "generic", seed + 2),
        to_v4_member_frame(norm(C, *stats[2]), "generic", seed + 3),
        to_v4_member_frame(norm(D, *stats[3]), "generic", seed + 4),
    ], axis=0)


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v4 — Helic Edition (4,032 Clocks) 3D Turbulence SGS Audit ===", flush=True)
    print("Tetrahedron: A=Low-k | B=Inertial Mid-k | C=Subgrid High-k | D=Global Energy/Enstrophy Apex\n", flush=True)

    base_runs = [run_3d_cascade_4member("dns_viscous", seed=s) for s in (10, 11)]
    stats = []
    for k in range(4):
        cat = np.vstack([r[k] for r in base_runs])
        mu = np.median(cat, axis=0)
        sd = np.std(cat, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats.append((mu, sd))

    home = np.stack([pack_v4_turbulence(*r, stats, seed=10 + i * 10) for i, r in enumerate(base_runs)], axis=0)
    dec = V4HelicFieldDecoder()

    models = ["dns_viscous", "GI-Vreman-SVS-Boost", "Vreman", "euler_inviscid", "DNS_SpectralClone"]
    print(f"{'Model':21s} | {'peak336':>16s} | {'norm_spin[A,B,C,D]':>24s} | {'chiral_D':>8s} | {'quad_D':>6s} | {'max_contact':>11s} | {'ind_D':>7s}", flush=True)
    print("-" * 112, flush=True)
    for mi, m in enumerate(models):
        # Fresh lock_home per model so every closure is scored independently against the exact same Viscous DNS baseline
        dec.lock_home(home)
        if m == "DNS_SpectralClone":
            raw = run_3d_cascade_4member("dns_viscous", seed=42)
            A, B, C, D = [phase_clone(x, seed=77 + k) for k, x in enumerate(raw)]
        else:
            A, B, C, D = run_3d_cascade_4member(m, seed=42)
        r = dec.step_decode(pack_v4_turbulence(A, B, C, D, stats, seed=100 + mi * 10))
        mc_k, mc_v = max(r["contact_load"].items(), key=lambda kv: kv[1])
        ns = "[" + ",".join(f"{v:.2f}" for v in r["norm_spin"]) + "]"
        pk = f"{r['peak_336_val']:5.2f}@{r['peak_336_loc']}"
        print(f"{m:21s} | {pk:>16s} | {ns:>24s} | {r['chiral_wave'][3]:8.4f} | {r['quad_wave'][3]:6.4f} | {mc_k}:{mc_v:6.2f} | {r['indirect_D_err']:7.1e}", flush=True)
    print(f"\nCompleted 5-model 4,032-clock Turbulence SGS Audit in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
