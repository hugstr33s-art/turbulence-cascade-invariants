#!/usr/bin/env python3
"""
Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere = 84 Clocks) — 3D Turbulence SGS Closure Audit
for cascade_sgs.py (turbulence-cascade-invariants).

Mounts 3D Navier-Stokes pseudospectral trajectories onto the 7 Spheres (Core + ±X/±Y/±Z) of
Chronostic Astrarium v2.3.0, anchoring the 84-clock baseline strictly on Viscous DNS and scoring
each SGS closure (GI-Vreman-SVS-Boost, Vreman, WALE, Sigma, Euler Inviscid) plus a phase-randomized
spectral clone null on:
  - Fleet 84-Clock Distance (fleet_R) & Fleet Time Arrow (tau) from Viscous DNS
  - Core-vs-Satellite Radial Gradient (inside-out large-scale vs. outside-in subgrid distortion)
  - 3D Octahedral Dipole Norm (scale-anisotropy / spectral-band skew)
  - Max Nonlinear Lock

Requires compiled Chronostic Astrarium v2.3.0 binaries from:
    https://github.com/hugstr33s-art/chronostic-astrarium-v2
"""
import math
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_SIBLING = os.path.abspath(os.path.join(ROOT, "..", "chronostic-astrarium-v2"))
_BIN = os.path.join(_SIBLING, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311")
for _p in (_BIN, _SIBLING):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import cascade_sgs as csgs
from astrarium_v2 import AstrariumV2


def run_3d_spectral_7sphere(model_name="dns_viscous", N=12, n_steps=160, dt=0.012, nu=0.005, seed=42):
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

    names = ("Core", "+X", "-X", "+Y", "-Y", "+Z", "-Z")
    rec = {k: np.zeros((n_steps, 4), dtype=np.float64) for k in names}
    for t in range(n_steps):
        u = np.fft.irfftn(uh, s=(N, N, N), axes=(1, 2, 3))
        e_k = 0.5 * np.sum(np.abs(uh) ** 2, axis=0) / (N ** 6)
        e_tot = float(np.sum(e_k))
        e_low = float(np.sum(e_k[m_low]))
        e_mid = float(np.sum(e_k[m_mid]))
        e_hi = float(np.sum(e_k[m_hi]))
        e_top = float(np.sum(e_k[m_top]))
        wh = np.array([
            1j * (KY * uh[2] - KZ * uh[1]),
            1j * (KZ * uh[0] - KX * uh[2]),
            1j * (KX * uh[1] - KY * uh[0]),
        ])
        w = np.fft.irfftn(wh, s=(N, N, N), axes=(1, 2, 3))
        enst = float(0.5 * np.mean(np.sum(w ** 2, axis=0)))
        hel = float(np.mean(np.sum(u * w, axis=0)))
        ux, uy, uz = float(np.std(u[0])), float(np.std(u[1])), float(np.std(u[2]))
        wx, wy, wz = float(np.std(w[0])), float(np.std(w[1])), float(np.std(w[2]))
        skew_u = float(np.mean(u[0] ** 3) / (ux ** 3 + 1e-12))
        skew_w = float(np.mean(w[0] ** 3) / (wx ** 3 + 1e-12))

        rec["Core"][t] = [e_tot, enst, hel, e_mid / (e_tot + 1e-12)]
        rec["+X"][t]   = [e_low, ux, wx, e_low / (e_tot + 1e-12)]
        rec["-X"][t]   = [e_mid, uy, wy, e_mid / (e_low + 1e-12)]
        rec["+Y"][t]   = [e_hi, uz, wz, e_hi / (e_mid + 1e-12)]
        rec["-Y"][t]   = [e_top, skew_u, skew_w, e_top / (e_hi + 1e-12)]
        rec["+Z"][t]   = [ux * uy, uy * uz, uz * ux, enst / (e_tot + 1e-12)]
        rec["-Z"][t]   = [wx * wy, wy * wz, wz * wx, hel / (enst + 1e-12)]

        k1 = rhs(uh)
        uh = uh + dt * rhs(uh + 0.5 * dt * k1)
    return rec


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


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v2.3.0 (84 Clocks) — 3D Turbulence Cascade SGS Audit ===")
    dns_base_list = [run_3d_spectral_7sphere("dns_viscous", seed=s) for s in (10, 11)]
    v2 = AstrariumV2()
    v2.set_baselines({n: [d[n] for d in dns_base_list] for n in v2.sphere_names})

    models = ["dns_viscous", "GI-Vreman-SVS-Boost", "Vreman", "WALE", "Sigma", "euler_inviscid", "DNS_SpectralClone"]
    print(f"{'Model':22s} | {'fleet_R':>8s} | {'tau':>7s} | {'|radial|':>8s} | {'dipole':>8s} | {'nl_lock':>8s} | Verdict")
    print("-" * 108)
    for m in models:
        if m == "DNS_SpectralClone":
            raw = run_3d_spectral_7sphere("dns_viscous", seed=42)
            traj = {k: phase_clone(v, seed=77) for k, v in raw.items()}
        else:
            traj = run_3d_spectral_7sphere(m, seed=42)
        res = v2.step(traj, label=m)
        g = res["grand_outer_shell"]
        tf = g["time_field"]
        hg = g["hepta_geometry"]
        nl = float(g["nonlinear_and_energy"]["max_nonlinear_lock"])
        print(f"{m:22s} | {tf['fleet_R']:8.3f} | {tf['fleet_tau']:+7.3f} | {abs(hg['radial_gradient_core_minus_sat']):8.3f} | {np.linalg.norm(hg['dipole_xyz']):8.3f} | {nl:8.3f} | {res['grand_verdict']}")
    print(f"Completed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
