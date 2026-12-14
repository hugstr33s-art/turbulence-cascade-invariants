#!/usr/bin/env python3
"""
Watchmaker v9.2 (God's Clock Edition) — Second-Look SGS Temporal & Cascade Fidelity Audit
for cascade_sgs.py (turbulence-cascade-invariants).

Upgrades the v6.0.6 audit with Watchmaker v9.2's 8 Faces + 12 Pure-Math Pillars:
  - Face 8 Algebraic Reference Manifold (prepare_baseline_v86) from viscous DNS to each SGS closure
  - Pillar 6 Cross-Scale Cascade (top-down + vs. bottom-up -)
  - Pillar 8 Isotropic KPZ flux, Face 7 Recurrence Lyapunov, Pillar 9 Resonant 3-Wave Bispectrum
  - Timeline Compass (TL) & Pillar 11 Spectral Chirp (Chrp11)
  - Unified Core Compass (whole_clock_regime_summary_v92)

Usage:
    PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_sgs_second_look_audit.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cascade_sgs as csgs

try:
    import watchmaker_v92_core as wm
except ImportError as exc:
    raise SystemExit(
        "Watchmaker v9.2 not found on PYTHONPATH.\n"
        "Clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility and run:\n"
        "  PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v92_sgs_second_look_audit.py"
    ) from exc


def run_3d_spectral_traj(model_name="GI-Vreman-SVS-Boost", N=12, n_steps=200, dt=0.012, nu=0.005, seed=42):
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

    m_low = (kmag >= 1.0) & (kmag < 2.1)
    m_mid = (kmag >= 2.1) & (kmag < 3.1)
    m_hi = (kmag >= 3.1) & (kmag < 4.5)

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

    traj = np.zeros((n_steps, 4), dtype=np.float64)
    for t in range(n_steps):
        ek = 0.5 * np.sum(np.abs(uh) ** 2, axis=0) / (N ** 6)
        traj[t] = [np.sum(ek[m_low]), np.sum(ek[m_mid]), np.sum(ek[m_hi]), np.sum(K2 * ek)]
        k1 = rhs(uh)
        uh = uh + dt * rhs(uh + 0.5 * dt * k1)
    return traj


def main():
    models = ["euler_inviscid", "dns_viscous", "GI-Vreman-SVS-Boost", "Vreman", "WALE", "Sigma"]
    D_map, X_map = {}, {}
    print("=== Watchmaker v9.2 (God's Clock Edition) — Second-Look 3D SGS Temporal & Cascade Audit ===")
    for m in models:
        wins = [run_3d_spectral_traj(m, seed=10 + s) for s in range(6)]
        X_map[m] = wins
        D_map[m] = np.array([wm.eval_sym116_v605(x) for x in wins], dtype=np.float64)
        res = wm.watchmaker_v60_core_audit(f"Turb_{m}", wins, verbose=False)
        sn = res["sn_inv_84"]
        cs = np.median([wm.probe_cross_scale_cascade_v81(x)["cs_local"] for x in wins])
        kpz = np.median([wm.probe_isotropic_kpz_v88(x)["iso_kpz_flux"] for x in wins])
        rl = np.median([wm.probe_recurrence_lyapunov_v90(x)["rec_lyap"] for x in wins])
        bp = np.median([wm.probe_resonant_bispectrum_v90(x)["bisp_im"] for x in wins])
        spnr_vals = [wm.probe_sparse_nonrecip_v91(x)["sparse_nr"] for x in wins]
        spnr_vals = [v for v in spnr_vals if v is not None]
        spnr = float(np.median(spnr_vals)) if spnr_vals else float("nan")
        tl = np.median([wm.probe_timeline_compass_v90(x)["timeline_arrow"] for x in wins])
        ch = np.median([wm.probe_spectral_chirp_v90(x)["spec_chirp"] for x in wins])
        print(
            f"  {m:20s} | SN96:{sn['verdict']:5s} d={sn['d']:+6.2f} | P6_Casc={cs:+.3f} "
            f"| P8_KPZ={kpz:+.3f} | F7_Lyap={rl:+.3f} | P9_Bisp={bp:+.3f} | P12_SpNR={spnr:+.3f} | TL={tl:+.3f} | Chrp={ch:+.3f}"
        )

    print("\n=== Face 8 Algebraic Reference Manifold Distance: dns_viscous -> SGS Closures ===")
    pb_dns = wm.prepare_baseline_v86(X_map["dns_viscous"], idxs=wm.SN_INV_96)
    for m in ["GI-Vreman-SVS-Boost", "Vreman", "WALE", "Sigma", "euler_inviscid"]:
        sd = wm.whole_clock_state_distance(
            pb_dns["D_base"], D_map[m], idxs=wm.SN_INV_96, prepared_baseline=pb_dns, query_recordings=X_map[m]
        )
        compass = wm.whole_clock_regime_summary_v92(sd)
        print(
            f"  DNS -> {m:20s} | geo={np.median(sd['geodesic_deg']):5.1f} deg "
            f"| arcsinh={np.median(sd['arcsinh_shift']):5.2f} | F6_coh={np.median(sd['face6_coh_arcsinh']):5.2f} "
            f"| FA={np.median(sd['face6_flow_align']):+.3f} | Brth={np.median(sd['face6_breath_bulk']):.2f} "
            f"| Compass={compass}"
        )


if __name__ == "__main__":
    main()
