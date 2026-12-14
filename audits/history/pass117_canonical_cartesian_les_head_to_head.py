#!/usr/bin/env python3
"""
Pass 117: Live A Posteriori 16^3 3D Navier-Stokes LES Head-to-Head (3 Seeds):
  Canonical Cartesian Closure (S S^T + Om Om^T) vs. Schur Drop-Cross (lhp & rhp)
  vs. Full Clark (A A^T) vs. Smagorinsky vs. No-Model ILES
against exact filtered 32^3 DNS at t = 2.00.

Tests:
  1. Does the 100% canonical, ordering-invariant Cartesian Split (S^2 - Om^2)
     match or beat Schur Drop-Cross (DD^H + TT^H) and Smagorinsky?
  2. Does Schur eigenvalue ordering (lhp vs rhp) visibly perturb live LES accuracy?
  3. Wall-clock speedup of vectorized Canonical Split vs. per-point Schur.

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import time
import numpy as np
from scipy.linalg import schur


def make_grid(N):
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
    return kx, ky, kz, k2, k2_safe, dealias


def project_grid(uh, kx, ky, kz, k2_safe):
    kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
    uh[0] -= kx * kdu / k2_safe
    uh[1] -= ky * kdu / k2_safe
    uh[2] -= kz * kdu / k2_safe
    uh[:, 0, 0, 0] = 0.0
    return uh


def restrict_32_to_16(uh32):
    """Exact Fourier spectral truncation from 32^3 to 16^3."""
    uh16 = np.zeros((3, 16, 16, 16), dtype=np.complex128)
    idx = list(range(0, 8)) + list(range(24, 32))
    ix = np.ix_(idx, idx, idx)
    for c in range(3):
        uh16[c] = uh32[c][ix] / 8.0
    return uh16


def spectral_energy_shell(uh, k2, kmax=5):
    kmag = np.sqrt(k2)
    N = uh.shape[1]
    e_k = np.zeros(kmax)
    e_tot = 0.5 * np.sum(np.abs(uh) ** 2, axis=0) / (N ** 6)
    for k_i in range(1, kmax + 1):
        mask = (kmag >= k_i - 0.5) & (kmag < k_i + 0.5)
        e_k[k_i - 1] = float(np.sum(e_tot[mask]))
    return e_k


def rhs_ns(uh, kx, ky, kz, k2, k2_safe, dealias, nu_val, sgs_mode=None, Delta=None):
    uh_d = uh * dealias
    ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(3)])
    wx = np.fft.ifftn(1j * (ky * uh_d[2] - kz * uh_d[1])).real
    wy = np.fft.ifftn(1j * (kz * uh_d[0] - kx * uh_d[2])).real
    wz = np.fft.ifftn(1j * (kx * uh_d[1] - ky * uh_d[0])).real
    nlh = np.array([
        np.fft.fftn(ur[1] * wz - ur[2] * wy),
        np.fft.fftn(ur[2] * wx - ur[0] * wz),
        np.fft.fftn(ur[0] * wy - ur[1] * wx),
    ]) * dealias

    if sgs_mode is not None:
        N_loc = uh.shape[1]
        K_loc = [kx, ky, kz]
        A = np.zeros((3, 3, N_loc, N_loc, N_loc))
        for i in range(3):
            for j in range(3):
                A[i, j] = np.fft.ifftn(1j * K_loc[j] * uh_d[i]).real
        pts = N_loc ** 3
        Af = A.reshape(3, 3, pts).transpose(2, 0, 1)
        Sf = 0.5 * (Af + np.swapaxes(Af, 1, 2))
        Omf = 0.5 * (Af - np.swapaxes(Af, 1, 2))
        C_clark = (Delta ** 2) / 12.0

        if sgs_mode == "Smagorinsky":
            Cs = 0.16
            S_mag = np.sqrt(2.0 * np.sum(Sf ** 2, axis=(1, 2)))
            nut = (Cs * Delta) ** 2 * S_mag
            tau = -2.0 * nut[:, None, None] * Sf
        elif sgs_mode == "Clark_Full":
            tau = C_clark * np.matmul(Af, np.swapaxes(Af, 1, 2))
        elif sgs_mode == "Clark_Canonical_S2_Om2":
            # 100% canonical, ordering-invariant Cartesian Split: A A^T = (S S^T + Om Om^T) + [Om, S]
            tau = C_clark * (np.matmul(Sf, np.swapaxes(Sf, 1, 2)) + np.matmul(Omf, np.swapaxes(Omf, 1, 2)))
        elif sgs_mode in ("Clark_Schur_lhp", "Clark_Schur_rhp"):
            sort_mode = "lhp" if sgs_mode == "Clark_Schur_lhp" else "rhp"
            tau = np.zeros_like(Af)
            for p_i in range(pts):
                R_sc, U_sc, _ = schur(Af[p_i], output="complex", sort=sort_mode)
                D_sc = np.diag(np.diag(R_sc))
                T_sc = R_sc - D_sc
                M_loc = (U_sc @ (D_sc @ D_sc.conj().T + T_sc @ T_sc.conj().T) @ U_sc.conj().T).real
                tau[p_i] = C_clark * M_loc
        else:
            raise ValueError(sgs_mode)

        tau_g = tau.transpose(1, 2, 0).reshape(3, 3, N_loc, N_loc, N_loc)
        div_tau_h = np.zeros_like(uh)
        for i in range(3):
            for j in range(3):
                div_tau_h[i] += 1j * K_loc[j] * np.fft.fftn(tau_g[i, j])
        nlh -= div_tau_h * dealias

    return project_grid(nlh, kx, ky, kz, k2_safe) - nu_val * k2 * uh


def run_seed(seed):
    nu = 0.010
    dt_dns = 0.005
    n_dns = 400  # t = 2.00
    kx32, ky32, kz32, k2_32, k2s_32, deal32 = make_grid(32)
    kmag32 = np.sqrt(k2_32)

    rng = np.random.default_rng(seed)
    u0 = rng.normal(size=(3, 32, 32, 32))
    uh32_0 = np.array([np.fft.fftn(u0[i]) for i in range(3)])
    uh32_0 *= ((kmag32 >= 1.0) & (kmag32 <= 3.5))
    uh32_0 = project_grid(uh32_0, kx32, ky32, kz32, k2s_32)
    ur0 = np.array([np.fft.ifftn(uh32_0[i]).real for i in range(3)])
    uh32_0 /= np.sqrt(np.mean(np.sum(ur0 ** 2, axis=0)))

    # Evolve 32^3 DNS to t = 2.00
    uh32 = uh32_0.copy()
    for _ in range(n_dns):
        k1 = rhs_ns(uh32, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
        k2r = rhs_ns(uh32 + 0.5 * dt_dns * k1, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
        k3 = rhs_ns(uh32 + 0.5 * dt_dns * k2r, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
        k4 = rhs_ns(uh32 + dt_dns * k3, kx32, ky32, kz32, k2_32, k2s_32, deal32, nu)
        uh32 = project_grid(uh32 + (dt_dns / 6.0) * (k1 + 2 * k2r + 2 * k3 + k4), kx32, ky32, kz32, k2s_32)

    kx16, ky16, kz16, k2_16, k2s_16, deal16 = make_grid(16)
    uh16_ref = restrict_32_to_16(uh32)
    E_ref = spectral_energy_shell(uh16_ref, k2_16, kmax=5)
    KE_ref = float(np.sum(E_ref))

    Delta_les = 2.0 * np.pi / 16.0
    dt_les = 0.02
    n_les = 100  # t = 2.00

    modes = [None, "Smagorinsky", "Clark_Full", "Clark_Schur_lhp", "Clark_Schur_rhp", "Clark_Canonical_S2_Om2"]
    out = {}
    for mode in modes:
        mname = mode or "No_Model_ILES"
        ts = time.perf_counter()
        uh16 = restrict_32_to_16(uh32_0).copy()
        stable = True
        for _ in range(n_les):
            k1 = rhs_ns(uh16, kx16, ky16, kz16, k2_16, k2s_16, deal16, nu, sgs_mode=mode, Delta=Delta_les)
            k2r = rhs_ns(uh16 + 0.5 * dt_les * k1, kx16, ky16, kz16, k2_16, k2s_16, deal16, nu, sgs_mode=mode, Delta=Delta_les)
            uh16 = project_grid(uh16 + dt_les * k2r, kx16, ky16, kz16, k2s_16)
            if not np.all(np.isfinite(uh16)) or np.max(np.abs(uh16)) > 1e8:
                stable = False
                break
        elapsed = time.perf_counter() - ts
        if stable:
            E_mod = spectral_energy_shell(uh16, k2_16, kmax=5)
            KE_mod = float(np.sum(E_mod))
            out[mname] = {
                "stable": True,
                "KE_err_pct": 100.0 * (KE_mod - KE_ref) / KE_ref,
                "spec_L2_pct": 100.0 * float(np.linalg.norm(E_mod - E_ref) / np.linalg.norm(E_ref)),
                "E_k5_ratio": float(E_mod[4] / max(E_ref[4], 1e-12)),
                "wall_sec": elapsed,
            }
        else:
            out[mname] = {"stable": False, "wall_sec": elapsed}
    return out


def main():
    t0 = time.perf_counter()
    seeds = [1041, 1042, 1043]
    all_runs = [run_seed(s) for s in seeds]
    mnames = ["No_Model_ILES", "Smagorinsky", "Clark_Full", "Clark_Schur_lhp", "Clark_Schur_rhp", "Clark_Canonical_S2_Om2"]

    print("=" * 84)
    print("PASS 117 — LIVE 16^3 3D NS LES HEAD-TO-HEAD (3-SEED MEAN vs. FILTERED 32^3 DNS, t=2.0)")
    print("=" * 84)
    print(f"  {'LES Model':24s} | {'Stable':>6s} | {'KE_err%':>8s} | {'Spec_L2%':>9s} | {'E(k5)/Ref':>9s} | {'Wall(s)':>7s}")
    print("  " + "-" * 78)
    for m in mnames:
        st_cnt = sum(1 for r in all_runs if r[m]["stable"])
        ke = np.mean([r[m]["KE_err_pct"] for r in all_runs if r[m]["stable"]])
        sl2 = np.mean([r[m]["spec_L2_pct"] for r in all_runs if r[m]["stable"]])
        k5 = np.mean([r[m]["E_k5_ratio"] for r in all_runs if r[m]["stable"]])
        wt = np.mean([r[m]["wall_sec"] for r in all_runs])
        print(f"  {m:24s} | {st_cnt:>3d}/3  | {ke:+8.2f} | {sl2:9.2f} | {k5:9.3f} | {wt:7.2f}")

    # Direct per-seed comparison: Canonical vs Schur_lhp vs Schur_rhp vs Smagorinsky
    print("\n  Per-seed Spec_L2% breakdown:")
    for idx, s in enumerate(seeds):
        r = all_runs[idx]
        print(f"    Seed {s}: Smag={r['Smagorinsky']['spec_L2_pct']:.2f}% | "
              f"Clark_Full={r['Clark_Full']['spec_L2_pct']:.2f}% | "
              f"Schur_lhp={r['Clark_Schur_lhp']['spec_L2_pct']:.2f}% | "
              f"Schur_rhp={r['Clark_Schur_rhp']['spec_L2_pct']:.2f}% | "
              f"Canonical_S2_Om2={r['Clark_Canonical_S2_Om2']['spec_L2_pct']:.2f}%")
    print(f"\nPass 117 complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
