#!/usr/bin/env python3
"""
Pass 111: Decisive Follow-Up Before Sync —
  111.1: 4-Seed Verification of the 3-Stage 3D NS Causal Ordering (A_max / A_med -> T^2% -> <Ens>)
         on the exact skew-symmetric 216x216 Advection-Diffusion operator (t = 0.00 -> 2.00, dt=0.20)
  111.2: High-Scale Dirichlet Pure-Multiplicativity RG Test (L = 3.0 -> 6.2, up to 21,490 primes!)
         across 8 prime conductors (q = 7, 11, 13, 17, 19, 23, 29, 31) vs. 40 Non-Multiplicative
         Balanced Periodic Mod-q Nulls per character (exact residue-class pre-contraction).

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import os
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v2 as osv2

t0_all = time.perf_counter()

# =============================================================================
# 111.1 — 4-SEED 3D NS CAUSAL ORDERING AUDIT (EXACT SKEW-SYMMETRIC 216x216)
# =============================================================================
print("=" * 90)
print("111.1 — 4-SEED 3D NS CAUSAL ORDERING AUDIT (A_max, A_med, K_p90, T^2%, <Ens>; t=0.0->2.0)")
print("=" * 90)


def build_skew_advdiff(u_c, nu_op=0.08):
    Nc = u_c.shape[1]
    N_tot = Nc ** 3
    dx = 2.0 * np.pi / Nc
    L_op = np.zeros((N_tot, N_tot), dtype=np.complex128)
    for x in range(Nc):
        for y in range(Nc):
            for z in range(Nc):
                i = x * Nc * Nc + y * Nc + z
                L_op[i, i] += 6.0 * nu_op / (dx ** 2)
                nbrs = [
                    ((x + 1) % Nc, y, z, 0, +1.0),
                    ((x - 1) % Nc, y, z, 0, -1.0),
                    (x, (y + 1) % Nc, z, 1, +1.0),
                    (x, (y - 1) % Nc, z, 1, -1.0),
                    (x, y, (z + 1) % Nc, 2, +1.0),
                    (x, y, (z - 1) % Nc, 2, -1.0),
                ]
                for nx, ny, nz, comp, sgn in nbrs:
                    j = nx * Nc * Nc + ny * Nc + nz
                    adv = sgn * 0.5 * (u_c[comp, x, y, z] + u_c[comp, nx, ny, nz]) / (2.0 * dx)
                    L_op[i, j] += adv - nu_op / (dx ** 2)
    return L_op


def run_ns_seed(seed, N_fine=24, N_coarse=6, nu_fine=0.015, nu_op=0.08):
    k1d = np.fft.fftfreq(N_fine, d=1.0 / N_fine)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
    k2 = kx**2 + ky**2 + kz**2
    kmag = np.sqrt(k2)
    k2s = np.where(k2 == 0, 1.0, k2)
    deal = (np.abs(kx) < N_fine / 3.0) & (np.abs(ky) < N_fine / 3.0) & (np.abs(kz) < N_fine / 3.0)

    def proj(uh):
        kdu = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * kdu / k2s
        uh[1] -= ky * kdu / k2s
        uh[2] -= kz * kdu / k2s
        uh[:, 0, 0, 0] = 0.0
        return uh

    rng = np.random.default_rng(seed)
    u0 = rng.normal(size=(3, N_fine, N_fine, N_fine))
    uh = np.array([np.fft.fftn(u0[i]) for i in range(3)]) * ((kmag >= 1.0) & (kmag <= 3.5))
    uh = proj(uh)
    ur = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
    uh /= np.sqrt(np.mean(np.sum(ur ** 2, axis=0)))

    dt = 0.005
    step_c = N_fine // N_coarse
    snap_steps = [0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400]
    rows = []

    def rhs(u_in):
        ud = u_in * deal
        ur_l = np.array([np.fft.ifftn(ud[i]).real for i in range(3)])
        wx = np.fft.ifftn(1j * (ky * ud[2] - kz * ud[1])).real
        wy = np.fft.ifftn(1j * (kz * ud[0] - kx * ud[2])).real
        wz = np.fft.ifftn(1j * (kx * ud[1] - ky * ud[0])).real
        nlh = np.array([np.fft.fftn(ur_l[1]*wz - ur_l[2]*wy),
                        np.fft.fftn(ur_l[2]*wx - ur_l[0]*wz),
                        np.fft.fftn(ur_l[0]*wy - ur_l[1]*wx)]) * deal
        return proj(nlh) - nu_fine * k2 * u_in

    for step in range(max(snap_steps) + 1):
        if step in snap_steps:
            t_cur = round(step * dt, 2)
            wx = np.fft.ifftn(1j * (ky * uh[2] - kz * uh[1])).real
            wy = np.fft.ifftn(1j * (kz * uh[0] - kx * uh[2])).real
            wz = np.fft.ifftn(1j * (kx * uh[1] - ky * uh[0])).real
            ens = float(np.mean(wx**2 + wy**2 + wz**2))
            u_full = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
            u_c = u_full.reshape(3, N_coarse, step_c, N_coarse, step_c, N_coarse, step_c).mean(axis=(2, 4, 6))
            L_op = build_skew_advdiff(u_c, nu_op=nu_op)
            prof = osv2.sense_general_nonhermitian_profile(L_op)
            ps = osv2.sense_pseudospectra(L_op, eps_frac=0.05, n_sample=14)
            rows.append({
                "t": t_cur, "Ens": ens, "T2_pct": prof["T2_pct"],
                "A_max": prof["A_max"], "A_med": ps["A_med"], "K_p90": prof["K_p90"],
            })
        if step < max(snap_steps):
            k1 = rhs(uh)
            k2r = rhs(uh + 0.5*dt*k1)
            k3 = rhs(uh + 0.5*dt*k2r)
            k4 = rhs(uh + dt*k3)
            uh = proj(uh + (dt/6.0)*(k1 + 2*k2r + 2*k3 + k4))
    return rows


seeds = [1111, 1112, 1113, 1114]
all_movies = {}
peak_summary = []

print(f"  {'Seed':>5s} | {'t_pk(A_max)':>11s} | {'t_pk(A_med)':>11s} | {'t_pk(K_p90)':>11s} | {'t_pk(T^2%)':>10s} | {'t_pk(<Ens>)':>11s} | {'Lead(T2->Ens)':>13s}")
print("  " + "-" * 86)

for sd in seeds:
    mv = run_ns_seed(sd)
    all_movies[str(sd)] = mv
    tp = {}
    for key in ["A_max", "A_med", "K_p90", "T2_pct", "Ens"]:
        idx = int(np.argmax([r[key] for r in mv]))
        tp[key] = mv[idx]["t"]
    lead_t2 = round(tp["Ens"] - tp["T2_pct"], 2)
    lead_amax = round(tp["Ens"] - tp["A_max"], 2)
    lead_amed = round(tp["Ens"] - tp["A_med"], 2)
    peak_summary.append({"seed": sd, "peaks": tp, "lead_T2": lead_t2, "lead_Amax": lead_amax, "lead_Amed": lead_amed})
    print(f"  {sd:5d} | {tp['A_max']:11.2f} | {tp['A_med']:11.2f} | {tp['K_p90']:11.2f} | {tp['T2_pct']:10.2f} | {tp['Ens']:11.2f} | {lead_t2:+13.2f}")

# Ensemble-averaged curves across all 4 seeds
t_grid = [r["t"] for r in all_movies[str(seeds[0])]]
ens_avg = []
print("\n  4-Seed Ensemble-Averaged Causal Trajectory:")
print(f"  {'t':>4s} | {'<Ens>':>7s} | {'T^2%':>7s} | {'A_med':>7s} | {'A_max':>7s} | {'K_p90':>8s}")
print("  " + "-" * 54)
for ti, tv in enumerate(t_grid):
    row = {"t": tv}
    for key in ["Ens", "T2_pct", "A_med", "A_max", "K_p90"]:
        row[key] = round(float(np.mean([all_movies[str(sd)][ti][key] for sd in seeds])), 3)
    ens_avg.append(row)
    print(f"  {tv:4.2f} | {row['Ens']:7.3f} | {row['T2_pct']:6.2f}% | {row['A_med']:7.2f} | {row['A_max']:7.2f} | {row['K_p90']:8.2f}")

ens_peaks = {k: ens_avg[int(np.argmax([r[k] for r in ens_avg]))]["t"] for k in ["A_max", "A_med", "K_p90", "T2_pct", "Ens"]}
print(f"  Ensemble Peak Times -> A_max: {ens_peaks['A_max']:.2f}, A_med: {ens_peaks['A_med']:.2f}, "
      f"K_p90: {ens_peaks['K_p90']:.2f}, T^2%: {ens_peaks['T2_pct']:.2f}, <Ens>: {ens_peaks['Ens']:.2f}")


# =============================================================================
# 111.2 — HIGH-SCALE DIRICHLET PURE-MULTIPLICATIVITY RG TEST (L = 3.0 -> 6.2)
# =============================================================================
print("\n" + "=" * 90)
print("111.2 — HIGH-SCALE DIRICHLET PURE-MULTIPLICATIVITY RG TEST (L=3.0 -> 6.2, UP TO ~21,490 PRIMES)")
print("=" * 90)


def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]


def build_momentum_shift(M_dim):
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    return J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))


def make_legendre_table(q):
    tbl = np.zeros(q, dtype=np.float64)
    for r in range(1, q):
        tbl[r] = 1.0 if pow(r, (q - 1) // 2, q) == 1 else -1.0
    return tbl


def precompute_residue_cosines(M_dim, L, primes, q):
    """
    Exact pre-contraction by residue class r = p % q:
      C_odd[:, r]  = sum_{p^m <= e^{2L}, m odd, p%q == r} (ln p / p^{m/2}) * cos(k * pi/(2L) * m ln p)
      C_even[:]    = sum_{p^m <= e^{2L}, m even, p%q != 0} (ln p / p^{m/2}) * cos(k * pi/(2L) * m ln p)
    For ANY +/-1 periodic table tbl[0..q-1] with tbl[0]=0, c = C_odd @ tbl + C_even is machine-exact!
    """
    max_n = int(np.exp(2.0 * L))
    k_vals = np.arange(0, 2 * M_dim + 1, dtype=np.float64)
    freq = k_vals * (np.pi / (2.0 * L))

    C_odd = np.zeros((2 * M_dim + 1, q), dtype=np.float64)
    C_even = np.zeros(2 * M_dim + 1, dtype=np.float64)

    # Vectorize m=1 (primes themselves — the vast majority of terms!)
    p_nz = primes[primes % q != 0]
    lp = np.log(p_nz.astype(np.float64))
    w1 = lp / np.sqrt(p_nz.astype(np.float64))
    r1 = p_nz % q
    # Process in chunks to keep memory tiny even at 21,500 primes
    chunk = 2000
    for start in range(0, len(p_nz), chunk):
        end = min(start + chunk, len(p_nz))
        cos_blk = np.cos(np.outer(freq, lp[start:end])) * w1[start:end]
        r_blk = r1[start:end]
        for r in range(1, q):
            mask = (r_blk == r)
            if np.any(mask):
                C_odd[:, r] += np.sum(cos_blk[:, mask], axis=1)

    # Higher powers m >= 2 (only primes <= sqrt(max_n) ~ 500!)
    p_small = p_nz[p_nz * p_nz <= max_n]
    for p in p_small:
        p_int = int(p)
        lp_i = np.log(float(p_int))
        r_i = p_int % q
        pm = p_int * p_int
        m = 2
        while pm <= max_n:
            w_m = lp_i / (pm ** 0.5)
            v_cos = np.cos(freq * (m * lp_i)) * w_m
            if m % 2 == 0:
                C_even += v_cos
            else:
                C_odd[:, r_i] += v_cos
            pm *= p_int
            m += 1
    return C_odd, C_even


def weil_from_c(c, M_dim, ii, jj):
    Q = -(c[np.abs(ii - jj)] + c[ii + jj + 2])
    e0 = np.linalg.eigvalsh(Q)
    return ((Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)).astype(np.complex128)


M_w = 64
J_w = build_momentum_shift(M_w)
ii_w, jj_w = np.meshgrid(np.arange(M_w), np.arange(M_w), indexing='ij')
L_grid = [3.0, 3.8, 4.6, 5.4, 5.8, 6.2]
qs_8 = [7, 11, 13, 17, 19, 23, 29, 31]
qs_5 = [11, 13, 17, 19, 23]
n_null = 40

rg_rows = []
print(f"  {'L':>4s} | {'#Primes':>7s} | {'5-Big-q Z(T2)':>13s} | {'5-Big-q Z(dPhi)':>15s} | {'8-Prime Z(T2)':>13s} | {'8-Prime Z(dPhi)':>15s}")
print("  " + "-" * 82)

for L_v in L_grid:
    pr = sieve_primes(int(np.exp(2.0 * L_v)))
    zt_by_q, zp_by_q = {}, {}
    for qi, q in enumerate(qs_8):
        C_odd, C_even = precompute_residue_cosines(M_w, L_v, pr, q)
        true_tbl = make_legendre_table(q)
        Q0 = weil_from_c(C_odd @ true_tbl + C_even, M_w, ii_w, jj_w)
        Hi = Q0 + 0.5j * J_w
        t2_0 = osv2.sense_schur_gram_anatomy(Hi)["T2_pct"]
        dp_0 = osv2.sense_petermann_and_angle(Q0, Q0 + 0.5 * J_w, Hi, 0.5)["dphi_deg"]

        half = (q - 1) // 2
        base_res = np.array([1.0] * half + [-1.0] * half, dtype=np.float64)
        pt_l, pp_l = [], []
        for k in range(n_null):
            rs = np.random.default_rng(111200 + int(L_v * 100) * 100 + qi * 1000 + k)
            for _ in range(50):
                cand = rs.permutation(base_res)
                if not (np.array_equal(cand, true_tbl[1:]) or np.array_equal(cand, -true_tbl[1:])):
                    break
            tbl = np.zeros(q, dtype=np.float64)
            tbl[1:] = cand
            Qp = weil_from_c(C_odd @ tbl + C_even, M_w, ii_w, jj_w)
            Hip = Qp + 0.5j * J_w
            pt_l.append(osv2.sense_schur_gram_anatomy(Hip)["T2_pct"])
            pp_l.append(osv2.sense_petermann_and_angle(Qp, Qp + 0.5 * J_w, Hip, 0.5)["dphi_deg"])
        zt_by_q[q] = float((t2_0 - np.mean(pt_l)) / max(np.std(pt_l), 1e-12))
        zp_by_q[q] = float((dp_0 - np.mean(pp_l)) / max(np.std(pp_l), 1e-12))

    st5_t = float(sum(zt_by_q[q] for q in qs_5) / np.sqrt(len(qs_5)))
    st5_p = float(sum(zp_by_q[q] for q in qs_5) / np.sqrt(len(qs_5)))
    st8_t = float(sum(zt_by_q[q] for q in qs_8) / np.sqrt(len(qs_8)))
    st8_p = float(sum(zp_by_q[q] for q in qs_8) / np.sqrt(len(qs_8)))
    rg_rows.append({
        "L": L_v, "n_primes": int(len(pr)),
        "Z5_T2": round(st5_t, 3), "Z5_dPhi": round(st5_p, 3),
        "Z8_T2": round(st8_t, 3), "Z8_dPhi": round(st8_p, 3),
        "per_q_dPhi": {str(q): round(zp_by_q[q], 2) for q in qs_8},
    })
    print(f"  {L_v:4.1f} | {len(pr):7d} | {st5_t:+13.2f} | {st5_p:+15.2f} | {st8_t:+13.2f} | {st8_p:+15.2f}")

sf5_p = osv2.sense_scale_flow([r["L"] for r in rg_rows], [r["Z5_dPhi"] for r in rg_rows])
sf8_p = osv2.sense_scale_flow([r["L"] for r in rg_rows], [r["Z8_dPhi"] for r in rg_rows])
sf8_t = osv2.sense_scale_flow([r["L"] for r in rg_rows], [r["Z8_T2"] for r in rg_rows])
print(f"\n  8-Prime RG Trend (L=3.0->6.2): dPhi slope={sf8_p['slope']:+.3f} (R^2={sf8_p['r2']:.3f}, mono={sf8_p['monotonic']}) | "
      f"T^2% slope={sf8_t['slope']:+.3f} (R^2={sf8_t['r2']:.3f}, mono={sf8_t['monotonic']})")

elapsed = time.perf_counter() - t0_all
out = {
    "pass": 111, "elapsed_s": round(elapsed, 2),
    "111_1_ns_4seed_peaks": peak_summary,
    "111_1_ns_ensemble_avg": ens_avg,
    "111_1_ns_ensemble_peaks": ens_peaks,
    "111_2_dirichlet_L62": {"rows": rg_rows, "rg5_dPhi": sf5_p, "rg8_dPhi": sf8_p, "rg8_T2": sf8_t},
}
out_path = os.path.join(SCRIPT_DIR, "pass111_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 111 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
