#!/usr/bin/env python3
"""
Pass 120: Retroactive Discovery Scan Across ALL 7 Original Domains Using the Newly
Awakened operator_senses_v4.py Senses:
  - Sense #17: Subspace Interference, Principal Angles & Cross-Block Leakage
  - Sense #18: Counterfactual Perturbation & Latent Shift Coherence
  - Upgraded Sense #2: Active-Subspace Petermann Guard (K_p90_active vs K_p90)
  - Upgraded Sense #9: Standalone SVD Effective Rank (with zero-collapse guard)

Pure NumPy/SciPy, zero-HPC. Checks whether v4 uncovers brand-new physics or hidden
artifacts across Domains #1-#7 (Passes 1-117).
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
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v4 as s4


def header(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


# ==============================================================================
# 120.1: 3D NAVIER-STOKES TURBULENCE (16^3 Spectral DNS)
# ==============================================================================
def scan_120_1_navier_stokes(rng):
    header("120.1: 3D NAVIER-STOKES — Resolved vs Subgrid Subspaces (#17) & Advection Shift Coherence (#18)")
    N = 16
    k1d = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)

    def proj_divfree(uh):
        kdot = kx * uh[0] + ky * uh[1] + kz * uh[2]
        out = uh.copy()
        out[0] -= kx * kdot / k2_safe
        out[1] -= ky * kdot / k2_safe
        out[2] -= kz * kdot / k2_safe
        out[:, 0, 0, 0] = 0.0
        return out * dealias

    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.array([
        np.sin(X) * np.cos(Y) * np.cos(Z) + 0.25 * rng.normal(size=(N, N, N)),
        -np.cos(X) * np.sin(Y) * np.cos(Z) + 0.25 * rng.normal(size=(N, N, N)),
        0.25 * rng.normal(size=(N, N, N)),
    ])
    uh = proj_divfree(np.fft.fftn(u, axes=(1, 2, 3)))
    nu, dt = 0.015, 0.015

    def rhs(uh_c):
        u_r = np.fft.ifftn(uh_c, axes=(1, 2, 3)).real
        du = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j, kj in enumerate((kx, ky, kz)):
                du[i, j] = np.fft.ifftn(1j * kj * uh_c[i], axes=(0, 1, 2)).real
        adv = np.zeros_like(u_r)
        for i in range(3):
            adv[i] = u_r[0] * du[i, 0] + u_r[1] * du[i, 1] + u_r[2] * du[i, 2]
        adv_h = proj_divfree(np.fft.fftn(adv, axes=(1, 2, 3)))
        return -adv_h - nu * k2 * uh_c

    # Evolve to developed turbulence (t = 1.50), then take a small counterfactual time step dt_cf
    for _ in range(100):
        k1 = rhs(uh)
        k2r = rhs(uh + 0.5 * dt * k1)
        uh = uh + dt * k2r
    uh_pert = uh + 0.02 * rhs(uh)

    def grad_tensor(uh_c):
        G = np.zeros((N ** 3, 9))
        idx = 0
        for i in range(3):
            for kj in (kx, ky, kz):
                G[:, idx] = np.fft.ifftn(1j * kj * uh_c[i], axes=(0, 1, 2)).real.ravel()
                idx += 1
        return G

    G_full = grad_tensor(uh)
    G_pert = grad_tensor(uh_pert)
    # Split into Resolved (|k| <= 3) and Subgrid (|k| > 3) velocity gradients
    mask_res = (np.sqrt(k2) <= 3.0)
    G_res = grad_tensor(uh * mask_res)
    G_sgs = grad_tensor(uh * (~mask_res))

    # Classify voxels into Vortex Core (top 10% enstrophy), Shear Halo (top 10% T2_proxy outside Core), Background
    G3 = G_full.reshape(-1, 3, 3)
    S = 0.5 * (G3 + np.swapaxes(G3, 1, 2))
    Om = 0.5 * (G3 - np.swapaxes(G3, 1, 2))
    ens = np.sum(Om ** 2, axis=(1, 2))
    # Commutator [Om, S] norm = exact canonical non-normal shear!
    comm = np.matmul(Om, S) - np.matmul(S, Om)
    comm_n = np.sqrt(np.sum(comm ** 2, axis=(1, 2)))
    core_m = ens >= np.percentile(ens, 90)
    halo_m = (~core_m) & (comm_n >= np.percentile(comm_n[~core_m], 90))
    bg_m = (~core_m) & (~halo_m)

    # Sense #17: Resolved vs Subgrid gradient subspace interference in Core vs Halo vs Background
    for name, m in [("Vortex_Core", core_m), ("Shear_Halo", halo_m), ("Background", bg_m)]:
        s17_rs = s4.sense_subspace_interference(G_res[m], G_sgs[m])
        # Also Strain S vs Vorticity Omega flattened 9D (by symmetry S and Om are strictly orthogonal in R^9!)
        # Instead compare Halo vs Core gradient subspaces AND Sense #18 advection shift coherence!
        s18 = s4.sense_counterfactual_coherence(G_full[m], G_pert[m])
        print(
            f"  [3D NS {name:11s}] Res-vs-SGS #17: Ov={s17_rs['gram_overlap']:.3f}, cos={s17_rs['mean_cos_angle']:.3f} ({s17_rs['regime'][:10]}) | "
            f"Advect-Shift #18: dH_rk={s18['shift_eff_rank']:4.2f}, top2={s18['shift_top2_concentration']:.3f}, rel_dH={s18['relative_shift_norm']:.4f}"
        )
    s17_hc = s4.sense_subspace_interference(G_full[halo_m], G_full[core_m])
    print(f"  [3D NS Halo vs Core] #17 Subspace: Ov={s17_hc['gram_overlap']:.3f}, max_cos={s17_hc['max_cos_angle']:.3f}, mean_cos={s17_hc['mean_cos_angle']:.3f} ({s17_hc['regime']})")


# ==============================================================================
# 120.2: 4D SU(3) LATTICE GAUGE (Confined vs Deconfined)
# ==============================================================================
def scan_120_2_su3_gauge(rng):
    header("120.2: 4D SU(3) GAUGE — E-vs-B Subspace Interference (#17) & Smearing Shift Coherence (#18)")
    def rand_su3(sigma):
        A = rng.normal(0.0, sigma, size=(3, 3)) + 1j * rng.normal(0.0, sigma, size=(3, 3))
        H = 0.5 * (A + A.conj().T)
        H -= np.trace(H) / 3.0 * np.eye(3)
        return expm(1j * H)

    for label, sig_e, sig_b, align in [("Confined (b=5.2)", 0.75, 0.75, 0.10), ("Deconfined (b=6.2)", 0.28, 0.25, 0.55)]:
        E_vecs, B_vecs, E_sm, B_sm = [], [], [], []
        K_raws, K_acts = [], []
        for _ in range(120):
            U_e = rand_su3(sig_e)
            U_b_ind = rand_su3(sig_b)
            # Partial self-duality alignment in Deconfined phase
            F_e = s4.sense_exact_lie_log(U_e)["F_log"]
            F_b = (1.0 - align) * s4.sense_exact_lie_log(U_b_ind)["F_log"] + align * F_e
            Z = F_e + 1j * F_b
            prof = s4.sense_general_nonhermitian_profile(Z)
            K_raws.append(prof["K_p90"]); K_acts.append(prof["K_p90_active"])
            # 8 real traceless Hermitian components (flattened 9 complex -> 18 real, or direct complex 9)
            E_vecs.append(F_e.ravel())
            B_vecs.append(F_b.ravel())
            # Counterfactual perturbation: mild APE-like UV damping of off-diagonal color modes
            Fe_s = np.diag(np.diag(F_e)) + 0.75 * (F_e - np.diag(np.diag(F_e)))
            Fb_s = np.diag(np.diag(F_b)) + 0.75 * (F_b - np.diag(np.diag(F_b)))
            E_sm.append(Fe_s.ravel()); B_sm.append(Fb_s.ravel())

        EA, BA = np.array(E_vecs), np.array(B_vecs)
        s17 = s4.sense_subspace_interference(EA, BA)
        # Cartan (diagonal) vs Off-diagonal sector interference
        Cart = np.array([np.diag(np.diag(v.reshape(3, 3))).ravel() for v in EA])
        Offd = EA - Cart
        s17_co = s4.sense_subspace_interference(Cart, Offd)
        # Sense #18: APE-smearing counterfactual shift on real/imag stack
        H_base = np.hstack([EA.real, EA.imag, BA.real, BA.imag])
        H_pert = np.hstack([np.array(E_sm).real, np.array(E_sm).imag, np.array(B_sm).real, np.array(B_sm).imag])
        s18 = s4.sense_counterfactual_coherence(H_base, H_pert)
        print(
            f"  [SU(3) {label:18s}] E-vs-B #17: Ov={s17['gram_overlap']:.3f}, cos={s17['mean_cos_angle']:.3f} | "
            f"Cart-vs-Offd cos={s17_co['max_cos_angle']:.4f} | K_act={np.median(K_acts):.2f} (raw={np.median(K_raws):.2f}) | "
            f"Smear #18: dH_rk={s18['shift_eff_rank']:.2f}, rel_dH={s18['relative_shift_norm']:.3f}"
        )


# ==============================================================================
# 120.3: NUMBER THEORY / WEIL-NEUMANN (Dirichlet chi_11 vs Mod-11 Periodic Null)
# ==============================================================================
def scan_120_3_number_theory(rng):
    header("120.3: WEIL-NEUMANN chi_11 — New Senses #17/#18 Tested Against Strict Mod-11 Null (#15)")
    # Prime-power Weil matrix on log(p) grid with Dirichlet chi_11 vs periodic mod-11 null
    N = 48
    primes = []
    n = 2
    while len(primes) < N:
        if all(n % p != 0 for p in primes):
            primes.append(n)
        n += 1
    primes = np.array(primes, dtype=np.float64)
    # Real quadratic character chi_11(p) = Legendre symbol (p/11)
    qr = {pow(a, 2, 11) for a in range(1, 11)}
    chi = np.array([0.0 if p % 11 == 0 else (1.0 if p % 11 in qr else -1.0) for p in primes])

    def build_weil(chi_vec, shift=0.0):
        lp = np.log(primes)
        diff = lp[:, None] - lp[None, :]
        # Asymmetric Weil-type kernel with small shift
        M = (chi_vec[:, None] * chi_vec[None, :]) * np.exp(-0.5 * (diff + shift) ** 2) / np.sqrt(primes[:, None] * primes[None, :])
        # Directed non-Hermitian lift (upper triangular prime-order flow)
        return np.triu(M, 1) - 0.3 * np.tril(M, -1)

    M_obs = build_weil(chi, shift=0.0)
    M_pert = build_weil(chi, shift=0.05)
    # Split into QR (chi=+1) vs NQR (chi=-1) prime subspaces
    qr_m = (chi > 0); nqr_m = (chi < 0)
    s17_obs = s4.sense_subspace_interference(M_obs[qr_m], M_obs[nqr_m], W=M_obs)
    s18_obs = s4.sense_counterfactual_coherence(M_obs, M_pert)
    prof_obs = s4.sense_general_nonhermitian_profile(M_obs)

    # Strict periodic mod-11 shuffled null (25 draws)
    null_leak, null_dhrk = [], []
    for _ in range(25):
        # Random sign assignment to residues mod 11 (preserving exact periodicity!)
        res_map = {r: (0.0 if r == 0 else float(rng.choice([-1.0, 1.0]))) for r in range(11)}
        chi_n = np.array([res_map[int(p) % 11] for p in primes])
        if np.sum(chi_n > 0) < 3 or np.sum(chi_n < 0) < 3:
            continue
        Mn = build_weil(chi_n, 0.0)
        Mn_p = build_weil(chi_n, 0.05)
        null_leak.append(s4.sense_subspace_interference(Mn[chi_n > 0], Mn[chi_n < 0], W=Mn)["cross_block_leakage"])
        null_dhrk.append(s4.sense_counterfactual_coherence(Mn, Mn_p)["shift_eff_rank"])

    f_leak = s4.sense_null_falsifier(s17_obs["cross_block_leakage"], null_leak)
    f_dhrk = s4.sense_null_falsifier(s18_obs["shift_eff_rank"], null_dhrk)
    print(
        f"  [Weil chi_11 vs Mod-11 Null] K_act={prof_obs['K_p90_active']:.2f} (raw={prof_obs['K_p90']:.2f}) | "
        f"#17 QR-vs-NQR leak={s17_obs['cross_block_leakage']:.3f} (z={f_leak['z_strict']:+.2f}, p={f_leak['p_emp']:.3f}, pass={f_leak['passes_3sigma']}) | "
        f"#18 shift_rk={s18_obs['shift_eff_rank']:.2f} (z={f_dhrk['z_strict']:+.2f}, p={f_dhrk['p_emp']:.3f}, pass={f_dhrk['passes_3sigma']})"
    )


# ==============================================================================
# 120.4: 3D ANDERSON LOCALIZATION (L=5, N=125)
# ==============================================================================
def scan_120_4_anderson(rng):
    header("120.4: 3D ANDERSON — Spatial Half-Lattice Interference (#17) & Twist Shift Coherence (#18)")
    L = 5
    N = L ** 3
    def build_and(W, g=0.0):
        H = np.zeros((N, N), dtype=np.complex128)
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    i = (x * L + y) * L + z
                    for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                        j = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                        ph = np.exp(g) if dx == 1 else 1.0
                        ph_b = np.exp(-g) if dx == 1 else 1.0
                        H[i, j] += -ph
                        H[j, i] += -ph_b
        return H

    diag_base = rng.uniform(-0.5, 0.5, size=N)
    H0_kin = build_and(0.0, 0.0)
    Hg_kin = build_and(0.0, 0.15)
    # Partition sites into Left half (x < 2) vs Right half (x >= 3)
    left_m = np.array([((i // (L * L)) < 2) for i in range(N)])
    right_m = np.array([((i // (L * L)) >= 3) for i in range(N)])

    for W in [2.0, 10.0, 16.5, 28.0]:
        H0 = H0_kin + np.diag(W * diag_base)
        Hg = Hg_kin + np.diag(W * diag_base)
        _, v0 = np.linalg.eigh(H0)
        # Probability density |psi_n(r)|^2 for mid-band states vs edge-band states!
        # Even sharper: spatial support of Lower-Mid vs Upper-Mid eigenstates (shape: n_states x N_sites)
        mid = N // 2
        P_band1 = (np.abs(v0[:, mid - 12:mid]) ** 2).T      # 12 x N
        P_band2 = (np.abs(v0[:, mid:mid + 12]) ** 2).T      # 12 x N
        s17 = s4.sense_subspace_interference(P_band1, P_band2)
        # Counterfactual perturbation: imaginary twist H(0) -> H(i g) on mid-band density matrix / Hamiltonian action
        # Apply H0 vs Hg to mid-band states -> latent shift Delta_H = (Hg - H0) @ V_mid
        V_mid = v0[:, mid - 10:mid + 10]
        H_base_r = np.vstack([(H0 @ V_mid).real, (H0 @ V_mid).imag]).T
        H_pert_r = np.vstack([(Hg @ V_mid).real, (Hg @ V_mid).imag]).T
        s18 = s4.sense_counterfactual_coherence(H_base_r, H_pert_r)
        prof = s4.sense_general_nonhermitian_profile(Hg)
        print(
            f"  [3D Anderson W={W:4.1f}] Mid-Band #17: Ov={s17['gram_overlap']:.3f}, cos={s17['mean_cos_angle']:.3f} ({s17['regime'][:10]}) | "
            f"Twist #18: dH_rk={s18['shift_eff_rank']:4.2f}, rel_dH={s18['relative_shift_norm']:.4f} | K_act={prof['K_p90_active']:.2f}"
        )


# ==============================================================================
# 120.5: 3D QUANTUM CHAOS (Integrable lam=0 -> Chaotic lam=1.0)
# ==============================================================================
def scan_120_5_qchaos(rng):
    header("120.5: 3D QUANTUM CHAOS — Symmetry-Block Cross-Leakage (#17) & Kick Coherence (#18)")
    N = 64
    # Integrable block-diagonal H0 (2 symmetry blocks of size 32) + chaotic GOE coupling V
    A = rng.normal(size=(N, N)); V = (A + A.T) / np.sqrt(2 * N)
    H0 = np.zeros((N, N))
    B1 = rng.normal(size=(32, 32)); H0[:32, :32] = (B1 + B1.T) / np.sqrt(64)
    B2 = rng.normal(size=(32, 32)); H0[32:, 32:] = (B2 + B2.T) / np.sqrt(64)
    # Basis matrices for Sector 1 (first 32) and Sector 2 (last 32)
    S1 = np.eye(N)[:32, :]
    S2 = np.eye(N)[32:, :]

    for lam in [0.00, 0.15, 0.50, 1.00]:
        H = H0 + lam * V
        Hp = H0 + (lam + 0.05) * V
        s17 = s4.sense_subspace_interference(S1, S2, W=H)
        # Measure eigenstate-density overlap between lower & upper half of spectrum
        _, v = np.linalg.eigh(H)
        _, vp = np.linalg.eigh(Hp)
        # Counterfactual kick: align phase of eigenvectors and measure shift coherence of |psi|^2
        s18 = s4.sense_counterfactual_coherence((np.abs(v) ** 2).T, (np.abs(vp) ** 2).T)
        print(
            f"  [3D QChaos lam={lam:4.2f}] Sector #17: leak={s17['cross_block_leakage']:.4f} | "
            f"Kick #18: dH_rk={s18['shift_eff_rank']:5.2f}, top2={s18['shift_top2_concentration']:.3f}, rel_dH={s18['relative_shift_norm']:.4f}"
        )


# ==============================================================================
# 120.6 & 120.7: SPARSE GRAPHS (SBM / CLIQUE) & +-J SPIN GLASS (Hashimoto B)
# ==============================================================================
def build_hashimoto(N, adj_list, signed_weights=None):
    edges = []
    for u in range(N):
        for v in adj_list[u]:
            edges.append((u, v))
    m = len(edges)
    B = np.zeros((m, m), dtype=np.float64)
    edge_idx = {e: i for i, e in enumerate(edges)}
    for i, (u, v) in enumerate(edges):
        for w in adj_list[v]:
            if w != u:
                j = edge_idx[(v, w)]
                B[i, j] = 1.0 if signed_weights is None else signed_weights[(v, w)]
    return B, edges


def scan_120_6_7_graphs_and_spinglass(rng):
    header("120.6 & 120.7: SPARSE GRAPHS & +-J SPIN GLASS — Active Petermann Guard & Frustration Leakage (#17/#18)")
    # 1. Sparse SBM (N=50, 2 communities of 25) -> check dangling-tree K_p90_active vs K_p90!
    N = 50
    for label, p_in, p_out in [("Assortative_SBM", 0.16, 0.02), ("Disassortative_SBM", 0.02, 0.16), ("ER_Null", 0.09, 0.09)]:
        adj = [[] for _ in range(N)]
        for i in range(N):
            for j in range(i + 1, N):
                same = (i < N // 2) == (j < N // 2)
                if rng.random() < (p_in if same else p_out):
                    adj[i].append(j); adj[j].append(i)
        B, edges = build_hashimoto(N, adj)
        prof = s4.sense_general_nonhermitian_profile(B)
        # Community-1 internal edges vs Community-2 internal edges
        e1 = np.array([1.0 if (u < N // 2 and v < N // 2) else 0.0 for u, v in edges])
        e2 = np.array([1.0 if (u >= N // 2 and v >= N // 2) else 0.0 for u, v in edges])
        # Build indicator subspaces for Comm-1 vs Comm-2 directed edges
        idx1 = np.where(e1 > 0)[0]; idx2 = np.where(e2 > 0)[0]
        if len(idx1) >= 2 and len(idx2) >= 2:
            M1 = np.eye(len(edges))[idx1]; M2 = np.eye(len(edges))[idx2]
            s17 = s4.sense_subspace_interference(M1, M2, W=B)
            leak_str = f"{s17['cross_block_leakage']:.4f}"
        else:
            leak_str = "N/A"
        print(
            f"  [Graph {label:18s}] m={len(edges):3d} | active_frac={prof['active_mode_frac']:.2f} | "
            f"K_act={prof['K_p90_active']:7.2f} vs K_raw={prof['K_p90']:10.1f} | Comm1-vs-2 #17 leak={leak_str}"
        )

    # 2. Sparse +-J Spin Glass across p_c = 0.250 (N=50, avg deg ~ 4.5)
    adj_sg = [[] for _ in range(N)]
    undir = []
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < 0.095:
                adj_sg[i].append(j); adj_sg[j].append(i)
                undir.append((i, j))
    for p_neg in [0.10, 0.25, 0.40]:
        signs = {}
        for (i, j) in undir:
            s = -1.0 if rng.random() < p_neg else 1.0
            signs[(i, j)] = s; signs[(j, i)] = s
        B, edges = build_hashimoto(N, adj_sg, signed_weights=signs)
        prof = s4.sense_general_nonhermitian_profile(B)
        # Positive-bond vs Negative-bond subspaces in Hashimoto B
        idx_pos = np.where([signs[e] > 0 for e in edges])[0]
        idx_neg = np.where([signs[e] < 0 for e in edges])[0]
        s17 = s4.sense_subspace_interference(np.eye(len(edges))[idx_pos], np.eye(len(edges))[idx_neg], W=B)
        # Counterfactual: flip 2 random bonds (single frustration defect!) and measure B^2 shift coherence
        signs_p = dict(signs)
        for (i, j) in undir[:2]:
            signs_p[(i, j)] *= -1.0; signs_p[(j, i)] *= -1.0
        Bp, _ = build_hashimoto(N, adj_sg, signed_weights=signs_p)
        s18 = s4.sense_counterfactual_coherence(B, Bp)
        print(
            f"  [SpinGlass p_neg={p_neg:4.2f}] active_frac={prof['active_mode_frac']:.2f} | "
            f"K_act={prof['K_p90_active']:7.2f} vs K_raw={prof['K_p90']:10.1f} | "
            f"+J/-J #17 leak={s17['cross_block_leakage']:.4f} | 2-Bond-Flip #18 dH_rk={s18['shift_eff_rank']:.2f}"
        )


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(120)
    scan_120_1_navier_stokes(rng)
    scan_120_2_su3_gauge(rng)
    scan_120_3_number_theory(rng)
    scan_120_4_anderson(rng)
    scan_120_5_qchaos(rng)
    scan_120_6_7_graphs_and_spinglass(rng)
    print(f"\nPass 120 v4 New-Senses Retroactive Discovery Scan complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
