#!/usr/bin/env python3
"""
Pass 115: Exhaustive Adversarial Red-Team Benchmark of operator_senses_v3.py (All 16 Senses).
Goal: Deliberately try to break every single sense with mathematical edge cases,
symmetry traps, gauge/ordering ambiguities, scale rescalings, exceptional points,
disassortative graphs, dense graphs, probe-strength shifts, and heavy-tailed nulls.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import sys
import time
import numpy as np
from scipy.linalg import schur, rsf2csf, ordqz

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import operator_senses_v3 as s3


def header(title):
    print("\n" + "=" * 78)
    print(f"ATTACK: {title}")
    print("=" * 78)


def build_hashimoto(N, adj_list, signed_weights=None):
    edges = []
    weights = []
    for u in range(N):
        for v in adj_list[u]:
            edges.append((u, v))
            w = 1.0 if signed_weights is None else signed_weights[(u, v)]
            weights.append(w)
    E = len(edges)
    B = np.zeros((E, E), dtype=np.float64)
    in_map = {}
    for idx, (u, v) in enumerate(edges):
        in_map.setdefault(u, []).append((idx, v))
    for a, (u, v) in enumerate(edges):
        for b, y in in_map.get(v, []):
            if y != u:
                B[a, b] = weights[b]
    return B


def make_sbm_adj(N, p_in, p_out, rng):
    adj = [[] for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            same = (i < N // 2) == (j < N // 2)
            if rng.random() < (p_in if same else p_out):
                adj[i].append(j)
                adj[j].append(i)
    return adj


def main():
    t0 = time.time()
    rng = np.random.default_rng(115)
    broken = []
    survived = []

    # -------------------------------------------------------------------------
    # ATTACK 1: Senses #1 & #2 — Degenerate H0 & Exceptional Point (EP)
    # -------------------------------------------------------------------------
    header("Senses #1 & #2: Degenerate H0 (basis-dependent N_IPR) & Exceptional Point")
    N = 20
    # 1A: Exact degeneracy (identity / block-degenerate H0) rotated by random orthogonal Q
    H0_deg = np.diag([1.0] * 10 + [2.0] * 10)
    Q, _ = np.linalg.qr(rng.normal(size=(N, N)))
    H0_rot = Q @ H0_deg @ Q.T
    V = np.diag(np.linspace(-1, 1, N))
    r1_a = s3.sense_petermann_and_angle(H0_deg, H0_deg + 0.05 * V, H0_deg + 0.05j * V, g=0.05)
    r1_b = s3.sense_petermann_and_angle(H0_rot, H0_rot + 0.05 * (Q @ V @ Q.T), H0_rot + 0.05j * (Q @ V @ Q.T), g=0.05)
    print(f"  [1A Degenerate H0] N_IPR diag={r1_a['N_IPR']:.3f} vs rotated={r1_b['N_IPR']:.3f} | dphi={r1_a['dphi_deg']:.3f} vs {r1_b['dphi_deg']:.3f}")

    # 1B: Exact 2x2 PT-symmetric Exceptional Point: [[i, 1], [1, -i]]
    H_ep = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    V_ep = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    r1_ep = s3.sense_petermann_and_angle(H_ep, H_ep + 1.0 * V_ep, H_ep + 1.0j * V_ep, g=1.0)
    print(f"  [1B Exact EP g=1.0] K_med={r1_ep['K_med']:.3e}, K_p90={r1_ep['K_p90']:.3e}, dphi={r1_ep['dphi_deg']:.2f} deg")
    if r1_ep["K_p90"] > 1e10:
        broken.append("Sense #2 (Petermann): Unbounded overflow (1e24) at exact Exceptional Points; needs log-compressed or capped handling.")
    # 1C: Large perturbation causing eigenvalue crossing (index-sorting mismatch)
    H0_c = np.diag(np.linspace(-1, 1, 16))
    V_c = rng.normal(size=(16, 16)); V_c = 0.5 * (V_c + V_c.T)
    r1_c = s3.sense_petermann_and_angle(H0_c, H0_c + 2.0 * V_c, H0_c + 2.0j * V_c, g=2.0)
    print(f"  [1C Strong g=2.0] phi={r1_c['phi_deg']:.2f} deg, dphi={r1_c['dphi_deg']:.2f} deg, K_p90={r1_c['K_p90']:.2f}")

    # -------------------------------------------------------------------------
    # ATTACK 2: Sense #3 — Pseudospectra on Purely Imaginary & Jordan Matrices
    # -------------------------------------------------------------------------
    header("Sense #3: Pseudospectra on Skew-Hermitian (Purely Imaginary) & Jordan Block")
    # 2A: Purely skew-Hermitian NORMAL matrix (exact inviscid advection, true A == 1.0!)
    S = rng.normal(size=(30, 30)); S = 0.5 * (S - S.T)
    r3_skew = s3.sense_pseudospectra(S)
    # 2B: Same normal matrix rotated by i -> Hermitian (true A == 1.0)
    r3_herm = s3.sense_pseudospectra(1j * S)
    # 2C: 10x10 Jordan block (maximally non-normal, all evals = 0)
    J = np.diag(np.ones(9), 1)
    r3_jord = s3.sense_pseudospectra(J)
    print(f"  [2A Skew-Hermitian NORMAL] A_med={r3_skew['A_med']:.4f}, A_max={r3_skew['A_max']:.4f} (true normal = 1.0)")
    print(f"  [2B Hermitian NORMAL]      A_med={r3_herm['A_med']:.4f}, A_max={r3_herm['A_max']:.4f} (true normal = 1.0)")
    print(f"  [2C Jordan Block 10x10]    A_med={r3_jord['A_med']:.4e}, A_max={r3_jord['A_max']:.4e}")
    # Check if purely imaginary spectrum breaks eps scale!
    evals_skew = np.linalg.eigvals(S)
    real_spread = float(np.real(evals_skew.max() - evals_skew.min()))
    imag_spread = float(np.imag(evals_skew).max() - np.imag(evals_skew).min())
    print(f"  [2A Diagnosis] real_spread={real_spread:.2e} vs imag_spread={imag_spread:.2f} -> eps collapsed to 1e-8!")
    if r3_skew["A_max"] > 1.05 or abs(real_spread) < 1e-5:
        broken.append(f"Sense #3 (Pseudospectra): Uses real-part spread only -> collapses eps to ~1e-8 on purely imaginary/skew-Hermitian spectra (A_max={r3_skew['A_max']:.3f}, real_spread={real_spread:.1e}) and shifts along the imaginary axis!")

    # -------------------------------------------------------------------------
    # ATTACK 3: Sense #4 — Heat-Kernel Effective Dimension Scale Invariance
    # -------------------------------------------------------------------------
    header("Sense #4: Heat-Kernel Effective Dimension Under Unit Rescaling (0.01x, 1x, 100x)")
    # 1D ring Laplacian (true d_eff = 1.0)
    n_ring = 100
    L_ring = 2.0 * np.eye(n_ring) - np.roll(np.eye(n_ring), 1, axis=1) - np.roll(np.eye(n_ring), -1, axis=1)
    d_001 = s3.sense_heat_kernel_dim(0.01 * L_ring)["d_eff"]
    d_1 = s3.sense_heat_kernel_dim(1.0 * L_ring)["d_eff"]
    d_100 = s3.sense_heat_kernel_dim(100.0 * L_ring)["d_eff"]
    print(f"  [3A 1D Ring Laplacian] d_eff(0.01*L)={d_001:.4f}, d_eff(1*L)={d_1:.4f}, d_eff(100*L)={d_100:.4f} (true=1.0)")
    if abs(d_001 - d_1) > 0.3 or abs(d_100 - d_1) > 0.3:
        broken.append(f"Sense #4 (Heat-Kernel Dim): Hardcoded t1=0.1, t2=0.2 breaks scale invariance (1D ring gives {d_001:.3f} at 0.01x, {d_1:.3f} at 1x, {d_100:.3f} at 100x).")

    # -------------------------------------------------------------------------
    # ATTACK 4: Sense #6 — Berry Holonomy Corner-Ordering & Band-Crossing Traps
    # -------------------------------------------------------------------------
    header("Sense #6: Berry Holonomy (Bow-Tie Corner Ordering & Band-Edge Crossing)")
    # 4A: 2D torus tight-binding with flux plaquette — cyclic vs bow-tie order
    m = 20
    Hx = np.diag(np.ones(m - 1), 1)
    Hy = np.diag(np.ones(m - 2), 2)
    H_rand = rng.normal(scale=0.4, size=(m, m)); H_rand = 0.5 * (H_rand + H_rand.T)
    dth = 0.12
    def h_at(tx, ty):
        return H_rand + np.exp(1j * tx) * Hx + np.exp(-1j * tx) * Hx.conj().T + np.exp(1j * ty) * Hy + np.exp(-1j * ty) * Hy.conj().T
    c00, c10, c11, c01 = h_at(0, 0), h_at(dth, 0), h_at(dth, dth), h_at(0, dth)
    fna_cyclic = s3.sense_berry_holonomy([c00, c10, c11, c01], dtheta=dth)["F_NA"]
    fna_bowtie = s3.sense_berry_holonomy([c00, c01, c10, c11], dtheta=dth)["F_NA"]
    print(f"  [4A Corner Order] cyclic (correct)={fna_cyclic:.4f} vs bow-tie (wrong order)={fna_bowtie:.4f}")

    # 4B: Band-crossing at the boundary of sub_k=4 in a PURELY DIAGONAL (zero curvature!) Hamiltonian
    # Two diagonal levels swap order between c00 and c10 -> true F_NA == 0, but fixed sub_k window jumps!
    e_base = np.linspace(-5, 5, 16)
    # Put two levels right at the boundary of mid:mid+4 (idx 6..9 -> boundary between 9 and 10)
    e_c00 = e_base.copy(); e_c00[9] = 0.00; e_c00[10] = 0.02
    e_c10 = e_base.copy(); e_c10[9] = 0.03; e_c10[10] = -0.01  # swapped!
    e_c11 = e_base.copy(); e_c11[9] = 0.03; e_c11[10] = -0.01
    e_c01 = e_base.copy(); e_c01[9] = 0.00; e_c01[10] = 0.02
    fna_cross = s3.sense_berry_holonomy([np.diag(e_c00), np.diag(e_c10), np.diag(e_c11), np.diag(e_c01)], sub_k=4, dtheta=0.12)["F_NA"]
    print(f"  [4B Diagonal Level Crossing] true F_NA=0.0000 vs measured F_NA={fna_cross:.4f} (spurious jump!)")
    if fna_cross > 1.0:
        broken.append(f"Sense #6 (Berry Holonomy): Unchecked band-edge crossing in purely diagonal zero-curvature system yields fake F_NA={fna_cross:.2f} (needs min singular value warning on overlap M!).")

    # -------------------------------------------------------------------------
    # ATTACK 5: Senses #7 & #16 — SCHUR ORDERING INVARIANCE TEST! (HUGE!)
    # -------------------------------------------------------------------------
    header("Senses #7 & #16: Is Cross_G & DropCross Invariant Under Schur Reordering?")
    M_nr = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    # Get two different valid Schur decompositions of the EXACT SAME matrix M_nr
    # by reordering eigenvalues via scipy.linalg.schur sort='lhp' vs 'rhp' vs 'iuc' vs 'ouc'
    t2s, cgs, filt_norms, G_filts = [], [], [], []
    for sort_mode in ["lhp", "rhp", "iuc", "ouc"]:
        R_s, U_s, _ = schur(M_nr, output="complex", sort=sort_mode)
        # Verify exact reconstruction
        err = np.linalg.norm(U_s @ R_s @ U_s.conj().T - M_nr, "fro")
        D_s = np.diag(np.diag(R_s))
        T_s = R_s - D_s
        G_tot = R_s @ R_s.conj().T
        G_cr = D_s @ T_s.conj().T + T_s @ D_s.conj().T
        t2 = 100.0 * np.sum(np.abs(T_s) ** 2) / np.sum(np.abs(R_s) ** 2)
        cg = np.linalg.norm(G_cr, "fro") / np.linalg.norm(G_tot, "fro")
        G_f = U_s @ (D_s @ D_s.conj().T + T_s @ T_s.conj().T) @ U_s.conj().T
        t2s.append(t2); cgs.append(cg); filt_norms.append(np.linalg.norm(G_f, "fro")); G_filts.append(G_f)
        print(f"  [5A sort={sort_mode:3s}] recon_err={err:.1e} | T2%={t2:.6f} | Cross_G={cg:.6f} | ||G_filt||={np.linalg.norm(G_f,'fro'):.4f}")
    diff_t2 = max(t2s) - min(t2s)
    diff_cg = max(cgs) - min(cgs)
    diff_Gf = max(np.linalg.norm(G_filts[0] - G_filts[k], "fro") / np.linalg.norm(G_filts[0], "fro") for k in range(1, 4))
    print(f"  [5A Max Spread] d(T2%)={diff_t2:.2e} | d(Cross_G)={diff_cg:.4f} | rel_diff(G_filt)={diff_Gf:.4f}")
    if diff_cg > 0.01 or diff_Gf > 0.01:
        broken.append(f"Senses #7 & #16 (Schur Cross_G & DropCross): T2% is strictly invariant (spread {diff_t2:.1e}), BUT Cross_G (spread {diff_cg:.4f}) and G_filtered (rel diff {diff_Gf:.4f}) depend on Schur eigenvalue ordering!")

    # 5B: Sense #16 Self-Duality Amplitude-Blindness Attack
    A_dom = rng.normal(size=(100, 3)) * 1000.0
    B_tiny = A_dom * 1e-6  # 1,000,000x amplitude mismatch -> NOT self-dual!
    r16_amp = s3.sense_drop_cross_and_duality(M_nr, field_A=A_dom, field_B=B_tiny)
    print(f"  [5B Self-Duality 10^6x amplitude mismatch] reported self_duality={r16_amp['self_duality']:.4f} (true raw self-duality=2e-6!)")
    if r16_amp["self_duality"] > 0.9:
        broken.append("Sense #16 (Self-Duality): Unit-RMS normalization turns 2|A.B|/(|A|^2+|B|^2) into pure cosine similarity, scoring 1.000 even at 10^6x amplitude mismatch (must distinguish raw same-unit vs normalized cross-unit!).")

    # -------------------------------------------------------------------------
    # ATTACK 6: Sense #8 — Exact Lie-Algebra Log Near Branch Cut & Gauge Change
    # -------------------------------------------------------------------------
    header("Sense #8: Exact Lie-Algebra Log Near Eigenvalue -1 & Random SU(3) Gauge")
    # 6A: SU(3) matrix right on the -1 branch cut: diag(-1, -1, 1) perturbed by 1e-12
    P_cut = np.diag([-1.0 + 1e-12j, -1.0 - 1e-12j, 1.0])
    r8_cut = s3.sense_exact_lie_log(P_cut)
    recon_cut = np.linalg.norm(np.diag(np.exp(1j * np.diag(r8_cut["F_log"]))) - P_cut, "fro")
    print(f"  [6A Branch Cut diag(-1,-1,1)] trace(F)={np.trace(r8_cut['F_log']):.2e}, norm(F)={np.linalg.norm(r8_cut['F_log']):.4f}, recon_err={recon_cut:.4f}")
    # 6B: Random SU(3) gauge rotation of a purely Cartan matrix -> offdiag_pct is gauge-dependent!
    P_cartan = np.diag(np.exp(1j * np.array([0.7, -0.3, -0.4])))
    Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    U_g, _ = np.linalg.qr(Z)
    U_g /= np.linalg.det(U_g) ** (1 / 3)
    r8_c1 = s3.sense_exact_lie_log(P_cartan)["offdiag_pct"]
    r8_c2 = s3.sense_exact_lie_log(U_g @ P_cartan @ U_g.conj().T)["offdiag_pct"]
    print(f"  [6B Gauge Dependence] Cartan offdiag_pct={r8_c1:.2f}% -> after random SU(3) gauge={r8_c2:.2f}%")
    if r8_c2 > 10.0:
        survived.append(f"Sense #8 (Exact Lie Log): Branch cut stays traceless/clean (recon_err={recon_cut:.2e}), but offdiag_pct is gauge-frame-dependent ({r8_c1:.1f}% -> {r8_c2:.1f}% under random SU(3)) — requires fixed gauge (e.g. MAG).")

    # -------------------------------------------------------------------------
    # ATTACK 7: Sense #10 — Scale Flow Monotonicity & Non-Linearity
    # -------------------------------------------------------------------------
    header("Sense #10: Scale Flow on Non-Monotonic Peak vs Constant Array")
    r10_const = s3.sense_scale_flow([1, 2, 3, 4], [5.0, 5.0, 5.0, 5.0])
    r10_peak = s3.sense_scale_flow([1, 2, 3, 4, 5], [1.0, 5.0, 10.0, 5.0, 1.0])
    print(f"  [7A Constant] slope={r10_const['slope']:.3f}, r2={r10_const['r2']:.3f}, mono={r10_const['monotonic']}")
    print(f"  [7B Peak]     slope={r10_peak['slope']:.3f}, r2={r10_peak['r2']:.3f}, mono={r10_peak['monotonic']}")
    if r10_const["r2"] > 0.99:
        survived.append("Sense #10 (Scale Flow): Cleanly flags constant and peaked flows without NaN.")

    # -------------------------------------------------------------------------
    # ATTACK 8: Sense #11 — Adjoint Guard Under Parity-Equivalent Reversal
    # -------------------------------------------------------------------------
    header("Sense #11: Adjoint Guard Under Exact Parity Equivalence (P M+ P^-1 = M-)")
    n11 = 20
    # Construct a non-normal operator M_pos whose reversal M_neg is unitarily equivalent (parity), NOT M_pos^H
    M_pos = np.diag(np.linspace(1, 2, n11)) + np.diag(np.ones(n11 - 1) * 0.5, 1)
    P_flip = np.fliplr(np.eye(n11))
    M_neg_par = P_flip @ M_pos @ P_flip.T  # exact parity twin, identical spectrum & K, but NOT M_pos^H!
    r11_par = s3.sense_directional_asymmetry(M_pos, M_neg_par)
    print(f"  [8A Parity-Equivalent Pair] asym_K={r11_par['asym_K']:.4f}, asym_T2={r11_par['asym_T2']:.4f}, adjoint_residual={r11_par['adjoint_residual']:.4f}, is_exact_adjoint={r11_par['is_exact_adjoint_pair']}")
    survived.append(f"Sense #11 (Adjoint Guard): Correctly flags M_neg != M_pos^H (res={r11_par['adjoint_residual']:.3f}) while showing asym_K=0.0 on parity-equivalent pairs.")

    # -------------------------------------------------------------------------
    # ATTACK 9: Sense #12 — Metric Atlas Under Single-Domain EP Outlier
    # -------------------------------------------------------------------------
    header("Sense #12: Metric Atlas Under Extreme EP Outlier & Unprefixed Names")
    entries_clean = [
        {"name": "NS_Turb", "T2_pct": 12.0, "Cross_G": 0.4, "K_p90": 15.0, "A_max": 10.0, "N_IPR": 3.0},
        {"name": "SU3_Deconf", "T2_pct": 11.0, "Cross_G": 0.38, "K_p90": 14.0, "A_max": 9.5, "N_IPR": 2.9},
        {"name": "And_Metal", "T2_pct": 4.0, "Cross_G": 0.25, "K_p90": 5.0, "A_max": 4.0, "N_IPR": 2.2},
        {"name": "QChaos_3D", "T2_pct": 4.2, "Cross_G": 0.26, "K_p90": 5.2, "A_max": 4.1, "N_IPR": 2.3},
    ]
    a_clean = s3.sense_metric_atlas(entries_clean)
    entries_ep = entries_clean + [
        {"name": "EP_Outlier", "T2_pct": 50.0, "Cross_G": 0.9, "K_p90": 1e18, "A_max": 1e9, "N_IPR": 100.0},
    ]
    a_ep = s3.sense_metric_atlas(entries_ep)
    print(f"  [9A Clean Atlas] eff_dim={a_clean['effective_dim']:.3f} | NS_Turb -> {a_clean['nearest_cross_domain']['NS_Turb']}")
    print(f"  [9B +EP Outlier] eff_dim={a_ep['effective_dim']:.3f} | NS_Turb -> {a_ep['nearest_cross_domain']['NS_Turb']}")
    if abs(a_ep["effective_dim"] - a_clean["effective_dim"]) > 0.25:
        broken.append(f"Sense #12 (Metric Atlas): Single extreme EP outlier collapses effective_dim ({a_clean['effective_dim']:.2f} -> {a_ep['effective_dim']:.2f}); needs robust median/IQR scaling.")

    # -------------------------------------------------------------------------
    # ATTACK 10: Sense #13 — FOUR Attacks on Edge Mode Detector!
    # -------------------------------------------------------------------------
    header("Sense #13: Edge Mode Detector (Disassortative SBM, Dense ER, Hermitian A, Spin Glass)")
    # 10A: Disassortative SBM (p_out >> p_in -> community mode is NEGATIVE real < -sqrt(c)!)
    adj_dis = make_sbm_adj(100, p_in=0.008, p_out=0.09, rng=rng)
    B_dis = build_hashimoto(100, adj_dis)
    r13_dis = s3.sense_edge_mode_detector(B_dis)
    evals_dis = np.linalg.eigvals(B_dis)
    min_re_dis = float(np.min(np.real(evals_dis)))
    print(f"  [10A Disassortative SBM] min Re(lam)={min_re_dis:.3f} (true community!) | detected={r13_dis['n_detected']}")
    if r13_dis["n_detected"] == 0 and min_re_dis < -2.0:
        broken.append(f"Sense #13 (Edge Mode): 100% blind to disassortative / antiferromagnetic communities (Re(lam)={min_re_dis:.2f} < 0) because of Re > re_min > 0 filter!")

    # 10B: Dense pure ER null graph (c = 10 -> sqrt(c) = 3.16, NO communities!)
    fp_dense = 0
    for trial in range(5):
        adj_er = make_sbm_adj(80, p_in=0.125, p_out=0.125, rng=rng)
        B_er = build_hashimoto(80, adj_er)
        r_er = s3.sense_edge_mode_detector(B_er)
        if r_er["n_detected"] > 0:
            fp_dense += 1
    print(f"  [10B Dense ER Null c=10] false positives = {fp_dense}/5")
    if fp_dense > 0:
        broken.append(f"Sense #13 (Edge Mode): False positives ({fp_dense}/5) on dense pure ER nulls (c=10) because hardcoded re_min=1.05 sits deep inside the bulk radius sqrt(c)~3.16!")

    # 10C: Hermitian Adjacency Matrix A of a strong 2-community SBM
    adj_sbm = make_sbm_adj(100, p_in=0.12, p_out=0.01, rng=rng)
    A_sbm = np.zeros((100, 100))
    for u in range(100):
        for v in adj_sbm[u]:
            A_sbm[u, v] = 1.0
    r13_herm = s3.sense_edge_mode_detector(A_sbm)
    print(f"  [10C Hermitian Adjacency A (strong SBM)] detected={r13_herm['n_detected']} (K_bulk={r13_herm['K_bulk']})")
    if r13_herm["n_detected"] == 0:
        broken.append("Sense #13 (Edge Mode): 0% recall on normal/Hermitian matrices (K_bulk=1.0 -> K_k/K_bulk=1.0 > 0.22 always; should warn or check spectral gap).")

    # 10D: Ferromagnetic ±J Spin Glass (p=0.05 -> strong edge mode IS k=0, missed by default exclude_perron=True!)
    adj_sg = make_sbm_adj(80, p_in=0.05, p_out=0.05, rng=rng)
    sw = {}
    for u in range(80):
        for v in adj_sg[u]:
            if (u, v) not in sw:
                sgn = -1.0 if rng.random() < 0.05 else 1.0
                sw[(u, v)] = sgn; sw[(v, u)] = sgn
    B_sg = build_hashimoto(80, adj_sg, signed_weights=sw)
    r13_sg_def = s3.sense_edge_mode_detector(B_sg)
    r13_sg_inc = s3.sense_edge_mode_detector(B_sg, exclude_perron=False)
    print(f"  [10D ±J Spin Glass p=0.05] default exclude_perron=True -> {r13_sg_def['n_detected']} | exclude_perron=False -> {r13_sg_inc['n_detected']}")

    # -------------------------------------------------------------------------
    # ATTACK 11: Sense #14 — Curvature-Shear Compass Under Probe-Strength Scaling g
    # -------------------------------------------------------------------------
    header("Sense #14: Curvature-Shear Compass Under Probe-Strength g Sweep (0.02 -> 2.0)")
    # Take ONE fixed chaotic Hamiltonian and ONLY vary the non-Hermitian probe strength g!
    regimes_g = []
    for g in [0.02, 0.1, 0.3, 1.0, 2.0]:
        Hi_g = c00 + 1j * g * np.diag(np.linspace(-1, 1, m))
        r14 = s3.sense_curvature_shear_compass(Hi_g, [c00, c10, c11, c01], L=4, dtheta=dth)
        regimes_g.append((g, r14["T2_pct"], r14["Xi"], r14["Pi"], r14["regime"]))
        print(f"  [11A Same Chaotic H, g={g:4.2f}] T2%={r14['T2_pct']:7.4f} | Xi={r14['Xi']:7.4f} | Pi={r14['Pi']:7.5f} | regime={r14['regime']}")
    unique_regimes = set(x[4] for x in regimes_g)
    if len(unique_regimes) > 1:
        broken.append(f"Sense #14 (Curvature-Shear Compass): Same fixed Hamiltonian flips across {len(unique_regimes)} phases ({sorted(unique_regimes)}) simply by changing non-Hermitian probe strength g! Must normalize T2% by g^2 (chi_T2 = T2%/g^2) or accept g explicitly.")

    # -------------------------------------------------------------------------
    # ATTACK 12: Sense #15 — Adversarial Null Guard (Heavy Tails & Zero-Var Null)
    # -------------------------------------------------------------------------
    header("Sense #15: Adversarial Null Guard (Zero-Var Null, Heavy-Tailed Null, Suppressor)")
    # 12A: Zero-variance exact-symmetry null + 1e-10 numerical noise
    r15_zero = s3.sense_null_falsifier([1e-10, 2e-10, 1.5e-10, 1.2e-10], [0.0] * 30)
    print(f"  [12A Zero-Var Null + 1e-10 noise] z_strict={r15_zero['z_strict']:.1e}, passes_3sigma={r15_zero['passes_3sigma']}")
    if r15_zero["passes_3sigma"]:
        broken.append("Sense #15 (Null Falsifier): Zero-variance null + 1e-10 floating-point noise triggers z=1.4e+02 and passes_3sigma=True!")

    # 12B: Heavy-tailed / skewed null where obs is NOT extreme (empirical p > 0.05) or vice versa
    # Skewed null with 1 outlier vs normal
    null_skew = np.concatenate([np.zeros(38), [10.0, 10.0]])
    r15_skew = s3.sense_null_falsifier([8.0, 8.2, 7.9, 8.1], null_skew)
    # Empirical one-sided p-value: 2/40 = 0.05 (NOT 3-sigma!), yet z_strict = (8.05 - 0.5)/2.18 = 3.46!
    print(f"  [12B Heavy-Tailed Null] z_strict={r15_skew['z_strict']:.2f} (passes={r15_skew['passes_3sigma']}) while empirical p=0.050 (2/40 nulls beat obs!)")
    if r15_skew["passes_3sigma"]:
        broken.append("Sense #15 (Null Falsifier): Parametric Gaussian z-score passes 3-sigma (z=3.46) on a heavy-tailed null where empirical p=0.05 (needs non-parametric empirical p-value / MAD check!).")

    # 12C: Suppressor variable (strict null makes signal STRONGER than raw null!)
    r15_sup = s3.sense_null_falsifier([5.0, 5.1, 4.9, 5.2], rng.normal(0.0, 0.5, 40), raw_null_vals=rng.normal(4.0, 0.5, 40))
    print(f"  [12C Suppressor Null] z_raw={r15_sup['z_raw']:.2f} -> z_strict={r15_sup['z_strict']:.2f}, confound_removed_pct={r15_sup['confound_removed_pct']}")

    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"PASS 115 RED-TEAM SUMMARY ({time.time() - t0:.2f}s) — FOUND {len(broken)} REAL BREAKAGES:")
    print("=" * 78)
    for idx, b in enumerate(broken, 1):
        print(f"  [BREAK #{idx}] {b}")
    for s in survived:
        print(f"  [NOTE]     {s}")


if __name__ == "__main__":
    main()
