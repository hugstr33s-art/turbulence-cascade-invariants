#!/usr/bin/env python3
"""
operator_senses_v1.py — Unified, calibrated library of the Nine Native AI Operator Senses
developed and refined across Passes 91–100 (Invariant Pillar Initiative).

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import numpy as np
from scipy.linalg import eig, expm
from scipy.ndimage import label as nd_label


def sense_petermann_and_angle(H0, Hr, Hi, g):
    """
    Senses #1 & #5 (Calibrated):
    - Complex Mobility Angle Phi(g) and non-perturbative excess dPhi = Phi - 45 deg
    - Biorthogonal Petermann K_med, K_p90 and infinitesimal susceptibility chi_K = (K_p90 - 1)/g^2
    - Level spacing <dE> and N*IPR of Hermitian H0
    """
    e0, v0 = np.linalg.eigh(H0)
    er = np.linalg.eigvalsh(Hr)
    ei, vl, vr = eig(Hi, left=True, right=True)

    # Complex Mobility Angle
    idx_i = np.argsort(np.real(ei))
    ei_s = ei[idx_i]
    d_re = np.sqrt(np.mean(np.abs(er - e0) ** 2))
    d_im = np.sqrt(np.mean(np.abs(ei_s - e0) ** 2))
    phi = float(np.degrees(np.arctan2(d_im, max(d_re, 1e-15))))

    # Petermann factors
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K = 1.0 / (ov ** 2)
    K_med = float(np.median(K))
    K_p90 = float(np.percentile(K, 90))
    chi_K_p90 = float((K_p90 - 1.0) / max(g ** 2, 1e-12))

    # Mechanistic diagnostics: N*IPR and mean level spacing
    N = H0.shape[0]
    ipr = np.sum(np.abs(v0) ** 4, axis=0)
    n_ipr = float(N * np.median(ipr))
    spacings = np.diff(e0)
    mean_dE = float(np.mean(spacings)) if len(spacings) > 0 else 0.0

    return {
        "phi_deg": phi,
        "dphi_deg": phi - 45.0,
        "K_med": K_med,
        "K_p90": K_p90,
        "chi_K_p90": chi_K_p90,
        "N_IPR": n_ipr,
        "mean_dE": mean_dE,
    }


def sense_pseudospectra(Hi, eps_frac=0.05, n_sample=16):
    """
    Sense #7: Dimensionless Resolvent Pseudospectral Amplification A(z) = eps * ||(zI - Hi)^{-1}||_2
    evaluated at z_k = lambda_k + i*eps for n_sample mid-spectrum eigenvalues.
    """
    evals = np.linalg.eigvals(Hi)
    idx = np.argsort(np.real(evals))
    evals = evals[idx]
    N = len(evals)
    spread = max(float(np.real(evals[-1] - evals[0])), 1e-6)
    eps = eps_frac * spread / max(np.sqrt(N), 1.0)
    sample_idx = np.linspace(N // 5, 4 * N // 5, min(n_sample, max(1, N // 2)), dtype=int)
    I = np.eye(N, dtype=np.complex128)
    amps = []
    for k in sample_idx:
        z = evals[k] + 1j * eps
        s_min = np.linalg.svd(z * I - Hi, compute_uv=False)[-1]
        amps.append(float(eps / max(s_min, 1e-12)))
    return {
        "A_med": float(np.median(amps)),
        "A_max": float(np.max(amps)),
    }


def sense_heat_kernel_deff(H0, t_val=2.0):
    """
    Sense #3: Heat-kernel spectral dimension d_eff(t) = -2 d ln Z(t) / d ln t
    for positive-shifted operator H0 - E_min I.
    """
    e0 = np.linalg.eigvalsh(H0)
    lam = np.maximum(e0 - e0[0], 0.0)
    dt = 0.02 * t_val
    Z1 = float(np.sum(np.exp(-(t_val - dt) * lam)))
    Z2 = float(np.sum(np.exp(-(t_val + dt) * lam)))
    dlnZ = np.log(max(Z2, 1e-300)) - np.log(max(Z1, 1e-300))
    dlnt = np.log(t_val + dt) - np.log(t_val - dt)
    return float(-2.0 * dlnZ / dlnt)


def sense_nonabelian_berry(H_00, H_10, H_11, H_01, n_sub=4):
    """
    Sense #8: Non-Abelian Wilczek-Zee Berry Holonomy ||U_loop - I||_F
    on the n_sub lowest (or mid-band) eigenstates around a small 2-parameter plaquette.
    """
    mats = [H_00, H_10, H_11, H_01]
    V_list = []
    for M in mats:
        _, V = np.linalg.eigh(M)
        mid = M.shape[0] // 2
        V_list.append(V[:, mid:mid + n_sub])
    # Polar-projected unitary overlap links
    U_loop = np.eye(n_sub, dtype=np.complex128)
    for k in range(4):
        O = V_list[k].conj().T @ V_list[(k + 1) % 4]
        u, _, vh = np.linalg.svd(O)
        U_loop = U_loop @ (u @ vh)
    f_na = float(np.linalg.norm(U_loop - np.eye(n_sub), 'fro') / np.sqrt(n_sub))
    return f_na


def exact_3d_betti_periodic(mask):
    """Sense #9 (3D): Exact periodic 3D cubical Betti numbers (b0, b1, b2, chi3)."""
    m = mask.astype(np.uint8)
    V = int(m.sum())
    if V == 0:
        return 0, 0, 0, 0
    E = (int((m & np.roll(m, -1, axis=0)).sum())
         + int((m & np.roll(m, -1, axis=1)).sum())
         + int((m & np.roll(m, -1, axis=2)).sum()))
    F = (int((m & np.roll(m, -1, axis=0) & np.roll(m, -1, axis=1) & np.roll(np.roll(m, -1, axis=0), -1, axis=1)).sum())
         + int((m & np.roll(m, -1, axis=1) & np.roll(m, -1, axis=2) & np.roll(np.roll(m, -1, axis=1), -1, axis=2)).sum())
         + int((m & np.roll(m, -1, axis=2) & np.roll(m, -1, axis=0) & np.roll(np.roll(m, -1, axis=2), -1, axis=0)).sum()))
    m_x = m & np.roll(m, -1, axis=0)
    m_xy = m_x & np.roll(m_x, -1, axis=1)
    C = int((m_xy & np.roll(m_xy, -1, axis=2)).sum())
    chi = V - E + F - C

    struct6 = np.zeros((3, 3, 3), dtype=int)
    struct6[1, 1, 1] = 1
    struct6[0, 1, 1] = struct6[2, 1, 1] = 1
    struct6[1, 0, 1] = struct6[1, 2, 1] = 1
    struct6[1, 1, 0] = struct6[1, 1, 2] = 1

    def count_cc(bm, struct):
        lbl, n_cc = nd_label(bm, structure=struct)
        if n_cc <= 1:
            return int(n_cc)
        parent = list(range(n_cc + 1))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        for axis in range(3):
            sl0 = np.take(lbl, 0, axis=axis)
            sl1 = np.take(lbl, -1, axis=axis)
            both = (sl0 > 0) & (sl1 > 0)
            if np.any(both):
                for u, v in zip(sl0[both], sl1[both]):
                    union(int(u), int(v))
        return len({find(i) for i in range(1, n_cc + 1)})

    b0 = count_cc(m, struct6)
    comp = 1 - m
    b2 = 1 if int(comp.sum()) == 0 else max(0, count_cc(comp, np.ones((3, 3, 3), dtype=int)) - 1)
    b1 = max(0, b0 + b2 - chi)
    return int(b0), int(b1), int(b2), int(chi)


def exact_4d_euler_periodic(mask):
    """Sense #9 (4D): Exact periodic 4D hypercubical Euler characteristic chi_4."""
    m = mask.astype(np.uint8)
    V = int(m.sum())
    if V == 0:
        return 0
    e_axes = [m & np.roll(m, -1, axis=a) for a in range(4)]
    E = sum(int(x.sum()) for x in e_axes)
    f_pairs = {}
    F = 0
    for a in range(4):
        for b in range(a + 1, 4):
            fab = e_axes[a] & np.roll(e_axes[a], -1, axis=b)
            f_pairs[(a, b)] = fab
            F += int(fab.sum())
    c_triples = {}
    C = 0
    for a in range(4):
        for b in range(a + 1, 4):
            for c in range(b + 1, 4):
                cabc = f_pairs[(a, b)] & np.roll(f_pairs[(a, b)], -1, axis=c)
                c_triples[(a, b, c)] = cabc
                C += int(cabc.sum())
    H = int((c_triples[(0, 1, 2)] & np.roll(c_triples[(0, 1, 2)], -1, axis=3)).sum())
    return int(V - E + F - C + H)
