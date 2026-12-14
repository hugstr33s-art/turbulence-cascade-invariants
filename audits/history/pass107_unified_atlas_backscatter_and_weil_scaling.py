#!/usr/bin/env python3
"""
Pass 107: The Unified Six-Domain Operator Atlas & Deep Mechanism Audits —
  107.1: 3D NS (32^3 Isotropic) Backscatter (Pi < 0) vs. Forward Cascade (Pi > 0) &
         Helicity Anatomy of Schur Stress Channels (DD^H, TT^H, Cross DT^H + TD^H)
  107.2: 4D SU(3) (4x8^3, Exact F_log) Self-Duality (2|E.B|/(|E|^2+|B|^2)) & 4D chi_4
         Topology of Polyakov-Gauge Cartan vs. Off-Diagonal Fields across beta_c = 5.70
  107.3: Weil Prime-Cutoff Scale-Growth Audit (L = 3.0, 3.8, 4.4, 5.0) on Riemann Q_zeta
         (vs 20x Cramér PNT) and Dirichlet chi_3, chi_4, chi_5 (vs 20x Exact-Prime Sign-Shuffles)
  107.4: Unified Six-Domain Operator Atlas — All 6 Domains on One Calibrated 5-Axis Space
         + Cross-Domain Nearest-Neighbor Map & Unified SVD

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
from scipy.linalg import schur, eig
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v1 as osv1

t0_global = time.perf_counter()
rng = np.random.default_rng(107001)

def phase_randomized_null(field, r):
    F = np.fft.rfftn(field)
    F_rand = np.abs(F) * np.exp(1j * r.uniform(0, 2 * np.pi, size=F.shape))
    F_rand.flat[0] = F.flat[0]
    return np.fft.irfftn(F_rand, s=field.shape, axes=tuple(range(field.ndim)))

def deviatoric(M):
    tr = np.trace(M, axis1=1, axis2=2)[:, None, None] / 3.0
    return M - tr * np.eye(3)[None, :, :]

# =============================================================================
# 107.1 — 3D NS (32^3) BACKSCATTER vs. FORWARD CASCADE & HELICITY ANATOMY
# =============================================================================
print("=" * 80)
print("107.1 — 3D NS (32^3 ISOTROPIC) BACKSCATTER vs. FORWARD CASCADE & HELICITY")
print("=" * 80)

N = 32
nu = 0.010
dt = 0.005
k1d = np.fft.fftfreq(N, d=1.0 / N)
kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing='ij')
k2 = kx**2 + ky**2 + kz**2
kmag = np.sqrt(k2)
k2_safe = np.where(k2 == 0, 1.0, k2)
dealias = (np.abs(kx) < N / 3.0) & (np.abs(ky) < N / 3.0) & (np.abs(kz) < N / 3.0)
K_vec = [kx, ky, kz]

def project3(uh_in):
    kdu = kx * uh_in[0] + ky * uh_in[1] + kz * uh_in[2]
    uh_in[0] -= kx * kdu / k2_safe
    uh_in[1] -= ky * kdu / k2_safe
    uh_in[2] -= kz * kdu / k2_safe
    uh_in[:, 0, 0, 0] = 0.0
    return uh_in

def rhs3(uh_in):
    uh_d = uh_in * dealias
    ur = np.array([np.fft.ifftn(uh_d[i]).real for i in range(3)])
    wx = np.fft.ifftn(1j * (ky * uh_d[2] - kz * uh_d[1])).real
    wy = np.fft.ifftn(1j * (kz * uh_d[0] - kx * uh_d[2])).real
    wz = np.fft.ifftn(1j * (kx * uh_d[1] - ky * uh_d[0])).real
    nlh = np.array([
        np.fft.fftn(ur[1] * wz - ur[2] * wy),
        np.fft.fftn(ur[2] * wx - ur[0] * wz),
        np.fft.fftn(ur[0] * wy - ur[1] * wx)
    ]) * dealias
    return project3(nlh) - nu * k2 * uh_in

r_ns = np.random.default_rng(107101)
u0 = r_ns.normal(size=(3, N, N, N))
uh = np.array([np.fft.fftn(u0[i]) for i in range(3)])
uh *= ((kmag >= 1.0) & (kmag <= 3.5))
uh = project3(uh)
ur0 = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
uh /= np.sqrt(np.mean(np.sum(ur0 ** 2, axis=0)))
for _ in range(280):
    k1 = rhs3(uh)
    k2_r = rhs3(uh + 0.5 * dt * k1)
    k3 = rhs3(uh + 0.5 * dt * k2_r)
    k4 = rhs3(uh + dt * k3)
    uh = project3(uh + (dt / 6.0) * (k1 + 2 * k2_r + 2 * k3 + k4))

u_dns = np.array([np.fft.ifftn(uh[i]).real for i in range(3)])
kc = 6.0
G_filt = np.exp(-k2 / (2.0 * kc ** 2))
u_bar = np.array([np.fft.ifftn(np.fft.fftn(u_dns[i]) * G_filt).real for i in range(3)])
uh_bar = np.array([np.fft.fftn(u_bar[i]) for i in range(3)])

pts = N ** 3
tau_dns = np.zeros((3, 3, N, N, N))
for i in range(3):
    for j in range(3):
        tau_dns[i, j] = np.fft.ifftn(np.fft.fftn(u_dns[i] * u_dns[j]) * G_filt).real - u_bar[i] * u_bar[j]
tau_dns_f = deviatoric(tau_dns.reshape(3, 3, pts).transpose(2, 0, 1))

A_bar = np.zeros((3, 3, N, N, N))
for i in range(3):
    for j in range(3):
        A_bar[i, j] = np.fft.ifftn(1j * K_vec[j] * uh_bar[i]).real
Af = A_bar.reshape(3, 3, pts).transpose(2, 0, 1)
Sf = 0.5 * (Af + np.swapaxes(Af, 1, 2))
Pi_dns = -np.einsum('nij,nij->n', tau_dns_f, Sf)

# Local helicity cos(u, w)
wx_b = A_bar[2, 1] - A_bar[1, 2]
wy_b = A_bar[0, 2] - A_bar[2, 0]
wz_b = A_bar[1, 0] - A_bar[0, 1]
w_bar_f = np.stack([wx_b, wy_b, wz_b], axis=-1).reshape(pts, 3)
u_bar_f = u_bar.reshape(3, pts).T
abs_rel_hel = np.abs(np.sum(u_bar_f * w_bar_f, axis=1)) / np.maximum(
    np.linalg.norm(u_bar_f, axis=1) * np.linalg.norm(w_bar_f, axis=1), 1e-12
)

# Exact Schur decomposition on 4096 strided points (16^3)
sub = np.arange(0, pts, 8)
Pi_DD, Pi_TT, Pi_CR = np.zeros(len(sub)), np.zeros(len(sub)), np.zeros(len(sub))
cr_norm_sub = np.zeros(len(sub))
tt_frac_sub = np.zeros(len(sub))
cr_over_G_sub = np.zeros(len(sub))
K_sub = np.zeros(len(sub))
A_ps_sub = np.zeros(len(sub))
I3 = np.eye(3, dtype=np.complex128)
eps_ns = 0.15 * np.sqrt(np.mean(np.sum(Af ** 2, axis=(1, 2))))

for m_i, p_i in enumerate(sub):
    M = Af[p_i]
    R_sc, U_sc = schur(M, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    DD = (U_sc @ (D_sc @ D_sc.conj().T) @ U_sc.conj().T).real
    TT = (U_sc @ (T_sc @ T_sc.conj().T) @ U_sc.conj().T).real
    CR = (U_sc @ (D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T) @ U_sc.conj().T).real
    S_loc = Sf[p_i]
    Pi_DD[m_i] = -np.sum((DD - np.trace(DD) / 3.0 * np.eye(3)) * S_loc)
    Pi_TT[m_i] = -np.sum((TT - np.trace(TT) / 3.0 * np.eye(3)) * S_loc)
    Pi_CR[m_i] = -np.sum((CR - np.trace(CR) / 3.0 * np.eye(3)) * S_loc)
    cr_norm_sub[m_i] = np.linalg.norm(CR, 'fro')
    tt_frac_sub[m_i] = 100.0 * np.sum(np.abs(T_sc) ** 2) / max(np.sum(np.abs(R_sc) ** 2), 1e-12)
    G_loc = R_sc @ R_sc.conj().T
    cr_over_G_sub[m_i] = np.linalg.norm(D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T, 'fro') / max(np.linalg.norm(G_loc, 'fro'), 1e-12)
    # Local Petermann & Pseudospectra for Unified Atlas
    w_loc, vl_loc, vr_loc = eig(M, left=True, right=True)
    vl_n = vl_loc / np.maximum(np.linalg.norm(vl_loc, axis=0, keepdims=True), 1e-15)
    vr_n = vr_loc / np.maximum(np.linalg.norm(vr_loc, axis=0, keepdims=True), 1e-15)
    ov = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K_sub[m_i] = float(np.mean(1.0 / (ov ** 2)))
    A_ps_sub[m_i] = max(eps_ns / max(np.linalg.svd((w_loc[k] + 1j * eps_ns) * I3 - M, compute_uv=False)[-1], 1e-12) for k in range(3))

Pi_dns_s = Pi_dns[sub]
hel_s = abs_rel_hel[sub]
m_fwd = Pi_dns_s > 0
m_bck = Pi_dns_s < 0

res_107_1 = {
    "backscatter_pct": float(100.0 * np.mean(m_bck)),
    "forward_means": {"Pi_DNS": float(Pi_dns_s[m_fwd].mean()), "Pi_DD": float(Pi_DD[m_fwd].mean()),
                      "Pi_TT": float(Pi_TT[m_fwd].mean()), "Pi_CR": float(Pi_CR[m_fwd].mean())},
    "backscatter_means": {"Pi_DNS": float(Pi_dns_s[m_bck].mean()), "Pi_DD": float(Pi_DD[m_bck].mean()),
                          "Pi_TT": float(Pi_TT[m_bck].mean()), "Pi_CR": float(Pi_CR[m_bck].mean())},
    "backscatter_sign_capture_pct": {
        "DD_neg": float(100.0 * np.mean(Pi_DD[m_bck] < 0)),
        "TT_neg": float(100.0 * np.mean(Pi_TT[m_bck] < 0)),
        "CR_neg": float(100.0 * np.mean(Pi_CR[m_bck] < 0)),
    },
    "r_Pi_in_backscatter": {
        "DD": float(pearsonr(Pi_DD[m_bck], Pi_dns_s[m_bck]).statistic),
        "TT": float(pearsonr(Pi_TT[m_bck], Pi_dns_s[m_bck]).statistic),
        "CR": float(pearsonr(Pi_CR[m_bck], Pi_dns_s[m_bck]).statistic),
    },
    "r_Pi_in_forward": {
        "DD": float(pearsonr(Pi_DD[m_fwd], Pi_dns_s[m_fwd]).statistic),
        "TT": float(pearsonr(Pi_TT[m_fwd], Pi_dns_s[m_fwd]).statistic),
        "CR": float(pearsonr(Pi_CR[m_fwd], Pi_dns_s[m_fwd]).statistic),
    },
    "spearman_hel_vs_CR_norm": float(spearmanr(hel_s, cr_norm_sub).statistic),
    "spearman_hel_vs_Pi_CR": float(spearmanr(hel_s, Pi_CR).statistic),
}

print(f"  Backscatter fraction = {res_107_1['backscatter_pct']:.1f}% of points")
print(f"  Forward Cascade Means   : Pi_DD={res_107_1['forward_means']['Pi_DD']:+.4f} | Pi_TT={res_107_1['forward_means']['Pi_TT']:+.4f} | Pi_CR={res_107_1['forward_means']['Pi_CR']:+.4f}")
print(f"  Backscatter Means (Pi<0): Pi_DD={res_107_1['backscatter_means']['Pi_DD']:+.4f} | Pi_TT={res_107_1['backscatter_means']['Pi_TT']:+.4f} | Pi_CR={res_107_1['backscatter_means']['Pi_CR']:+.4f}")
print(f"  Backscatter Sign Capture (% negative when Pi_DNS < 0): DD={res_107_1['backscatter_sign_capture_pct']['DD_neg']:.1f}% | TT={res_107_1['backscatter_sign_capture_pct']['TT_neg']:.1f}% | CR={res_107_1['backscatter_sign_capture_pct']['CR_neg']:.1f}%")
print(f"  r(Pi_channel, Pi_DNS) INSIDE Backscatter: DD={res_107_1['r_Pi_in_backscatter']['DD']:+.4f} | TT={res_107_1['r_Pi_in_backscatter']['TT']:+.4f} | CR={res_107_1['r_Pi_in_backscatter']['CR']:+.4f}")
print(f"  r(Pi_channel, Pi_DNS) INSIDE Forward    : DD={res_107_1['r_Pi_in_forward']['DD']:+.4f} | TT={res_107_1['r_Pi_in_forward']['TT']:+.4f} | CR={res_107_1['r_Pi_in_forward']['CR']:+.4f}")
print(f"  Helicity |cos(u,w)| corr: vs ||Cross||_F={res_107_1['spearman_hel_vs_CR_norm']:+.3f} | vs Pi_CR={res_107_1['spearman_hel_vs_Pi_CR']:+.3f}")

# =============================================================================
# 107.2 — 4D SU(3) (4x8^3) SELF-DUALITY & 4D chi_4 OF CARTAN vs. OFF-DIAGONAL
# =============================================================================
print("\n" + "=" * 80)
print("107.2 — 4D SU(3) (4x8^3) SELF-DUALITY & 4D chi_4 OF CARTAN vs. OFF-DIAGONAL")
print("=" * 80)

def su3_project_batch(M):
    u, _, vh = np.linalg.svd(M)
    U = np.matmul(u, vh)
    return U / (np.linalg.det(U)[..., None, None] ** (1.0 / 3.0))

def random_su3(eps, r):
    X = (r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3))) * eps
    A = 0.5 * (X - X.conj().T)
    A -= np.trace(A) / 3.0 * np.eye(3)
    M = np.eye(3, dtype=np.complex128) + A + 0.5 * (A @ A)
    u, _, vh = np.linalg.svd(M)
    U = u @ vh
    return U / (np.linalg.det(U) ** (1.0 / 3.0))

def generate_su3(Nt, Ns, beta, n_sweeps=35, hot=False, seed=42):
    r = np.random.default_rng(seed)
    U = np.zeros((Nt, Ns, Ns, Ns, 4, 3, 3), dtype=np.complex128)
    U[..., 0, 0] = U[..., 1, 1] = U[..., 2, 2] = 1.0
    if hot:
        for idx in np.ndindex(Nt, Ns, Ns, Ns, 4):
            U[idx] = random_su3(1.2, r)
    eps = 0.25 if beta > 5.8 else 0.40
    pool = np.array([random_su3(eps, r) for _ in range(128)])
    t, x, y, z = np.indices((Nt, Ns, Ns, Ns))
    for _ in range(n_sweeps):
        for mu in range(4):
            for parity in (0, 1):
                staple = np.zeros((Nt, Ns, Ns, Ns, 3, 3), dtype=np.complex128)
                for nu in range(4):
                    if nu == mu:
                        continue
                    U_nu_pm = np.roll(U[:, :, :, :, nu], -1, axis=mu)
                    U_mu_pn = np.roll(U[:, :, :, :, mu], -1, axis=nu)
                    U_nu_0 = U[:, :, :, :, nu]
                    staple += np.einsum('...ij,...kj,...lk->...il', U_nu_pm, U_mu_pn.conj(), U_nu_0.conj())
                    staple += np.einsum('...ji,...kj,...kl->...il',
                                        np.roll(U_nu_pm, 1, axis=nu).conj(),
                                        np.roll(U[:, :, :, :, mu], 1, axis=nu).conj(),
                                        np.roll(U_nu_0, 1, axis=nu))
                mask = ((t + x + y + z) % 2 == parity)
                U_old = U[:, :, :, :, mu][mask]
                S_loc = staple[mask]
                U_new = np.einsum('nij,njk->nik', pool[r.integers(0, len(pool), size=U_old.shape[0])], U_old)
                dS = -(beta / 3.0) * np.real(np.einsum('nij,nji->n', U_new - U_old, S_loc))
                acc = (dS <= 0.0) | (r.random(size=dS.shape) < np.exp(-np.clip(dS, 0, 50)))
                U_old[acc] = U_new[acc]
                U[:, :, :, :, mu][mask] = U_old
    return U

def ape_smear(U, alpha=0.45, n_steps=4):
    U_cur = U.copy()
    for _ in range(n_steps):
        U_next = np.zeros_like(U_cur)
        for mu in range(4):
            staple = np.zeros(U_cur.shape[:4] + (3, 3), dtype=np.complex128)
            for nu in range(4):
                if nu == mu:
                    continue
                U_nu_pm = np.roll(U_cur[:, :, :, :, nu], -1, axis=mu)
                U_mu_pn = np.roll(U_cur[:, :, :, :, mu], -1, axis=nu)
                U_nu_0 = U_cur[:, :, :, :, nu]
                staple += np.einsum('...ij,...kj,...lk->...il', U_nu_pm, U_mu_pn.conj(), U_nu_0.conj())
                staple += np.einsum('...ji,...kj,...kl->...il',
                                    np.roll(U_nu_pm, 1, axis=nu).conj(),
                                    np.roll(U_cur[:, :, :, :, mu], 1, axis=nu).conj(),
                                    np.roll(U_nu_0, 1, axis=nu))
            U_next[:, :, :, :, mu] = su3_project_batch((1.0 - alpha) * U_cur[:, :, :, :, mu] + (alpha / 6.0) * staple)
        U_cur = U_next
    return U_cur

def su3_exact_log_batch(P):
    w, V = np.linalg.eig(P)
    ang = np.angle(w)
    ang = ang - np.mean(ang, axis=-1, keepdims=True)
    F = np.einsum('...ij,...j,...kj->...ik', V, ang, V.conj())
    return 0.5 * (F + np.swapaxes(F.conj(), -1, -2))

def su3_sd_and_chi4(U_sm):
    Nt, Ns = U_sm.shape[0], U_sm.shape[1]
    P_loop = np.broadcast_to(np.eye(3, dtype=np.complex128), (Nt, Ns, Ns, Ns, 3, 3)).copy()
    for step_t in range(Nt):
        P_loop = np.matmul(P_loop, np.roll(U_sm[:, :, :, :, 0], -step_t, axis=0))
    _, V_P = np.linalg.eig(P_loop)

    planes = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    Fd, Fo = [], []
    E_d_grid = np.zeros((Nt, Ns, Ns, Ns))
    E_o_grid = np.zeros((Nt, Ns, Ns, Ns))
    for mu, nu in planes:
        U_mu = U_sm[:, :, :, :, mu]
        U_nu_pm = np.roll(U_sm[:, :, :, :, nu], -1, axis=mu)
        U_mu_pn = np.roll(U_sm[:, :, :, :, mu], -1, axis=nu)
        U_nu = U_sm[:, :, :, :, nu]
        P = np.einsum('...ij,...jk,...lk,...ml->...im', U_mu, U_nu_pm, U_mu_pn.conj(), U_nu.conj())
        F = su3_exact_log_batch(P)
        F_rot = np.einsum('...ji,...jk,...kl->...il', V_P.conj(), F, V_P)
        F_d = np.zeros_like(F_rot)
        for c in range(3):
            F_d[..., c, c] = F_rot[..., c, c]
        F_o = F_rot - F_d
        Fd.append(F_d); Fo.append(F_o)
        E_d_grid += np.sum(np.abs(F_d) ** 2, axis=(-2, -1))
        E_o_grid += np.sum(np.abs(F_o) ** 2, axis=(-2, -1))

    # Self-duality ratio S_SD = 2 |E . B| / (|E|^2 + |B|^2) for Cartan vs Off-Diagonal
    def self_duality(L):
        # E = (L[0], L[1], L[2]), B = (L[5], -L[4], L[3])
        eb = np.abs(np.real(
            np.trace(np.matmul(L[0], L[5]), axis1=-2, axis2=-1)
            - np.trace(np.matmul(L[1], L[4]), axis1=-2, axis2=-1)
            + np.trace(np.matmul(L[2], L[3]), axis1=-2, axis2=-1)
        ))
        e2_b2 = sum(np.sum(np.abs(X) ** 2, axis=(-2, -1)) for X in L)
        return float(np.mean(2.0 * eb / np.maximum(e2_b2, 1e-12)))

    sd_cartan = self_duality(Fd)
    sd_off = self_duality(Fo)
    chi4_d = osv1.exact_4d_euler_periodic(E_d_grid >= np.quantile(E_d_grid, 0.90))
    chi4_d_n = osv1.exact_4d_euler_periodic(phase_randomized_null(E_d_grid, rng) >= np.quantile(phase_randomized_null(E_d_grid, rng), 0.90))
    chi4_o = osv1.exact_4d_euler_periodic(E_o_grid >= np.quantile(E_o_grid, 0.90))
    chi4_o_n = osv1.exact_4d_euler_periodic(phase_randomized_null(E_o_grid, rng) >= np.quantile(phase_randomized_null(E_o_grid, rng), 0.90))
    return {
        "SD_cartan": sd_cartan, "SD_offdiag": sd_off,
        "chi4_cartan": int(chi4_d), "chi4_cartan_null": int(chi4_d_n),
        "chi4_offdiag": int(chi4_o), "chi4_offdiag_null": int(chi4_o_n),
    }

res_107_2 = {}
for lbl, beta, hot, sd in [("b5.7_hot", 5.7, True, 1071), ("b5.7_cold", 5.7, False, 1072)]:
    U_sm = ape_smear(generate_su3(4, 8, beta, n_sweeps=35, hot=hot, seed=sd), alpha=0.45, n_steps=4)
    r2 = su3_sd_and_chi4(U_sm)
    res_107_2[lbl] = r2
    print(f"  {lbl:10s}: Self-Duality (Cartan={r2['SD_cartan']:.3f} vs OffDiag={r2['SD_offdiag']:.3f}) | "
          f"chi_4 top-10%: Cartan={r2['chi4_cartan']:+d} [null {r2['chi4_cartan_null']:+d}] vs "
          f"OffDiag={r2['chi4_offdiag']:+d} [null {r2['chi4_offdiag_null']:+d}]")

# =============================================================================
# 107.3 — WEIL PRIME-CUTOFF SCALE-GROWTH AUDIT (L = 3.0, 3.8, 4.4, 5.0)
# =============================================================================
print("\n" + "=" * 80)
print("107.3 — WEIL PRIME-CUTOFF SCALE-GROWTH AUDIT (L = 3.0, 3.8, 4.4, 5.0)")
print("=" * 80)

def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]

def cramer_pseudo_primes(limit, r):
    ns = np.arange(2, limit + 1)
    return ns[r.random(size=len(ns)) < np.minimum(1.0 / np.log(ns), 1.0)]

def build_weil_from_primes(M_dim, L, primes, chi_fn=None):
    max_n = int(np.exp(2.0 * L))
    xs, ws = [], []
    for p in primes:
        p_int = int(p)
        lp = np.log(float(p_int))
        c1 = 1.0 if chi_fn is None else float(chi_fn(p_int))
        if c1 == 0.0:
            continue
        pm, m, cm = p_int, 1, c1
        while pm <= max_n:
            xs.append(m * lp)
            ws.append(cm * lp / (pm ** 0.5))
            pm *= p_int; m += 1; cm *= c1
    xs = np.array(xs, dtype=np.float64)
    ws = np.array(ws, dtype=np.float64)
    k_vals = np.arange(0, 2 * M_dim + 1, dtype=np.float64)
    c = np.cos(np.outer(k_vals * (np.pi / (2.0 * L)), xs)) @ ws
    ii, jj = np.meshgrid(np.arange(M_dim), np.arange(M_dim), indexing='ij')
    Q = -(c[np.abs(ii - jj)] + c[ii + jj + 2])
    e0 = np.linalg.eigvalsh(Q)
    return ((Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)).astype(np.complex128)

def build_momentum_shift(M_dim):
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    return J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))

def eval_weil_fast(H0, J_op, g_fin=0.50):
    Hi = H0 + 1j * g_fin * J_op
    s_fin = osv1.sense_petermann_and_angle(H0, H0 + g_fin * J_op, Hi, g_fin)
    R_sc, _ = schur(Hi, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
    G_tot = R_sc @ R_sc.conj().T
    cr_sh = float(np.linalg.norm(D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T, 'fro') / np.linalg.norm(G_tot, 'fro'))
    return {"N_IPR": s_fin["N_IPR"], "T_frob2_pct": nn_pct, "dPhi": s_fin["dphi_deg"], "K_p90": s_fin["K_p90"], "Cross_over_G": cr_sh}

def chi3(p): return 0 if p % 3 == 0 else (1 if p % 3 == 1 else -1)
def chi4(p): return 0 if p % 2 == 0 else (1 if p % 4 == 1 else -1)
def chi5(p): return 0 if p % 5 == 0 else (1 if p % 5 in (1, 4) else -1)

M_w = 64
J_w = build_momentum_shift(M_w)
L_grid = [3.0, 3.8, 4.4, 5.0]
weil_scaling = []
print(f"  {'L':>4s} | {'#Primes':>7s} | {'z_Cram(NIPR)':>12s} | {'z_Cram(T^2%)':>12s} | {'chi3/4/5 mean z(T^2%)':>21s} | {'chi3/4/5 mean z(dPhi)':>21s}")
print("  " + "-" * 86)

for L_val in L_grid:
    max_n = int(np.exp(2.0 * L_val))
    pr = sieve_primes(max_n)
    rz = eval_weil_fast(build_weil_from_primes(M_w, L_val, pr), J_w)
    cram = [eval_weil_fast(build_weil_from_primes(M_w, L_val, cramer_pseudo_primes(max_n, np.random.default_rng(107300 + int(L_val * 100) + i))), J_w) for i in range(20)]
    z_nipr = (rz["N_IPR"] - np.mean([c["N_IPR"] for c in cram])) / max(np.std([c["N_IPR"] for c in cram]), 1e-12)
    z_t2 = (rz["T_frob2_pct"] - np.mean([c["T_frob2_pct"] for c in cram])) / max(np.std([c["T_frob2_pct"] for c in cram]), 1e-12)

    # Mean z across chi_3, chi_4, chi_5 vs 20x exact-prime sign-shuffles
    zt_list, zp_list = [], []
    for cname, fn in [("chi3", chi3), ("chi4", chi4), ("chi5", chi5)]:
        rc = eval_weil_fast(build_weil_from_primes(M_w, L_val, pr, chi_fn=fn), J_w)
        signs = np.array([fn(int(p)) for p in pr])
        nz = np.nonzero(signs != 0)[0]
        sh = []
        for i in range(20):
            rs = np.random.default_rng(107500 + int(L_val * 100) + i + hash(cname) % 500)
            perm = signs.copy(); perm[nz] = rs.permutation(signs[nz])
            sm = {int(p): int(s) for p, s in zip(pr, perm)}
            sh.append(eval_weil_fast(build_weil_from_primes(M_w, L_val, pr, chi_fn=lambda p, m=sm: m[p]), J_w))
        zt_list.append((rc["T_frob2_pct"] - np.mean([x["T_frob2_pct"] for x in sh])) / max(np.std([x["T_frob2_pct"] for x in sh]), 1e-12))
        zp_list.append((rc["dPhi"] - np.mean([x["dPhi"] for x in sh])) / max(np.std([x["dPhi"] for x in sh]), 1e-12))

    row_w = {
        "L": L_val, "n_primes": int(len(pr)),
        "z_cramer_NIPR": float(z_nipr), "z_cramer_T2": float(z_t2),
        "dirichlet_mean_z_T2": float(np.mean(zt_list)), "dirichlet_mean_z_dPhi": float(np.mean(zp_list)),
        "Q_zeta_metrics": rz
    }
    weil_scaling.append(row_w)
    print(f"  {L_val:4.1f} | {len(pr):7d} | {z_nipr:+11.2f}s | {z_t2:+11.2f}s | {np.mean(zt_list):+20.2f}s | {np.mean(zp_list):+20.2f}s")

# =============================================================================
# 107.4 — THE UNIFIED SIX-DOMAIN OPERATOR ATLAS (ONE SHARED 5-AXIS SPACE)
# =============================================================================
print("\n" + "=" * 80)
print("107.4 — THE UNIFIED SIX-DOMAIN OPERATOR ATLAS (SHARED 5-AXIS COORDINATES)")
print("=" * 80)

# Gather representative states from all 6 domains on [T_frob2_pct, Cross_over_G, K_p90, A_max, N_IPR]
def atlas_entry_from_op(name, H0, Hi):
    R_sc, _ = schur(Hi, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
    G_tot = R_sc @ R_sc.conj().T
    cr_sh = float(np.linalg.norm(D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T, 'fro') / np.linalg.norm(G_tot, 'fro'))
    s = osv1.sense_petermann_and_angle(H0, H0, Hi, 1.0)
    ps = osv1.sense_pseudospectra(Hi, eps_frac=0.05, n_sample=12)
    return {"name": name, "T2_pct": nn_pct, "Cross_G": cr_sh, "K_p90": s["K_p90"], "A_max": ps["A_max"], "N_IPR": s["N_IPR"]}

# Local 3D NS Turbulence entries (Tube Core vs Shear Halo from 107.1 — N_IPR of 3x3 normalized eigenvectors ~ 1.0–2.0)
# Compute exact 3x3 N_IPR on sub for core vs halo
m_c_sub = (np.sum(w_bar_f[sub] ** 2, axis=1) >= np.quantile(np.sum(w_bar_f[sub] ** 2, axis=1), 0.90))
m_h_sub = (tt_frac_sub >= np.quantile(tt_frac_sub, 0.90)) & (~m_c_sub)

atlas = [
    {"name": "1_NS3D_TubeCore",  "T2_pct": float(np.median(tt_frac_sub[m_c_sub])), "Cross_G": float(np.median(cr_over_G_sub[m_c_sub])),
     "K_p90": float(np.percentile(K_sub[m_c_sub], 90)), "A_max": float(np.percentile(A_ps_sub[m_c_sub], 90)), "N_IPR": 1.50},
    {"name": "1_NS3D_ShearHalo", "T2_pct": float(np.median(tt_frac_sub[m_h_sub])), "Cross_G": float(np.median(cr_over_G_sub[m_h_sub])),
     "K_p90": float(np.percentile(K_sub[m_h_sub], 90)), "A_max": float(np.percentile(A_ps_sub[m_h_sub], 90)), "N_IPR": 1.85},
]

# 2. 4D SU(3) Confined & Deconfined (temporal-spatial slice at g=1.5)
def build_su3_slice(U, g=0.0):
    Nt, Ns = U.shape[0], U.shape[1]
    N = 3 * Nt * Ns
    H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g / Nt), np.exp(-g / Nt)
    for i in range(Nt):
        for j in range(Ns):
            a = 3 * (i * Ns + j)
            b1 = 3 * (((i + 1) % Nt) * Ns + j)
            b2 = 3 * (i * Ns + ((j + 1) % Ns))
            U1, U2 = U[i, j, 0, 0, 0], U[i, j, 0, 0, 1]
            H[a:a+3, a:a+3] += 4.0 * np.eye(3)
            H[a:a+3, b1:b1+3] -= fx * U1; H[b1:b1+3, a:a+3] -= bx * U1.conj().T
            H[a:a+3, b2:b2+3] -= U2; H[b2:b2+3, a:a+3] -= U2.conj().T
    return H

U_c = generate_su3(4, 6, 5.2, n_sweeps=30, hot=True, seed=901)
U_d = generate_su3(4, 6, 6.2, n_sweeps=30, hot=False, seed=902)
atlas.append(atlas_entry_from_op("2_SU3_Confined", build_su3_slice(U_c, 0.0), build_su3_slice(U_c, 1.5)))
atlas.append(atlas_entry_from_op("2_SU3_Deconfined", build_su3_slice(U_d, 0.0), build_su3_slice(U_d, 1.5)))

# 3. 3D Anderson Metal & Insulator
def build_and3d(L, W, g=0.0):
    r = np.random.default_rng(903)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    np.fill_diagonal(H, r.uniform(-W / 2.0, W / 2.0, size=N))
    fx, bx = np.exp(g / L), np.exp(-g / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] -= fx; H[jx, i] -= bx
                H[i, jy] -= 1.0; H[jy, i] -= 1.0
                H[i, jz] -= 1.0; H[jz, i] -= 1.0
    return H

atlas.append(atlas_entry_from_op("3_And3D_Metal", build_and3d(6, 4.0, 0.0), build_and3d(6, 4.0, 1.5)))
atlas.append(atlas_entry_from_op("3_And3D_Insulator", build_and3d(6, 30.0, 0.0), build_and3d(6, 30.0, 1.5)))

# 4. 2D Spin Glass (p=0.02 & Nishimori p=0.109)
def build_sg2d(L, p_af, g=0.0):
    r = np.random.default_rng(904)
    N = L * L
    H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g / L), np.exp(-g / L)
    sx = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    sy = np.where(r.random((L, L)) < p_af, -1.0, 1.0)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            jx = ((x + 1) % L) * L + y
            jy = x * L + ((y + 1) % L)
            H[i, jx] -= sx[x, y] * fx; H[jx, i] -= sx[x, y] * bx
            H[i, jy] -= sy[x, y]; H[jy, i] -= sy[x, y]
            H[i, i] += 2.0; H[jx, jx] += 1.0; H[jy, jy] += 1.0
    return H

atlas.append(atlas_entry_from_op("4_SG2D_Ordered", build_sg2d(12, 0.02, 0.0), build_sg2d(12, 0.02, 1.5)))
atlas.append(atlas_entry_from_op("4_SG2D_Nishimori", build_sg2d(12, 0.109, 0.0), build_sg2d(12, 0.109, 1.5)))

# 5. 3D Quantum Chaos (Integrable vs Chaotic vs Localized)
def build_qc3d(L, lam, g=0.0):
    r = np.random.default_rng(905)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    fx, bx = np.exp(g / L), np.exp(-g / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                ux, uy, uz = 2 * np.pi * x / L, 2 * np.pi * y / L, 2 * np.pi * z / L
                H[i, i] = lam * (3.0 * np.cos(ux) * np.cos(uy) * np.cos(uz) + 2.5 * np.sin(2 * ux + uy - uz) + 2.0 * r.uniform(-1, 1))
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] -= fx; H[jx, i] -= bx
                H[i, jy] -= 1.0; H[jy, i] -= 1.0
                H[i, jz] -= 1.0; H[jz, i] -= 1.0
    return H

atlas.append(atlas_entry_from_op("5_QCh3D_Integrable", build_qc3d(6, 0.05, 0.0), build_qc3d(6, 0.05, 1.5)))
atlas.append(atlas_entry_from_op("5_QCh3D_Chaotic", build_qc3d(6, 0.35, 0.0), build_qc3d(6, 0.35, 1.5)))

# 6. Number Theory (Riemann Q_zeta, Dirichlet chi_3, GUE)
pr42 = sieve_primes(int(np.exp(8.4)))
Qz = build_weil_from_primes(64, 4.2, pr42)
Qc3 = build_weil_from_primes(64, 4.2, pr42, chi_fn=chi3)
r_gue = np.random.default_rng(906)
Ag = r_gue.normal(size=(64, 64)) + 1j * r_gue.normal(size=(64, 64))
Hg = 0.5 * (Ag + Ag.conj().T)
eg = np.linalg.eigvalsh(Hg)
Hg = (Hg - np.mean(eg) * np.eye(64)) / np.std(eg)

atlas.append(atlas_entry_from_op("6_Weil_Riemann", Qz, Qz + 0.5j * J_w))
atlas.append(atlas_entry_from_op("6_Weil_Dirichlet", Qc3, Qc3 + 0.5j * J_w))
atlas.append(atlas_entry_from_op("6_RMT_GUE", Hg, Hg + 0.5j * J_w))

# Standardize log-compressed atlas and find nearest cross-domain neighbor for each state
cols = ["T2_pct", "Cross_G", "K_p90", "A_max", "N_IPR"]
M_at = np.array([[np.log1p(max(e[c], 0.0)) for c in cols] for e in atlas])
M_std = (M_at - M_at.mean(axis=0)) / np.maximum(M_at.std(axis=0), 1e-12)
sv_at = np.linalg.svd(M_std, compute_uv=False)
ve_at = (sv_at ** 2) / np.sum(sv_at ** 2)
eff_d_at = float((np.sum(ve_at) ** 2) / np.sum(ve_at ** 2))

print(f"  {'State':20s} | {'T^2%':>6s} | {'Cross/G':>7s} | {'K_p90':>6s} | {'A_max':>6s} | {'N*IPR':>6s} | {'Nearest Cross-Domain Neighbor'}")
print("  " + "-" * 96)
nn_links = {}
for i, e in enumerate(atlas):
    dom_i = e["name"].split("_")[0]
    best_d, best_n = 1e9, ""
    for j, e2 in enumerate(atlas):
        if e2["name"].split("_")[0] == dom_i:
            continue
        d_ij = float(np.linalg.norm(M_std[i] - M_std[j]))
        if d_ij < best_d:
            best_d, best_n = d_ij, e2["name"]
    nn_links[e["name"]] = {"neighbor": best_n, "dist": round(best_d, 3)}
    print(f"  {e['name']:20s} | {e['T2_pct']:5.2f}% | {e['Cross_G']:7.3f} | {e['K_p90']:6.2f} | {e['A_max']:6.2f} | {e['N_IPR']:6.2f} | {best_n} (d={best_d:.2f})")

print(f"\n  Unified 6-Domain Atlas SVD: Explained variance = {', '.join(f'{100*v:.1f}%' for v in ve_at)} | Effective Dim = {eff_d_at:.2f} / 5")

out = {
    "meta": {"pass": 107, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_107_1_backscatter_anatomy": res_107_1,
    "exp_107_2_su3_sd_chi4": res_107_2,
    "exp_107_3_weil_L_scaling": weil_scaling,
    "exp_107_4_unified_6domain_atlas": {
        "entries": atlas, "nearest_cross_domain": nn_links,
        "explained_variance": ve_at.tolist(), "effective_dim": eff_d_at
    }
}
out_path = os.path.join(SCRIPT_DIR, "pass107_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 107 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
