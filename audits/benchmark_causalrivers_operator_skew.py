"""
Zero-Training Invariant Pillar Coherence-Signed Woodbury Block Transfer Entropy Benchmark on
CausalRivers (ICLR 2025, v4).

Evaluates closed-form Scale-Invariant Log-Rating-Curve + Smooth arcsinh Innovation Scaling +
Coherence-Signed Woodbury Block Multivariate Transfer Entropy + Skew-Oriented Lag-0 Residual
Precision Skeleton (Omega = Sigma_E^{-1}) + Max-Min 2-Hop Bottleneck Transitive Pruning
(Invariant Pillar Sense #56) on real German river discharge networks (East Germany 666 gauges
& unseen Bavaria 494 gauges, 6H resolution), strictly in the Data-Only Track (strictly
invariant under arbitrary per-station positive rescaling X_i -> c_i * X_i; zero river-size
shortcut, zero elevation metadata, zero GPU training, zero cross-region tuning).

Repository: https://github.com/hugstr33s-art/turbulence-cascade-invariants
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import argparse
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd


def exact_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    n = len(s_sorted)
    diffs = np.diff(s_sorted) > 1e-12
    starts = np.empty(int(np.sum(diffs)) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = np.flatnonzero(diffs) + 1
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1
    ranks = np.repeat(0.5 * (starts + ends) + 1.0, (ends - starts) + 1)
    u = float(np.sum(ranks[y_sorted == 1])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def invariant_pillar_operator_causal_v4(
    X: np.ndarray,
    max_lag: int = 6,
    ridge: float = 0.05,
    te_skew_w: float = 1.50,
    pcorr_w: float = 0.80,
    maxmin_gamma: float = 0.25,
) -> np.ndarray:
    """
    Strictly scale-invariant (Data-Only Track) causal graph estimator (v4, Sense #56):
      1. Scale-invariant log-rating-curve transform: log1p((X - min(X)) / scale(X))
         (exact invariance under X_i -> c_i * X_i for arbitrary c_i > 0).
      2. Smooth arcsinh((dX - med) / (2 * MAD)) innovation scaling (preserves flood-wave
         peaks without hard-clipping while bounding extreme gauge glitches).
      3. Exact Schur-complement / Woodbury Block Multivariate Transfer Entropy:
         TE_{i<-j} = sqrt(0.5 * log1p(w_{j->i}^T ([G^{-1}]_{jj})^{-1} w_{j->i} / (Te * sig2_i))),
         pooling dispersed multi-lag advection-diffusion kernels without lag-splitting collinearity,
         weighted by impulse-sign coherence sum(W_{ij}) / sum(|W_{ij}|) in [-1, 1].
      4. Antisymmetric Net Transfer Entropy Flux (TE - TE^T) + skew-oriented lag-0 residual
         precision skeleton Omega = Sigma_E^{-1} to recover sub-6H fast-flow direct edges.
      5. Max-Min 2-hop bottleneck transitive pruning to suppress indirect cascade shortcuts.
    Returns score matrix S[effect, cause].
    """
    T, N = X.shape
    xmin = np.min(X, axis=0, keepdims=True)
    xspan = np.maximum(np.median(X - xmin, axis=0, keepdims=True), np.maximum(np.std(X, axis=0, keepdims=True), 1e-6))
    Xl = np.log1p(np.maximum(X - xmin, 0.0) / xspan)

    dX = np.diff(Xl, axis=0)
    med = np.median(dX, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(dX - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    z = np.arcsinh((dX - med) / (2.0 * mad))
    dX = (z - np.mean(z, axis=0)) / np.maximum(np.std(z, axis=0), 1e-6)
    Td = len(dX)

    F_lags = np.hstack([dX[max_lag - l:Td - l] for l in range(1, max_lag + 1)])
    Y_eff = dX[max_lag:]
    Te = len(Y_eff)
    Gram = F_lags.T @ F_lags + (ridge * float(Te)) * np.eye(F_lags.shape[1], dtype=np.float64)
    G_inv = np.linalg.inv(Gram)
    W_full = G_inv @ (F_lags.T @ Y_eff)
    E_res = Y_eff - F_lags @ W_full
    sig2 = np.maximum(np.mean(E_res * E_res, axis=0), 1e-12)

    # Exact Woodbury Block Transfer Entropy with impulse-sign coherence
    TE = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        idx_j = [l * N + j for l in range(max_lag)]
        G_jj_inv = np.linalg.inv(G_inv[np.ix_(idx_j, idx_j)] + 1e-12 * np.eye(max_lag, dtype=np.float64))
        Wj = W_full[idx_j, :]  # (L, N)
        drss = np.sum(Wj * (G_jj_inv @ Wj), axis=0)
        te_col = np.sqrt(0.5 * np.log1p(np.maximum(drss, 0.0) / (float(Te) * sig2)))
        coh = np.sum(Wj, axis=0) / np.maximum(np.sum(np.abs(Wj), axis=0), 1e-12)
        TE[:, j] = te_col * coh
    np.fill_diagonal(TE, 0.0)

    # Skew-oriented lag-0 residual precision skeleton Omega = Sigma_E^{-1}
    Cov_e = (E_res.T @ E_res) / float(Te) + 0.02 * np.eye(N, dtype=np.float64)
    Prec_e = np.linalg.inv(Cov_e)
    d_p = np.sqrt(np.maximum(np.diag(Prec_e), 1e-12))
    pcorr0 = -Prec_e / np.outer(d_p, d_p)
    np.fill_diagonal(pcorr0, 0.0)
    pcorr_pos = np.maximum(pcorr0, 0.0)

    TE_skew = TE - TE.T
    orient = np.where(TE_skew > 0.0, 1.0, 0.0)
    S = TE + te_skew_w * TE_skew + pcorr_w * pcorr_pos * orient

    # Max-Min 2-hop bottleneck transitive path pruning
    if maxmin_gamma > 0.0 and N >= 3:
        Gpos = np.maximum(S, 0.0)
        np.fill_diagonal(Gpos, 0.0)
        indir = np.zeros((N, N), dtype=np.float64)
        for k in range(N):
            m = np.minimum(Gpos[:, k:k + 1], Gpos[k:k + 1, :])
            m[k, :] = 0.0
            m[:, k] = 0.0
            indir = np.maximum(indir, m)
        np.fill_diagonal(indir, 0.0)
        S = S - maxmin_gamma * indir

    return S


def main():
    parser = argparse.ArgumentParser(description="Invariant Pillar Woodbury Block Transfer Entropy Benchmark on CausalRivers (v4)")
    parser.add_argument("--causalrivers-dir", type=str, required=True, help="Path to cloned CausalRivers/causalrivers repo")
    parser.add_argument("--ts-path", type=str, required=True, help="Path to rivers_ts_*.csv or pre-resampled 6H pickle")
    parser.add_argument("--graph-path", type=str, required=True, help="Path to rivers_*.p")
    parser.add_argument("--out-csv", type=str, default="causalrivers_invariant_pillar_v4_submission.csv")
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.causalrivers_dir))
    from tools.graph_sampling_tools import get_all_subgraphs, select_confounder_samples

    if args.ts_path.endswith(".pkl"):
        df_eg = pd.read_pickle(args.ts_path)
    else:
        df_eg = pd.read_csv(args.ts_path, index_col=0, parse_dates=True).resample("6h").mean()
    G_eg = pickle.load(open(args.graph_path, "rb"))

    conf3_sets = select_confounder_samples(G_eg, 3)
    conf5_sets = select_confounder_samples(G_eg, 5)
    all3 = get_all_subgraphs(G_eg, 3)
    all5 = get_all_subgraphs(G_eg, 5)
    rng = np.random.default_rng(42)
    close3_sets = [list(all3[i]) for i in rng.choice(len(all3), size=min(200, len(all3)), replace=False)]
    close5_sets = [list(all5[i]) for i in rng.choice(len(all5), size=min(200, len(all5)), replace=False)]

    official_sets = {
        "Confounder 3": conf3_sets,
        "Close 3": close3_sets,
        "Close 5": close5_sets,
        "Confounder 5": conf5_sets,
    }

    row = {}
    print(f"{'Official Set':16s} | {'N_graphs':8s} | {'Joint AUROC':11s} | {'Ind AUROC':9s} | {'Scale-Inv':9s} | {'ms/graph':8s}")
    print("-" * 76)
    for name, node_sets in official_sets.items():
        y_all, p_all, ind_aucs = [], [], []
        max_sc = 0.0
        t0 = time.perf_counter()
        n_used = 0
        for nset in node_sets:
            nodes = [n for n in nset if str(n) in df_eg.columns]
            if len(nodes) < len(nset):
                continue
            sg = G_eg.subgraph(nodes)
            sub_df = df_eg[[str(n) for n in nodes]].interpolate(limit=4).dropna()
            if len(sub_df) < 200:
                continue
            X = sub_df.values.astype(np.float64)
            N = len(nodes)
            idx = {n: i for i, n in enumerate(nodes)}
            A = np.zeros((N, N), dtype=np.int64)
            for u, v in sg.edges():
                A[idx[v], idx[u]] = 1
            off = ~np.eye(N, dtype=bool)
            if A[off].sum() == 0 or A[off].sum() == off.sum():
                continue
            y_vec = A[off]
            po = invariant_pillar_operator_causal_v4(X)[off]
            if n_used < 5:
                sc = 10.0 ** rng.uniform(-3.0, 3.0, size=N)
                po_sc = invariant_pillar_operator_causal_v4(X * sc[None, :])[off]
                max_sc = max(max_sc, float(np.max(np.abs(po - po_sc))))
            y_all.append(y_vec)
            p_all.append(po)
            ind_aucs.append(exact_auroc(y_vec, po))
            n_used += 1
        ms_per = (time.perf_counter() - t0) * 1000.0 / max(n_used, 1)
        auc_j = exact_auroc(np.concatenate(y_all), np.concatenate(p_all))
        auc_i = float(np.nanmean(ind_aucs))
        row[name] = auc_j
        print(f"{name:16s} | {n_used:8d} | {auc_j:11.4f} | {auc_i:9.4f} | {max_sc:9.1e} | {ms_per:8.2f}")

    sub_df = pd.DataFrame([row], index=["InvariantPillar-Woodbury-BlockTE-v4"])
    sub_df.to_csv(args.out_csv)
    print(f"\nSaved CausalRivers v4 submission CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
