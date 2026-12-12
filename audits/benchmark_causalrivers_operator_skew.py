"""
Zero-Training Invariant Pillar VIF-Partialed Skew-Flux & Lag-0 Precision Benchmark on
CausalRivers (ICLR 2025, v3).

Evaluates closed-form Scale-Invariant Log-Rating-Curve + Exact Sample-Size-Invariant
Partial Correlation (t / sqrt(Te)) + Skew-Oriented Lag-0 Residual Precision Skeleton
(Omega = Sigma_E^{-1}, Invariant Pillar Senses #27, #52, #54 v3) on real German river
discharge networks (East Germany 666 gauges & unseen Bavaria 494 gauges, 6H resolution),
strictly in the Data-Only Track (strictly invariant under arbitrary per-station positive
rescaling X_i -> c_i * X_i; zero river-size shortcut, zero elevation metadata, zero GPU
training, zero cross-region tuning).

Repository: https://github.com/hugstr33s-art/turbulence-cascade-invariants
"""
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


def invariant_pillar_operator_causal_v3(
    X: np.ndarray,
    max_lag: int = 6,
    ridge: float = 0.05,
    skew_w: float = 0.60,
    pcorr_w: float = 0.50,
) -> np.ndarray:
    """
    Strictly scale-invariant (Data-Only Track) causal graph estimator (v3, Sense #54):
      1. Scale-invariant log-rating-curve transform: log1p((X - min(X)) / scale(X))
         (exact invariance under X_i -> c_i * X_i for arbitrary c_i > 0, linearizing
         hydrological flood-peak power laws Q ~ h^alpha without using river magnitude).
      2. 5-MAD Winsorized first-difference innovations (Sense #27).
      3. Multivariate multi-lag Ridge-VAR + exact sample-size-invariant partial correlation
         r_ij(l) = t_ij(l) / sqrt(Te), eliminating joint-AUROC distortion across variable-length
         subgraphs while retaining VIF confounder-fork suppression.
      4. Partialed skew-antisymmetric lag flux (r_l - r_l^T) / l to cancel symmetric basin-wide
         rainfall confounding and orient the upstream -> downstream arrow.
      5. Skew-oriented lag-0 residual precision skeleton Omega = Sigma_E^{-1} (partial correlation
         of contemporaneous VAR residuals) to recover sub-6H fast-flow direct edges oriented by
         the lag-flux sign.
    Returns score matrix S[effect, cause].
    """
    T, N = X.shape
    xmin = np.min(X, axis=0, keepdims=True)
    xspan = np.maximum(np.median(X - xmin, axis=0, keepdims=True), np.maximum(np.std(X, axis=0, keepdims=True), 1e-6))
    Xl = np.log1p(np.maximum(X - xmin, 0.0) / xspan)

    dX = np.diff(Xl, axis=0)
    med = np.median(dX, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(dX - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    dX = np.clip((dX - med) / mad, -5.0, 5.0)
    dX = (dX - np.mean(dX, axis=0)) / np.maximum(np.std(dX, axis=0), 1e-6)
    Td = len(dX)

    F_lags = np.hstack([dX[max_lag - l:Td - l] for l in range(1, max_lag + 1)])
    Y_eff = dX[max_lag:]
    Te = len(Y_eff)
    Gram = F_lags.T @ F_lags + (ridge * float(Te)) * np.eye(F_lags.shape[1], dtype=np.float64)
    G_inv = np.linalg.inv(Gram)
    W_full = G_inv @ (F_lags.T @ Y_eff)
    E_res = Y_eff - F_lags @ W_full
    sig2 = np.maximum(np.mean(E_res * E_res, axis=0), 1e-12)
    diag_g = np.maximum(np.diag(G_inv), 1e-12)
    se = np.sqrt(np.outer(diag_g, sig2))
    # Exact sample-size-invariant partial-correlation matrix M_ec[lag, effect, cause]
    M_ec = np.swapaxes((W_full / np.maximum(se, 1e-12)).reshape(max_lag, N, N), 1, 2) / np.sqrt(float(Te))

    S_max = np.max(M_ec, axis=0)
    w_lags = (1.0 / np.arange(1, max_lag + 1, dtype=np.float64))[:, None, None]
    S_pskew = np.sum((M_ec - np.swapaxes(M_ec, 1, 2)) * w_lags, axis=0)

    # Skew-oriented lag-0 residual precision skeleton Omega = Sigma_E^{-1}
    Cov_e = (E_res.T @ E_res) / float(Te) + 0.02 * np.eye(N, dtype=np.float64)
    Prec_e = np.linalg.inv(Cov_e)
    d_p = np.sqrt(np.maximum(np.diag(Prec_e), 1e-12))
    pcorr0 = -Prec_e / np.outer(d_p, d_p)
    np.fill_diagonal(pcorr0, 0.0)
    pcorr_pos = np.maximum(pcorr0, 0.0)
    orient = np.where(S_pskew > 0.0, 1.0, 0.0)

    return S_max + skew_w * S_pskew + pcorr_w * pcorr_pos * orient


def main():
    parser = argparse.ArgumentParser(description="Invariant Pillar VIF-Partialed Skew-Flux + Lag-0 Precision Benchmark on CausalRivers (v3)")
    parser.add_argument("--causalrivers-dir", type=str, required=True, help="Path to cloned CausalRivers/causalrivers repo")
    parser.add_argument("--ts-path", type=str, required=True, help="Path to rivers_ts_*.csv or pre-resampled 6H pickle")
    parser.add_argument("--graph-path", type=str, required=True, help="Path to rivers_*.p")
    parser.add_argument("--out-csv", type=str, default="causalrivers_invariant_pillar_v3_submission.csv")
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
            po = invariant_pillar_operator_causal_v3(X)[off]
            if n_used < 5:
                sc = 10.0 ** rng.uniform(-3.0, 3.0, size=N)
                po_sc = invariant_pillar_operator_causal_v3(X * sc[None, :])[off]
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

    sub_df = pd.DataFrame([row], index=["InvariantPillar-TStat-Skew-Precision-v3"])
    sub_df.to_csv(args.out_csv)
    print(f"\nSaved CausalRivers v3 submission CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
