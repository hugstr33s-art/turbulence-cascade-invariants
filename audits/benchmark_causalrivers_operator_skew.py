"""
Zero-Training Invariant Pillar Operator + Skew-Flux Benchmark on CausalRivers (ICLR 2025).
Evaluates closed-form multi-lag partialed positive operator coupling + exact skew-antisymmetric
flux circulation (Invariant Pillar Senses #23, #27, #44, #52) on real East German river
discharge networks (666 hydrological stations, 6H resolution, 5 years), strictly in the
Data-Only Track (every station standardized to zero mean and unit variance; zero river-size
shortcut, zero elevation metadata, zero GPU training).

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


def invariant_pillar_operator_causal(X: np.ndarray, max_lag: int = 6, ridge: float = 0.1) -> np.ndarray:
    """
    Strictly scale-invariant (Data-Only Track) causal graph estimator:
      1. Per-station standardization & 5-MAD Winsorized first-difference innovations (Sense #27).
      2. Positive multi-lag partialed Ridge-VAR operator weights (Senses #23 & #44) to suppress
         indirect multi-hop paths across heterogeneous travel lags 1..max_lag.
      3. Exact skew-antisymmetric lag flux C_l - C_l^T (Sense #52) to algebraically cancel
         symmetric basin-wide rainfall confounding and orient the upstream -> downstream arrow.
    Returns score matrix S[effect, cause].
    """
    T, N = X.shape
    Xs = (X - np.mean(X, axis=0)) / np.maximum(np.std(X, axis=0), 1e-6)
    dX = np.diff(Xs, axis=0)
    med = np.median(dX, axis=0, keepdims=True)
    mad = np.maximum(np.median(np.abs(dX - med), axis=0, keepdims=True) * 1.4826, 1e-6)
    dX = np.clip((dX - med) / mad, -5.0, 5.0)
    dX = (dX - np.mean(dX, axis=0)) / np.maximum(np.std(dX, axis=0), 1e-6)
    Td = len(dX)

    F_lags = np.hstack([dX[max_lag - l:Td - l] for l in range(1, max_lag + 1)])
    Y_eff = dX[max_lag:]
    W_full = np.linalg.solve(
        F_lags.T @ F_lags + ridge * len(Y_eff) * np.eye(F_lags.shape[1]),
        F_lags.T @ Y_eff,
    )
    W_3d = W_full.reshape(max_lag, N, N)
    S_var_pos = np.sum(np.maximum(W_3d, 0.0), axis=0).T

    S_skew = np.zeros((N, N), dtype=np.float64)
    for l in range(1, max_lag + 1):
        C_l = (dX[l:].T @ dX[:-l]) / float(Td - l)
        S_skew += (C_l - C_l.T) / float(l)

    return S_var_pos + 0.35 * S_skew


def main():
    parser = argparse.ArgumentParser(description="Invariant Pillar Operator-Skew Benchmark on CausalRivers")
    parser.add_argument("--causalrivers-dir", type=str, required=True, help="Path to cloned CausalRivers/causalrivers repo")
    parser.add_argument("--ts-path", type=str, required=True, help="Path to rivers_ts_east_germany.csv or pre-resampled 6H pickle")
    parser.add_argument("--graph-path", type=str, required=True, help="Path to rivers_east_germany.p")
    parser.add_argument("--out-csv", type=str, default="causalrivers_invariant_pillar_submission.csv")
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
            po = invariant_pillar_operator_causal(X)[off]
            if n_used < 5:
                sc = 10.0 ** rng.uniform(-3.0, 3.0, size=N)
                po_sc = invariant_pillar_operator_causal(X * sc[None, :])[off]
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

    sub_df = pd.DataFrame([row], index=["InvariantPillar-OP-Skew"])
    sub_df.to_csv(args.out_csv)
    print(f"\nSaved CausalRivers submission CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
