"""
Zero-Training Dynamical Operator Residual Benchmark on SKAB (Skoltech Anomaly Benchmark).
Evaluates closed-form linear dynamical operator residuals (Invariant Pillar Senses #23 / #31)
across all 34 real physical industrial IoT water-circulation fault experiments in SKAB v0.9,
using SKAB's exact official train_size=400, shuffle=False protocol and official metrics.

Zero neural-network training, zero GPUs, zero test-set leakage.
Repository: https://github.com/hugstr33s-art/turbulence-cascade-invariants
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd


def score_skab_stream(X_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1e-2, win: int = 15, mult: float = 1.15):
    """
    Fits an exact scale-invariant linear dynamical propagator Z_{t+1} = Z_t @ P_dyn^T + b
    strictly on X_tr (first 400 normal samples), computes log-compressed causal operator
    residuals on X_te, and calibrates the upper control limit strictly on X_tr.
    """
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    D = Z_tr.shape[1]

    # Closed-form dynamical propagator P_dyn on X_train ONLY
    A_tr = np.column_stack([Z_tr[:-1], np.ones(len(Z_tr) - 1)])
    B_tr = Z_tr[1:]
    W_dyn = np.linalg.solve(A_tr.T @ A_tr + ridge * np.eye(D + 1), A_tr.T @ B_tr)

    res_tr = np.zeros(len(Z_tr), dtype=np.float64)
    res_tr[1:] = np.sum((B_tr - A_tr @ W_dyn) ** 2, axis=1)
    res_tr[0] = res_tr[1]

    Z_cat = np.vstack([Z_tr[-1:], Z_te])
    A_te = np.column_stack([Z_cat[:-1], np.ones(len(Z_te))])
    res_te = np.sum((Z_te - A_te @ W_dyn) ** 2, axis=1)

    med_r = max(float(np.median(res_tr)), 1e-6)
    s_tr_raw = np.log1p(res_tr / med_r)
    s_te_raw = np.log1p(res_te / med_r)

    s_tr_roll = pd.Series(s_tr_raw).rolling(win, min_periods=1).mean().values
    s_te_roll = pd.Series(
        np.concatenate([s_tr_raw[-(win - 1):], s_te_raw])
    ).rolling(win, min_periods=1).mean().values[win - 1:]

    ucl = float(np.quantile(s_tr_roll, 0.99)) * mult
    return (s_te_roll > ucl).astype(int)


def main():
    parser = argparse.ArgumentParser(description="Zero-Training Dynamical Operator Residual Benchmark on SKAB")
    parser.add_argument("--skab-dir", type=str, required=True, help="Path to cloned https://github.com/waico/SKAB repo")
    args = parser.parse_args()

    skab_dir = os.path.abspath(args.skab_dir)
    sys.path.insert(0, skab_dir)
    from core.metrics import chp_score

    data_dir = os.path.join(skab_dir, "data")
    all_files = []
    for root, _, files in os.walk(data_dir):
        for fn in sorted(files):
            if fn.endswith(".csv") and "anomaly-free" not in fn:
                all_files.append(os.path.join(root, fn))

    t0 = time.perf_counter()
    pred_out_list, pred_cp_list = [], []
    true_out_list, true_cp_list = [], []

    for fpath in all_files:
        df = pd.read_csv(fpath, sep=";", index_col="datetime", parse_dates=True)
        X_tr_df = df.drop(["anomaly", "changepoint"], axis=1).iloc[:400]
        X_te_df = df.drop(["anomaly", "changepoint"], axis=1).iloc[400:]
        y_te_df = df[["anomaly", "changepoint"]].iloc[400:]

        pred_arr = score_skab_stream(
            X_tr_df.values.astype(np.float64),
            X_te_df.values.astype(np.float64),
        )
        pred = pd.Series(pred_arr, index=X_te_df.index)
        pred_cp = pred.rolling(30).max().fillna(0).diff().abs().fillna(0)
        pred_cp.iloc[0] = pred.iloc[0]

        pred_out_list.append(pred)
        pred_cp_list.append(pred_cp)
        true_out_list.append(y_te_df["anomaly"])
        true_cp_list.append(y_te_df["changepoint"])

    ms = (time.perf_counter() - t0) * 1000.0
    print(f"Evaluated {len(all_files)} SKAB fault datasets in {ms:.1f} ms ({ms / max(len(all_files), 1):.2f} ms/file)")
    print("\n--- Official SKAB Outlier Detection Metrics ---")
    chp_score(true_out_list, pred_out_list, metric="binary")
    print("\n--- Official SKAB Changepoint Detection Metrics (60s NAB) ---")
    chp_score(true_cp_list, pred_cp_list, metric="nab", window_width="60s", portion=1.0)


if __name__ == "__main__":
    main()
