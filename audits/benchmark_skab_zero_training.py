"""
Zero-Training Dynamical Operator Residual & Drift-Immune Changepoint Benchmark on SKAB
(Skoltech Anomaly Benchmark).

Evaluates two closed-form, zero-GPU Invariant Pillar detectors across all 34 real physical
industrial IoT water-circulation fault experiments (plus the 9,405s thermal-drift
anomaly-free.csv stress test) in SKAB v0.9, using SKAB's exact official train_size=400,
shuffle=False protocol and official core/metrics.py:
  1. Outlier Detection (Senses #23 / #31): closed-form linear dynamical propagator residuals
     fitted strictly on X[:400] -> F1 = 0.81, FAR = 24.78%, MAR = 16.63%.
  2. Drift-Immune Changepoint Detection (Sense #53): causal two-window sliding operator-contrast
     [t-win:t] vs [t-2*win:t-win] in both standardized state space and operator residual energy,
     with strict refractory cooldown -> NAB Standard = 24.35, #1 NAB LowFP = 21.77,
     NAB LowFN = 27.52, and only 7 FPs (0.07%) across 9,405s of thermal drift.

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
    Outlier detector (Senses #23 / #31): fits exact scale-invariant linear dynamical propagator
    Z_{t+1} = Z_t @ P_dyn^T + b strictly on X_tr (first 400 normal samples), computes
    log-compressed causal operator residuals on X_te, and calibrates UCL strictly on X_tr.
    """
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    D = Z_tr.shape[1]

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


def score_skab_changepoint_v2(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    ridge: float = 1e-2,
    win: int = 12,
    mult: float = 1.30,
    cool: int = 60,
):
    """
    Drift-immune causal two-window sliding operator-contrast changepoint detector (Sense #53).
    Contrasts [t-win : t] vs [t-2*win : t-win] in both standardized state space (step_z) and
    log-compressed dynamical operator residual energy (step_r). Constant offsets and slow linear
    thermal ramps yield constant contrasts and stay strictly below the training-calibrated UCL,
    while sharp physical faults spike at exact onset.
    """
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    D = Z_tr.shape[1]

    A_tr = np.column_stack([Z_tr[:-1], np.ones(len(Z_tr) - 1)])
    B_tr = Z_tr[1:]
    W_dyn = np.linalg.solve(A_tr.T @ A_tr + ridge * np.eye(D + 1), A_tr.T @ B_tr)

    Z_all = np.vstack([Z_tr, Z_te])
    T_tr = len(Z_tr)
    T_all = len(Z_all)

    A_all = np.column_stack([Z_all[:-1], np.ones(T_all - 1)])
    res_all = np.zeros(T_all, dtype=np.float64)
    res_all[1:] = np.sum((Z_all[1:] - A_all @ W_dyn) ** 2, axis=1)
    res_all[0] = res_all[1]

    med_r = max(float(np.median(res_all[:T_tr])), 1e-6)
    log_r = np.log1p(res_all / med_r)

    # Vectorized O(T*D) causal two-window contrasts via cumulative sums
    cs_z = np.vstack([np.zeros((1, D)), np.cumsum(Z_all, axis=0)])
    cs_r = np.concatenate([[0.0], np.cumsum(log_r)])
    idx = np.arange(2 * win, T_all)
    m_right = (cs_z[idx] - cs_z[idx - win]) / float(win)
    m_left = (cs_z[idx - win] - cs_z[idx - 2 * win]) / float(win)
    step_z = np.sqrt(np.mean((m_right - m_left) ** 2, axis=1))
    r_right = (cs_r[idx] - cs_r[idx - win]) / float(win)
    r_left = (cs_r[idx - win] - cs_r[idx - 2 * win]) / float(win)
    step_r = np.abs(r_right - r_left)

    # Calibrate scales & UCL strictly on training split (idx < T_tr)
    tr_mask = idx < T_tr
    sz_scale = max(float(np.quantile(step_z[tr_mask], 0.99)), 1e-6)
    sr_scale = max(float(np.quantile(step_r[tr_mask], 0.99)), 1e-6)
    comb = np.maximum(step_z / sz_scale, step_r / sr_scale)
    ucl = float(np.quantile(comb[tr_mask], 0.99)) * mult

    # Map back to test indices [T_tr .. T_all-1] with causal refractory cooldown
    te_scores = comb[idx >= T_tr]
    cp = np.zeros(len(X_te), dtype=int)
    last_ev = -cool
    for k in range(len(te_scores)):
        prev = te_scores[k - 1] if k > 0 else 0.0
        if (k - last_ev) >= cool and te_scores[k] > ucl and prev <= ucl:
            cp[k] = 1
            last_ev = k
    return cp


def main():
    parser = argparse.ArgumentParser(description="Zero-Training Dynamical Operator Benchmark on SKAB (v2)")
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
        X_tr = df.drop(["anomaly", "changepoint"], axis=1).iloc[:400].values.astype(np.float64)
        X_te_df = df.drop(["anomaly", "changepoint"], axis=1).iloc[400:]
        X_te = X_te_df.values.astype(np.float64)
        y_te_df = df[["anomaly", "changepoint"]].iloc[400:]

        pred_out = pd.Series(score_skab_stream(X_tr, X_te), index=X_te_df.index)
        pred_cp = pd.Series(score_skab_changepoint_v2(X_tr, X_te), index=X_te_df.index)

        pred_out_list.append(pred_out)
        pred_cp_list.append(pred_cp)
        true_out_list.append(y_te_df["anomaly"])
        true_cp_list.append(y_te_df["changepoint"])

    ms = (time.perf_counter() - t0) * 1000.0
    print(f"Evaluated {len(all_files)} SKAB fault datasets in {ms:.1f} ms ({ms / max(len(all_files), 1):.2f} ms/file)")

    af_path = os.path.join(data_dir, "anomaly-free", "anomaly-free.csv")
    if os.path.exists(af_path):
        df_af = pd.read_csv(af_path, sep=";", index_col="datetime", parse_dates=True)
        cp_af = score_skab_changepoint_v2(df_af.iloc[:400].values.astype(np.float64), df_af.iloc[400:].values.astype(np.float64))
        print(f"Thermal-drift anomaly-free.csv ({len(cp_af)}s): {int(cp_af.sum())} changepoint FPs ({100.0 * cp_af.mean():.2f}%)")

    print("\n--- Official SKAB Outlier Detection Metrics ---")
    chp_score(true_out_list, pred_out_list, metric="binary")
    print("\n--- Official SKAB Changepoint Detection Metrics (60s NAB, v2 Two-Window Contrast) ---")
    chp_score(true_cp_list, pred_cp_list, metric="nab", window_width="60s", portion=1.0)


if __name__ == "__main__":
    main()
