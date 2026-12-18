"""Block 4: Adaptive Baseline.

Computes multi-feature rolling window Z-scores, IQR deviations, and IsolationForest
outlier scores normalized cleanly into [0, 1] anomaly probabilities.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _rolling_zscore(series: pd.Series, window: int = 10) -> pd.Series:
    """Compute rolling window absolute Z-score for a numeric series."""
    rolling_mean = series.rolling(window=window, min_periods=max(1, window // 2)).mean()
    rolling_std = series.rolling(window=window, min_periods=max(1, window // 2)).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (series - rolling_mean) / rolling_std.replace(0, np.nan)
    return z.replace([np.inf, -np.inf], 0).fillna(0).abs()


def _iqr_deviation(series: pd.Series, window: int = 10) -> pd.Series:
    """Compute rolling IQR-based deviation from median."""
    med = series.rolling(window=window, min_periods=1).median()
    q1 = series.rolling(window=window, min_periods=1).quantile(0.25)
    q3 = series.rolling(window=window, min_periods=1).quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.abs(series - med) / iqr
    return dev.replace([np.inf, -np.inf], 0).fillna(0)


def _select_signal_columns(
    df: pd.DataFrame,
    target_col: Optional[str],
    timestamp_col: Optional[str],
) -> list[str]:
    """Select meaningful numeric columns, excluding target, timestamps, and row IDs."""
    excluded = {target_col, timestamp_col, "id", "row_id", "_agent_unlabeled_target"}
    cols: list[str] = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in excluded or str(col).lower().endswith("_id"):
            continue
        if df[col].nunique(dropna=True) > 1:
            cols.append(col)
    if not cols:
        cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in {target_col, timestamp_col}
        ]
    return cols


def block4_adaptive_baseline(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    window_size: int = 10,
) -> Dict[str, Any]:
    """
    Compute multi-feature adaptive baseline anomaly scores in [0, 1].

    Returns
    -------
    Dict with keys: anomaly_scores, z_scores, iqr_deviations, isolation_scores,
    feature_importance, method, score_column, window_size
    """
    n_rows = len(df)
    if n_rows == 0:
        return {
            "anomaly_scores": np.array([]),
            "z_scores": [],
            "iqr_deviations": [],
            "isolation_scores": [],
            "feature_importance": {},
            "method": "adaptive_baseline",
            "score_column": None,
            "window_size": window_size,
        }

    signal_cols = _select_signal_columns(df, target_col, timestamp_col)
    if not signal_cols:
        zeros = np.zeros(n_rows, dtype=float)
        return {
            "anomaly_scores": zeros,
            "z_scores": zeros.tolist(),
            "iqr_deviations": zeros.tolist(),
            "isolation_scores": zeros.tolist(),
            "feature_importance": {},
            "method": "adaptive_baseline",
            "score_column": None,
            "window_size": window_size,
        }

    work = df[signal_cols].replace([np.inf, -np.inf], np.nan)
    work = work.fillna(work.median(numeric_only=True)).fillna(0.0)

    # Multi-feature rolling Z-score and IQR deviation (take RMS/mean across features)
    z_matrix = pd.DataFrame({c: _rolling_zscore(work[c], window=window_size) for c in signal_cols})
    iqr_matrix = pd.DataFrame({c: _iqr_deviation(work[c], window=window_size) for c in signal_cols})

    z_agg = z_matrix.max(axis=1).to_numpy(dtype=float)
    iqr_agg = iqr_matrix.max(axis=1).to_numpy(dtype=float)

    # Squash raw positive deviations smoothly into [0, 1]
    z_prob = 1.0 - np.exp(-0.25 * np.clip(z_agg, 0.0, 20.0))
    iqr_prob = 1.0 - np.exp(-0.25 * np.clip(iqr_agg, 0.0, 20.0))

    # IsolationForest multi-feature anomaly score normalized to [0, 1]
    if n_rows >= 10:
        iso = IsolationForest(n_estimators=100, contamination="auto", random_state=42, n_jobs=-1)
        fit_work = work.sample(n=50_000, random_state=42) if n_rows > 50_000 else work
        iso.fit(fit_work.to_numpy(dtype=float))
        raw_df = -iso.decision_function(work.to_numpy(dtype=float))
        span = float(raw_df.max() - raw_df.min())
        if span > 1e-12:
            iso_prob = np.clip((raw_df - raw_df.min()) / span, 0.0, 1.0)
        else:
            iso_prob = np.full(n_rows, 0.25, dtype=float)
    else:
        iso_prob = 0.5 * (z_prob + iqr_prob)

    anomaly_scores = np.clip(0.35 * z_prob + 0.25 * iqr_prob + 0.40 * iso_prob, 0.0, 1.0)

    # Feature importance estimated from per-feature tail Z-score energy
    raw_imp = {c: float(z_matrix[c].quantile(0.95) + 1e-6) for c in signal_cols}
    imp_sum = sum(raw_imp.values()) or 1.0
    feat_imp = {
        k: round(v / imp_sum, 4)
        for k, v in sorted(raw_imp.items(), key=lambda item: item[1], reverse=True)
    }

    return {
        "anomaly_scores": anomaly_scores,
        "z_scores": z_agg.tolist(),
        "iqr_deviations": iqr_agg.tolist(),
        "isolation_scores": iso_prob.tolist(),
        "feature_importance": feat_imp,
        "method": "adaptive_baseline",
        "score_column": signal_cols[0],
        "window_size": window_size,
    }
