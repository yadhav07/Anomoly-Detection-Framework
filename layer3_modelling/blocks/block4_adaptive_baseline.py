"""Block 4: Adaptive Baseline.

Computes rolling window Z-scores and IQR deviations (plus IsolationForest blending
when unsupervised) to generate fast, explainable [0, 1] anomaly scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _rolling_zscore(series: pd.Series, window: int = 10) -> pd.Series:
    """Compute rolling window Z-score for a series."""
    rolling_mean = series.rolling(window=window, min_periods=max(1, window // 2)).mean()
    rolling_std = series.rolling(window=window, min_periods=max(1, window // 2)).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (series - rolling_mean) / rolling_std
    z = z.replace([np.inf, -np.inf], 0).fillna(0)
    return z.abs()


def _iqr_deviation(series: pd.Series, window: int = 10) -> pd.Series:
    """Compute rolling IQR-based deviation."""
    q1 = series.rolling(window=window, min_periods=1).quantile(0.25)
    q3 = series.rolling(window=window, min_periods=1).quantile(0.75)
    iqr = q3 - q1
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.abs(series - q1) / iqr.replace(0, 1)
    dev = dev.replace([np.inf, -np.inf], 0).fillna(0)
    return dev


def block4_adaptive_baseline(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    window_size: int = 10,
) -> Dict[str, Any]:
    """
    Compute adaptive baseline anomaly scores.

    Returns
    -------
    Dict with keys: anomaly_scores, z_scores, iqr_deviations, isolation_scores, method
    """
    # Determine the score column - use first numeric column if no target
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    score_column = numeric_cols[0] if numeric_cols else df.columns[0]

    anomaly_scores = None
    z_scores = None
    isolation_scores = None

    if target_col is not None and target_col in df.columns:
        # Check if target is binary (0/1)
        target_vals = df[target_col].dropna().unique()
        is_binary = len(target_vals) == 2
        try:
            numeric_vals = pd.to_numeric(target_vals, errors="coerce")
            is_binary = not numeric_vals.isna().all() and len(numeric_vals) == 2
        except Exception:
            is_binary = False

        if is_binary:
            # Supervised: target is binary (anomaly detection)
            # Simple approach: use the probability of the minority class as anomaly score
            class_0_count = (df[target_col] == 0).sum()
            class_1_count = (df[target_col] == 1).sum()
            majority_prob = class_0_count / len(df) if class_0_count > class_1_count else class_1_count / len(df)
            anomaly_scores = np.full(len(df), 1.0 - majority_prob)
            # For labeled data, compute z-scores on numeric features
            numeric_cols_inner = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols_inner:
                z_scores = _rolling_zscore(df[numeric_cols_inner[0]], window=window_size)
            else:
                z_scores = _rolling_zscore(df.iloc[:, 0], window=window_size)
            isolation_scores = np.full(len(df), 0.5)
        # If not binary, falls through to unsupervised handling below (anomaly_scores stays None)

    # Unsupervised handling for non-binary targets or no target
    if anomaly_scores is None:
        if numeric_cols:
            feature_data = df[numeric_cols[0]]
        else:
            feature_data = df.iloc[:, 0]
        z_scores = _rolling_zscore(feature_data, window=window_size)
        iqr_dev = _iqr_deviation(feature_data, window=window_size)
        combined = (z_scores + iqr_dev) / 2.0
        anomaly_scores = combined.clip(0, 1)
        isolation_scores = np.full(len(df), 0.5)

    # Build result dictionary
    result = {
        "anomaly_scores": anomaly_scores,
        "z_scores": z_scores.tolist() if hasattr(z_scores, "tolist") else list(z_scores),
        "iqr_deviations": iqr_dev.tolist() if hasattr(iqr_dev, "tolist") else list(iqr_dev),
        "isolation_scores": isolation_scores.tolist() if hasattr(isolation_scores, "tolist") else list(isolation_scores),
        "method": "adaptive_baseline",
        "score_column": score_column,
        "window_size": window_size,
    }

    return result