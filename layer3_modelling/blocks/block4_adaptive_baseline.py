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

    if target_col is not None and target_col in df.columns:
        # Supervised: compute residuals or use probability predictions
        # Simple approach: use the probability of the majority class as baseline
        class_0_count = (df[target_col] == 0).sum()
        class_1_count = (df[target_col] == 1).sum()
        majority_prob = class_0_count / len(df) if class_0_count > class_1_count else class_1_count / len(df)
        anomaly_scores = np.full(len(df), 1.0 - majority_prob)
        # For labeled data, compute z-scores on features
        z_scores = _rolling_zscore(df.iloc[:, 0].astype(float), window=window_size)
        isolation_scores = np.full(len(df), 0.5)
    else:
        # Unsupervised: use rolling stats + IsolationForest blending
        # Use first numeric column for scoring
        feature_data = df[numeric_cols].fillna(0).astype(float)
        
        # Rolling Z-scores
        z_scores = _rolling_zscore(feature_data.iloc[:, 0], window=window_size)
        
        # Rolling IQR deviations
        iqr_dev = _iqr_deviation(feature_data.iloc[:, 0], window=window_size)
        
        # Combine Z and IQR
        combined = (z_scores + iqr_dev) / 2.0
        anomaly_scores = combined.clip(0, 1)
        
        # IsolationForest blending
        if len(df) > 5:
            iso = IsolationForest(
                n_estimators=50, max_samples="auto", random_state=42, contamination="auto"
            )
            iso_scores = iso.fit_predict(feature_data)
            iso_decision = iso.decision_function(feature_data)
            # Normalize IsolationForest scores to [0, 1]
            iso_min, iso_max = iso_scores.min(), iso_scores.max()
            if iso_max - iso_min > 0:
                iso_norm = (iso - iso_min) / (iso_max - iso_min)
            else:
                iso_norm = np.full(len(df), 0.5)
            # Blend: 70% rolling, 30% isolation
            anomaly_scores = 0.7 * anomaly_scores + 0.3 * iso_norm
            anomaly_scores = anomaly_scores.clip(0, 1)
        else:
            iso_norm = np.full(len(df), 0.5)

    # Build result dataframe aligned with input
    result = {
        "anomaly_scores": anomaly_scores,
        "z_scores": _rolling_zscore(df[numeric_cols[0]] if numeric_cols else df.iloc[:, 0], window=window_size).tolist()
        if target_col is None or target_col not in df.columns
        else _rolling_zscore(df.iloc[:, 0], window=window_size).tolist(),
        "iqr_deviations": _iqr_deviation(df[numeric_cols[0]] if numeric_cols else df.iloc[:, 0], window=window_size).tolist()
        if target_col is None or target_col not in df.columns
        else _iqr_deviation(df.iloc[:, 0], window=window_size).tolist(),
        "isolation_scores": iso_norm.tolist() if target_col is None or target_col not in df.columns else [0.5] * len(df),
        "method": "adaptive_baseline",
        "score_column": score_column,
        "window_size": window_size,
    }

    return result