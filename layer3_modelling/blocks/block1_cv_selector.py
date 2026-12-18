"""Block 1: Blind 20% holdout + Dynamic CV Strategy Selector."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

TARGET_TYPE = {"binary", "multiclass", "regression", "unsupervised"}


def _detect_task_type(y: Optional[pd.Series]) -> str:
    """Detect whether task is unsupervised, binary, imbalanced_binary, multiclass, or regression."""
    if y is None or len(y) == 0:
        return "unsupervised"
    non_null = y.dropna()
    if len(non_null) == 0:
        return "unsupervised"
    if not pd.api.types.is_numeric_dtype(non_null) and not pd.api.types.is_bool_dtype(non_null):
        cleaned = non_null.astype(str).str.strip().str.lower()
        cleaned = cleaned[cleaned != ""]
        n_classes = int(cleaned.nunique())
        val_series = cleaned
    else:
        n_classes = int(non_null.nunique())
        val_series = non_null.astype(str)

    if n_classes <= 1:
        return "unsupervised"
    if n_classes == 2:
        _, counts = np.unique(val_series, return_counts=True)
        min_c, max_c = counts.min(), counts.max()
        if min_c > 0 and max_c / min_c > 20:
            return "imbalanced_binary"
        return "binary"

    # Numeric target checks: non-integer floats are always regression even with few samples
    if pd.api.types.is_numeric_dtype(non_null) and not pd.api.types.is_bool_dtype(non_null):
        vals = pd.to_numeric(non_null, errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) > 0 and pd.api.types.is_float_dtype(non_null):
            if not np.allclose(vals, np.round(vals)):
                return "regression"
        if n_classes <= 15:
            return "multiclass"
        return "regression"

    if 2 < n_classes <= 30:
        return "multiclass"
    return "unsupervised"


def block1_cv_selector(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    group_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Isolate a blind 20% holdout dataset upfront to prevent data leakage.

    Dynamically select CV strategy on the 80% training split:
    - TimeSeriesSplit if a timestamp column is detected (chronological split)
    - GroupKFold if a group/device ID column is provided
    - StratifiedKFold if supervised (flagging imbalanced data when anomaly ratio < 5%)
    - KFold for unsupervised data
    """
    rng = np.random.default_rng(42)
    n_rows = len(df)
    holdout_size = max(1, min(n_rows - 1, int(0.2 * n_rows))) if n_rows > 1 else 0

    if n_rows <= 2:
        train_df = df.copy().reset_index(drop=True)
        holdout_df = df.copy().reset_index(drop=True)
    elif timestamp_col is not None and timestamp_col in df.columns:
        # Chronological 80/20 split to prevent future leakage (type-safe sort key)
        ts_raw = df[timestamp_col]
        if pd.api.types.is_datetime64_any_dtype(ts_raw) or pd.api.types.is_numeric_dtype(ts_raw):
            sort_key = ts_raw
        else:
            parsed_dt = pd.to_datetime(ts_raw, errors="coerce", format="mixed")
            sort_key = parsed_dt if float(parsed_dt.notna().mean()) >= 0.5 else ts_raw.astype(str)
        order_idx = sort_key.argsort(kind="mergesort")
        sorted_df = df.iloc[order_idx]
        split_at = max(1, n_rows - holdout_size)
        train_df = sorted_df.iloc[:split_at].reset_index(drop=True)
        holdout_df = sorted_df.iloc[split_at:].reset_index(drop=True)
    elif target_col and target_col in df.columns and df[target_col].nunique(dropna=True) >= 2:
        # Deterministic stratified split (strictly disjoint)
        train_idx: list[Any] = []
        holdout_idx: list[Any] = []
        for cls in df[target_col].dropna().unique():
            cls_indices = df.index[df[target_col] == cls].tolist()
            if len(cls_indices) <= 1:
                train_idx.extend(cls_indices)
                continue
            n_h = max(1, min(len(cls_indices) - 1, int(round(0.2 * len(cls_indices)))))
            chosen = set(rng.choice(cls_indices, size=n_h, replace=False).tolist())
            holdout_idx.extend(chosen)
            train_idx.extend([i for i in cls_indices if i not in chosen])

        # Include any NaN-target rows in train
        na_idx = df.index[df[target_col].isna()].tolist()
        train_idx.extend(na_idx)

        train_df = df.loc[train_idx].reset_index(drop=True)
        holdout_df = df.loc[holdout_idx].reset_index(drop=True) if holdout_idx else df.iloc[-holdout_size:].reset_index(drop=True)
    else:
        # Strictly disjoint random split for unsupervised data
        holdout_df_raw = df.sample(n=holdout_size, random_state=42)
        train_df = df.drop(index=holdout_df_raw.index).reset_index(drop=True)
        holdout_df = holdout_df_raw.reset_index(drop=True)

    # --- Dynamic CV Strategy Selection ---
    if timestamp_col is not None and timestamp_col in train_df.columns:
        cv_strategy = "TimeSeriesSplit"
    elif group_col is not None and group_col in train_df.columns:
        cv_strategy = "GroupKFold"
    elif target_col is not None and target_col in train_df.columns:
        y = train_df[target_col].dropna()
        task_type = _detect_task_type(y)
        if task_type in ("imbalanced_binary", "binary", "multiclass"):
            cv_strategy = "StratifiedKFold"
        else:
            cv_strategy = "KFold"
    else:
        cv_strategy = "KFold"

    return train_df, holdout_df, cv_strategy
