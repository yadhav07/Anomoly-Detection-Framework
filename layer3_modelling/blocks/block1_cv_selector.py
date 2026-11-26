"""Block 1: Blind 20% holdout + Dynamic CV Strategy Selector."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    TimeSeriesSplit,
    GroupKFold,
    StratifiedKFold,
    KFold,
)

TARGET_TYPE = {"binary", "multiclass", "regression", "unsupervised"}


def _detect_task_type(y: Optional[pd.Series]) -> str:
    """Detect whether task is unsupervised, binary, multiclass, or regression."""
    if y is None:
        return "unsupervised"
    unique = np.unique(y)
    n_classes = len(unique)
    if n_classes <= 1:
        return "unsupervised"
    if n_classes == 2:
        # Check if it's truly binary classification vs imbalanced
        _, counts = np.unique(y, return_counts=True)
        min_c, max_c = counts.min(), counts.max()
        if max_c / min_c > 20 and min_c < 100:
            return "imbalanced_binary"
        return "binary"
    if n_classes > 2 and n_classes <= 20:
        return "multiclass"
    return "regression"


def block1_cv_selector(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Isolate a blind 20% holdout dataset upfront to prevent data leakage.

    Dynamically select CV strategy on the 80% training split:
    - TimeSeriesSplit if a timestamp column is detected (via presence of timestamp_col arg)
    - GroupKFold if a group/device ID column is provided
    - StratifiedKFold if supervised (flagging imbalanced data when anomaly ratio < 5%)
    - KFold for unsupervised data

    Returns
    -------
    train_df : pd.DataFrame
        80% training split.
    holdout_df : pd.DataFrame
        20% blind holdout split.
    cv_strategy : str
        Selected cross-validation strategy name.
    """
    # --- Isolate 20% holdout (manual stratified sampling for pandas < 3.1) ---
    holdout_size = max(1, int(0.2 * len(df)))
    if target_col and target_col in df.columns:
        # Manual stratified split
        classes = df[target_col].unique()
        train_idx = []
        holdout_idx = []
        for cls in classes:
            cls_indices = df[df[target_col] == cls].index.tolist()
            n_holdout = max(1, int(0.2 * len(cls_indices)))
            n_holdout = min(n_holdout, len(cls_indices))
            holdout_sample = np.random.choice(cls_indices, size=n_holdout, replace=False)
            holdout_idx.extend(holdout_sample)
            train_sample = [i for i in cls_indices if i not in holdout_sample]
            train_idx.extend(train_sample)
    else:
        # Simple random split
        train_sample = df.sample(n=len(df) - holdout_size, random_state=42).index.tolist()
        holdout_sample = df.sample(n=holdout_size, random_state=42).index.tolist()
        train_idx = train_sample
        holdout_idx = holdout_sample

    train_df = df.loc[train_idx].reset_index(drop=True)
    holdout_df = df.loc[holdout_idx].reset_index(drop=True)

    # --- Dynamic CV Strategy Selection ---
    if group_col is not None and group_col in train_df.columns:
        cv_strategy = "GroupKFold"
    elif target_col is not None and target_col in train_df.columns:
        y = train_df[target_col]
        task_type = _detect_task_type(y)
        if task_type == "imbalanced_binary":
            cv_strategy = "StratifiedKFold"
        elif task_type == "binary":
            # Check anomaly ratio
            anomaly_ratio = y.sum() / len(y) if hasattr(y, "sum") else 0
            if anomaly_ratio < 0.05:
                cv_strategy = "StratifiedKFold"
            else:
                cv_strategy = "KFold"
        else:
            cv_strategy = "KFold"
    elif timestamp_col is not None and timestamp_col in train_df.columns:
        cv_strategy = "TimeSeriesSplit"
    else:
        cv_strategy = "KFold"

    return train_df, holdout_df, cv_strategy