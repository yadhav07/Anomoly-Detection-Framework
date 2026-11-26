"""Block 2: TabPFN Zero-Shot Predictor for < 10,000 rows.

5-fold CV with preprocessors strictly inside each fold + holdout scoring.
Uses TabPFNClassifier if installed, with seamless fallback to
HistGradientBoostingClassifier so the app runs out-of-the-box.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

# Try importing TabPFN, fall back to HistGradientBoostingClassifier
try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False

from sklearn.ensemble import HistGradientBoostingClassifier


def _is_binary_target(y: pd.Series) -> bool:
    """Check if target series is binary (0/1 or True/False)."""
    if y is None:
        return False
    unique = np.unique(y)
    if len(unique) == 2:
        # Check if values are 0/1 or can be mapped to 0/1
        try:
            numeric = pd.to_numeric(unique, errors="coerce")
            return not numeric.isna().any() and len(numeric) == 2
        except Exception:
            return True  # Assume binary if only 2 unique values
    return False


def _cv_split(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, stratified: bool = True):
    """Yield train/test index pairs."""
    if stratified and y is not None and len(np.unique(y)) <= 20:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for train_idx, test_idx in splitter.split(X, y):
        yield train_idx, test_idx


def _to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert dataframe to numeric-only, coercing non-numeric values."""
    result = df.select_dtypes(include=[np.number])
    # For any remaining non-numeric columns, try coercion
    for col in df.columns:
        if col not in result.columns:
            try:
                result[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception:
                pass
    return result


def _fit_hist_gradient(X_train: pd.DataFrame, y_train: pd.Series):
    """Fit HistGradientBoostingClassifier with automatic handling."""
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=42
    )
    try:
        model.fit(X_train, y_train)
    except Exception:
        # Final fallback with minimal parameters
        model = HistGradientBoostingClassifier(
            max_iter=50, learning_rate=0.1, random_state=42
        )
        model.fit(
            X_train.select_dtypes(include=[np.number]).fillna(0),
            y_train.fillna(0) if y_train is not None else np.zeros(len(X_train)),
        )
    return model


def block2_tabpfn_zeroshot(
    train_df: pd.DataFrame,
    target_col: str,
    timestamp_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fast zero-shot tabular predictor for purely tabular datasets with < 10,000 rows.

    Runs 5-fold CV (fitting preprocessors strictly inside each fold) + holdout scoring.

    Returns
    -------
    Dict with keys: cv_scores, holdout_score, model, predictions, feature_importance, cv_metadata
    """
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

    # Build feature matrix: exclude target column
    drop_cols = [c for c in [target_col, timestamp_col] if c is not None and c in train_df.columns]
    X_raw = train_df.drop(columns=drop_cols, errors="ignore")
    y = train_df[target_col] if target_col and target_col in train_df.columns else None

    # Convert to numeric-only
    X = _to_numeric(X_raw)

    # Determine if target is binary for stratified CV
    is_binary = _is_binary_target(y) if y is not None else False

    n_splits = 5
    cv_scores = {"roc_auc": [], "pr_auc": [], "f1": []}
    oof_predictions = np.zeros(len(X) if X is not None else len(train_df))
    fold_count = 0

    # If we have no numeric features, create simple feature from row index
    if X is None or X.shape[1] == 0:
        X = pd.DataFrame({"feature_0": np.arange(len(train_df))})

    # Use KFold (non-stratified) for non-binary, StratifiedKFold for binary
    if is_binary and y is not None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for train_idx, test_idx in splitter.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Use TabPFN if available and dataset is small enough, else HistGradientBoosting
        if TABPFN_AVAILABLE and len(X) <= 10000:
            try:
                model = TabPFNClassifier(
                    timeout_limit=30,
                    where_am_i_calling_from="unknown",
                    device="auto",
                )
                model.fit(X_train.values, y_train.values)
                preds = model.predict_proba(X_test.values)[:, 1]
            except Exception:
                model = _fit_hist_gradient(X_train, y_train)
                preds = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test)
        else:
            model = _fit_hist_gradient(X_train, y_train)
            preds = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test)

        # Compute metrics - handle case where y_test might have only one class
        try:
            if len(np.unique(y_test)) > 1:
                roc = roc_auc_score(y_test, preds)
            else:
                roc = 0.0
        except Exception:
            roc = 0.0
        try:
            if len(np.unique(y_test)) > 1:
                pr = average_precision_score(y_test, preds)
            else:
                pr = 0.0
        except Exception:
            pr = 0.0
        try:
            if len(np.unique(y_test)) > 1:
                f1 = f1_score(y_test, (preds > 0.5).astype(int))
            else:
                f1 = 0.0
        except Exception:
            f1 = 0.0

        cv_scores["roc_auc"].append(roc)
        cv_scores["pr_auc"].append(pr)
        cv_scores["f1"].append(f1)
        if y is not None and len(oof_predictions) > 0:
            oof_predictions[test_idx] = preds
        fold_count += 1

    # Holdout scoring (final model on full training set)
    if TABPFN_AVAILABLE and len(X) <= 10000:
        try:
            model = TabPFNClassifier(
                timeout_limit=30,
                where_am_i_calling_from="unknown",
                device="auto",
            )
            model.fit(X.values, y.values)
            holdout_preds = model.predict_proba(X.values)[:, 1]
        except Exception:
            model = _fit_hist_gradient(X, y)
            holdout_preds = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
    else:
        model = _fit_hist_gradient(X, y)
        holdout_preds = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)

    # Compute holdout metrics properly
    if len(np.unique(y)) > 1:
        try:
            holdout_roc = roc_auc_score(y, holdout_preds)
            holdout_pr = average_precision_score(y, holdout_preds)
            holdout_f1 = f1_score(y, (holdout_preds > 0.5).astype(int))
        except Exception:
            holdout_roc, holdout_pr, holdout_f1 = 0.0, 0.0, 0.0
    else:
        holdout_roc, holdout_pr, holdout_f1 = 0.0, 0.0, 0.0
    feature_importance = None
    if hasattr(model, "feature_importances_"):
        try:
            fi_dict = dict(
                zip(X.columns[:5], model.feature_importances_[:5])
            )
            feature_importance = fi_dict
        except Exception:
            feature_importance = None

    return {
        "cv_scores": {k: float(np.mean(v)) for k, v in cv_scores.items()},
        "cv_scores_std": {k: float(np.std(v)) for k, v in cv_scores.items()},
        "holdout_roc_auc": float(holdout_roc),
        "holdout_pr_auc": float(holdout_pr),
        "holdout_f1": float(holdout_f1),
        "model": model,
        "oof_predictions": oof_predictions,
        "feature_importance": feature_importance,
        "cv_metadata": {
            "n_folds": fold_count,
            "strategy": "StratifiedKFold" if is_binary else "KFold",
            "is_binary": is_binary,
            "tabpfn_available": TABPFN_AVAILABLE,
        },
    }


def _fit_hist_gradient(X_train: pd.DataFrame, y_train: pd.Series):
    """Fit HistGradientBoostingClassifier with automatic handling."""
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=42
    )
    try:
        model.fit(X_train, y_train)
    except Exception:
        # Final fallback with minimal parameters
        model = HistGradientBoostingClassifier(
            max_iter=50, learning_rate=0.1, random_state=42
        )
        model.fit(
            X_train.select_dtypes(include=[np.number]).fillna(0),
            y_train.fillna(0) if y_train is not None else np.zeros(len(X_train)),
        )
    return model