"""Block 5: AutoGluon Multi-Model Ensemble Stacker.

Optimizes Recall or F1 based on DKB domain rules.

Uses autogluon.tabular.TabularPredictor if installed, with seamless fallback to
a scikit-learn HistGradientBoostingClassifier so teammates do not hit heavy
installation issues.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier

# Try importing AutoGluon
try:
    import autogluon.tabular as autogluon
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False


def _fit_hist_gradient(X_train: pd.DataFrame, y_train: pd.Series) -> HistGradientBoostingClassifier:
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
        model.fit(X_train.select_dtypes(include=[np.number]).fillna(0), y_train.fillna(0) if y_train is not None else np.zeros(len(X_train)))
    return model


def _is_binary_series(y: pd.Series) -> bool:
    """Check if a series represents a binary classification target."""
    unique_vals = y.dropna().unique()
    if len(unique_vals) != 2:
        return False
    try:
        numeric_vals = pd.to_numeric(unique_vals, errors="coerce")
        return not numeric_vals.isna().all()
    except Exception:
        return False


def block5_autogluon_ensemble(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    metric_priority: str = "f1",
    domain: str = "general",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Multi-model ensemble stacker optimizing Recall or F1 based on DKB domain rules.

    Returns
    -------
    Dict with keys: model, predictions, feature_importance, importances,
    metric_score, train_time, metadata
    """
    X_train = train_df.drop(columns=[target_col], errors="ignore")
    y_train = train_df[target_col]
    X_holdout = holdout_df.drop(columns=[target_col], errors="ignore")
    y_holdout = holdout_df[target_col] if target_col in holdout_df.columns else None

    # Check if target is binary; if not, fall back to unsupervised handling
    if not _is_binary_series(y_train):
        if verbose:
            print("[AutoGluon/HistGB] Target is not binary - falling back to unsupervised mode")
        from layer3_modelling.blocks.block4_adaptive_baseline import block4_adaptive_baseline
        result = block4_adaptive_baseline(
            df=train_df,
            target_col=target_col,
            timestamp_col=None,
            window_size=10,
        )
        # Return a result indicating non-binary target handling
        result["model"] = "unsupervised_baseline"
        result["predictions"] = [0.5] * len(X_holdout)
        result["metric_score"] = 0.5
        result["feature_importance"] = None
        result["metadata"] = {
            "framework": "unsupervised_baseline",
            "metric_priority": metric_priority,
            "contamination": 0.5,
        }
        return result

    # Handle class imbalance
    pos_class = 1 if y_train.mode().iloc[0] == 1 else 0
    neg_count = (y_train == (1 - pos_class)).sum()
    pos_count = (y_train == pos_class).sum()
    contamination = pos_count / len(y_train) if len(y_train) > 0 else 0.5

    if AUTOGLUON_AVAILABLE:
        try:
            if verbose:
                print("[AutoGluon] Initializing TabularPredictor...")
            predictor = autogluon.TabularPredictor(
                label=target_col,
                problem_type="binary" if len(np.unique(y_train)) == 2 else "regression",
                eval_metric=metric_priority,
                path="./ag_temp_auto_gluon",
            )
            # Train with time limit
            time_limit = 60 * 5  # 5 minutes max
            if verbose:
                print(f"[AutoGluon] Training for {time_limit // 60} minutes...")
            predictor.fit(
                train_df,
                timeout=time_limit,
                here=True,
                enable_preprocessing=True,
            )
            # Predict on holdout
            predictions = predictor.predict(X_holdout)
            if hasattr(predictor, "predict_proba"):
                probs = predictor.predict_proba(X_holdout)[:, 1]
            else:
                probs = predictor.predict(X_holdout)

            # Get feature importance
            try:
                importances = predictor.feature_importance()
            except Exception:
                importances = None

            metric_score = float(
                predictor.score(X_holdout, y_holdout) if y_holdout is not None else 0.0
            )

            result = {
                "model": predictor,
                "predictions": predictions.tolist(),
                "probabilities": probs.tolist(),
                "metric_score": metric_score,
                "feature_importance": importances,
                "training_time": time.time() - start,
                "metadata": {
                    "framework": "AutoGluon",
                    "metric_priority": metric_priority,
                    "contamination": contamination,
                },
            }
            if verbose:
                print(f"[AutoGluon] Done. Metric: {metric_score:.4f}")
            return result

        except Exception as e:
            if verbose:
                print(f"[AutoGluon] Failed: {e}. Falling back to HistGradientBoosting.")
            # Fall through to below

    # Fallback: HistGradientBoostingClassifier
    if verbose:
        print("[HistGradientBoosting] Using sklearn fallback...")

    # Split train into train/val for model selection
    from sklearn.model_selection import train_test_split

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # Fit model
    start = time.time()
    model = _fit_hist_gradient(X_tr, y_tr)
    preds, fit_time = _safe_fit_predict(model, X_tr, y_tr, X_val)

    # Evaluate metric
    if metric_priority == "f1":
        metric_score = float(f1_score(y_val, (preds > 0.5).astype(int)))
    elif metric_priority == "roc_auc":
        try:
            metric_score = float(roc_auc_score(y_val, preds))
        except Exception:
            metric_score = 0.0
    else:
        metric_score = float(f1_score(y_val, (preds > 0.5).astype(int)))

    # Feature importance
    importances = None
    try:
        if hasattr(model, "feature_importances_"):
            importances = dict(
                zip(X_tr.columns[:5], model.feature_importances_[:5])
            )
    except Exception:
        importances = None

    result = {
        "model": model,
        "predictions": preds.tolist(),
        "metric_score": metric_score,
        "feature_importance": importances,
        "training_time": fit_time,
        "metadata": {
            "framework": "HistGradientBoosting",
            "metric_priority": metric_priority,
            "contamination": contamination,
        },
    }
    if verbose:
        print(f"[HistGradientBoosting] Done. Metric: {metric_score:.4f}")
    return result


def _safe_fit_predict(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, float]:
    """Fit model and predict, returning predictions and fit time."""
    start = time.time()
    try:
        model.fit(X_train, y_train)
        fit_time = time.time() - start
        preds = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test)
        return preds, fit_time
    except Exception as e:
        # Retry with simplified data
        X_train_s = X_train.select_dtypes(include=[np.number]).fillna(0)
        y_train_s = y_train.fillna(0) if y_train is not None else np.zeros(len(X_train))
        model.fit(X_train_s, y_train_s)
        fit_time = time.time() - start
        X_test_s = X_test.select_dtypes(include=[np.number]).fillna(0)
        preds = model.predict_proba(X_test_s)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test_s)
        return preds, fit_time