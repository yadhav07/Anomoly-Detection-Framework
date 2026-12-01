"""Block 2: TabPFN Zero-Shot Predictor for < 10,000 rows.

5-fold CV (adapting safely to minority class size) + blind holdout scoring.
Uses TabPFNClassifier if installed, with seamless fallback to
HistGradientBoostingClassifier so the app runs out-of-the-box.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from .block5_autogluon_ensemble import (
    _compute_feature_importance,
    _encode_binary_target,
    _prepare_features,
)

try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False


def _fit_hist_gradient(X_train: pd.DataFrame, y_train: pd.Series) -> HistGradientBoostingClassifier:
    """Fit balanced HistGradientBoostingClassifier cleanly."""
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def block2_tabpfn_zeroshot(
    train_df: pd.DataFrame,
    target_col: Optional[str],
    timestamp_col: Optional[str] = None,
    holdout_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fast zero-shot tabular predictor for purely tabular datasets with < 10,000 rows.

    Runs K-fold CV on train_df and evaluates strictly on holdout_df when provided.
    """
    eval_df = holdout_df if holdout_df is not None and len(holdout_df) > 0 else train_df
    X_raw, X_ho_raw = _prepare_features(
        train_df, eval_df, target_col, timestamp_col=timestamp_col, group_col=group_col
    )

    y_raw = train_df[target_col] if (target_col and target_col in train_df.columns) else None
    y_encoded, is_binary = _encode_binary_target(y_raw) if y_raw is not None else (None, False)

    if not is_binary or y_encoded is None:
        return {
            "status": "skipped_unsupervised",
            "cv_scores": {"roc_auc": 0.0, "pr_auc": 0.0, "f1": 0.0},
            "cv_scores_std": {"roc_auc": 0.0, "pr_auc": 0.0, "f1": 0.0},
            "holdout_roc_auc": 0.0,
            "holdout_pr_auc": 0.0,
            "holdout_f1": 0.0,
            "holdout_preds": [],
            "y_true_holdout": [],
            "model": None,
            "oof_predictions": np.array([]),
            "feature_importance": {},
            "feature_names": list(X_raw.columns),
            "cv_metadata": {
                "n_folds": 0,
                "strategy": "Unsupervised",
                "is_binary": False,
                "tabpfn_available": TABPFN_AVAILABLE,
            },
        }

    valid_tr = y_encoded.notna()
    X = X_raw.loc[valid_tr].reset_index(drop=True)
    y = y_encoded.loc[valid_tr].astype(int).reset_index(drop=True)

    y_ho_raw = eval_df[target_col] if (target_col and target_col in eval_df.columns) else None
    y_ho_enc, ho_binary = _encode_binary_target(y_ho_raw) if y_ho_raw is not None else (None, False)
    if y_ho_enc is not None and ho_binary:
        valid_ho = y_ho_enc.notna()
        X_ho = X_ho_raw.loc[valid_ho].reset_index(drop=True)
        y_ho = y_ho_enc.loc[valid_ho].astype(int).reset_index(drop=True)
    else:
        X_ho = X
        y_ho = y

    min_cls = int(y.value_counts().min()) if len(y) > 0 else 0
    n_splits = min(5, min_cls)

    cv_scores: Dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "f1": []}
    oof_predictions = np.zeros(len(X), dtype=float)
    fold_count = 0

    if n_splits >= 2:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for train_idx, test_idx in splitter.split(X, y):
            X_tr_f, X_te_f = X.iloc[train_idx], X.iloc[test_idx]
            y_tr_f, y_te_f = y.iloc[train_idx], y.iloc[test_idx]

            if TABPFN_AVAILABLE and len(X_tr_f) <= 10000:
                try:
                    clf = TabPFNClassifier(device="auto")
                    clf.fit(X_tr_f.values, y_tr_f.values)
                    preds = clf.predict_proba(X_te_f.values)[:, 1]
                except Exception:
                    clf = _fit_hist_gradient(X_tr_f, y_tr_f)
                    preds = clf.predict_proba(X_te_f)[:, 1]
            else:
                clf = _fit_hist_gradient(X_tr_f, y_tr_f)
                preds = clf.predict_proba(X_te_f)[:, 1]

            if len(np.unique(y_te_f)) > 1:
                cv_scores["roc_auc"].append(float(roc_auc_score(y_te_f, preds)))
                cv_scores["pr_auc"].append(float(average_precision_score(y_te_f, preds)))
                cv_scores["f1"].append(float(f1_score(y_te_f, (preds >= 0.5).astype(int), zero_division=0)))
            oof_predictions[test_idx] = preds
            fold_count += 1

    # Fit final model on full train_df and score blind holdout_df
    if TABPFN_AVAILABLE and len(X) <= 10000:
        try:
            final_model: Any = TabPFNClassifier(device="auto")
            final_model.fit(X.values, y.values)
            holdout_preds = final_model.predict_proba(X_ho.values)[:, 1]
        except Exception:
            final_model = _fit_hist_gradient(X, y)
            holdout_preds = final_model.predict_proba(X_ho)[:, 1]
    else:
        final_model = _fit_hist_gradient(X, y)
        holdout_preds = final_model.predict_proba(X_ho)[:, 1]

    if len(np.unique(y_ho)) > 1:
        holdout_roc = float(roc_auc_score(y_ho, holdout_preds))
        holdout_pr = float(average_precision_score(y_ho, holdout_preds))
        holdout_f1 = float(f1_score(y_ho, (holdout_preds >= 0.5).astype(int), zero_division=0))
    else:
        holdout_roc, holdout_pr, holdout_f1 = 0.0, 0.0, 0.0

    feature_importance = _compute_feature_importance(final_model, X_ho, y_ho)

    return {
        "status": "completed",
        "cv_scores": {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in cv_scores.items()},
        "cv_scores_std": {k: round(float(np.std(v)), 4) if v else 0.0 for k, v in cv_scores.items()},
        "holdout_roc_auc": round(holdout_roc, 4),
        "holdout_pr_auc": round(holdout_pr, 4),
        "holdout_f1": round(holdout_f1, 4),
        "holdout_preds": holdout_preds.tolist(),
        "y_true_holdout": y_ho.tolist(),
        "model": final_model,
        "oof_predictions": oof_predictions,
        "feature_importance": feature_importance,
        "feature_names": list(X.columns),
        "cv_metadata": {
            "n_folds": fold_count,
            "strategy": "StratifiedKFold" if n_splits >= 2 else "HoldoutOnly",
            "is_binary": True,
            "tabpfn_available": TABPFN_AVAILABLE,
        },
    }
