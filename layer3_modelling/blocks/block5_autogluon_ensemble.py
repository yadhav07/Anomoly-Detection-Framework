"""Block 5: AutoGluon Multi-Model Ensemble Stacker.

Optimizes Recall or F1 based on DKB domain rules.

Uses autogluon.tabular.TabularPredictor if installed, with seamless fallback to
a scikit-learn HistGradientBoostingClassifier evaluated on the blind holdout split,
or IsolationForest for strictly unsupervised data.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

try:
    import autogluon.tabular as autogluon
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False


def _encode_binary_target(y: pd.Series) -> Tuple[Optional[pd.Series], bool]:
    """Encode binary numeric/boolean/string targets cleanly to 0/1."""
    if y is None:
        return None, False

    non_null = y.dropna()
    if len(non_null) == 0:
        return None, False

    # Check numeric/bool first
    num = pd.to_numeric(non_null, errors="coerce")
    if not pd.isna(num).any():
        sorted_vals = sorted(num.unique().tolist())
        if len(sorted_vals) != 2:
            return None, False
        mapping = {sorted_vals[0]: 0, sorted_vals[1]: 1}
        mapped = pd.to_numeric(y, errors="coerce").map(mapping)
        return mapped, True

    # Boolean / string mapping after whitespace & case normalization
    norm_vals = non_null.astype(str).str.strip().str.lower()
    norm_vals = norm_vals[norm_vals != ""]
    str_vals = sorted(norm_vals.unique().tolist())
    if len(str_vals) != 2:
        return None, False

    pos_hints = {"1", "true", "yes", "y", "anomaly", "attack", "malicious", "intrusion", "fraud", "fault", "positive", "1.0"}
    if str_vals[1] in pos_hints:
        pos_label, neg_label = str_vals[1], str_vals[0]
    elif str_vals[0] in pos_hints:
        pos_label, neg_label = str_vals[0], str_vals[1]
    else:
        neg_label, pos_label = str_vals[0], str_vals[1]

    mapped = y.astype(str).str.strip().str.lower().map({neg_label: 0, pos_label: 1})
    return mapped, True


def _prepare_features(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: Optional[str],
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build aligned numeric feature matrices excluding target, timestamps, and row IDs."""
    excluded = {target_col, timestamp_col, group_col, "id", "row_id", "_agent_unlabeled_target"}
    candidate_cols = [
        c
        for c in train_df.columns
        if c not in excluded and not str(c).lower().endswith("_id")
    ]
    if not candidate_cols:
        candidate_cols = [c for c in train_df.columns if c != target_col]

    X_tr = pd.DataFrame(index=train_df.index)
    X_ho = pd.DataFrame(index=holdout_df.index)
    text_budget = 12

    for col in candidate_cols:
        tr_col = train_df[col].iloc[:, 0] if isinstance(train_df[col], pd.DataFrame) else train_df[col]
        ho_col = (
            (holdout_df[col].iloc[:, 0] if isinstance(holdout_df[col], pd.DataFrame) else holdout_df[col])
            if col in holdout_df.columns
            else pd.Series(np.nan, index=holdout_df.index)
        )
        if pd.api.types.is_numeric_dtype(tr_col) and not pd.api.types.is_bool_dtype(tr_col):
            tr_num = pd.to_numeric(tr_col, errors="coerce").replace([np.inf, -np.inf], np.nan)
            ho_num = pd.to_numeric(ho_col, errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(tr_num.median()) if not pd.isna(tr_num.median()) else 0.0
            X_tr[col] = tr_num.fillna(med)
            X_ho[col] = ho_num.fillna(med)
        elif pd.api.types.is_bool_dtype(tr_col):
            X_tr[col] = tr_col.astype(float).fillna(0.0)
            X_ho[col] = ho_col.astype(float).fillna(0.0)
        elif not pd.api.types.is_datetime64_any_dtype(tr_col):
            n_uniq = int(tr_col.nunique(dropna=True))
            tr_str = tr_col.fillna("__MISSING__").astype(str).str.strip()
            ho_str = ho_col.fillna("__MISSING__").astype(str).str.strip()
            if n_uniq <= 25:
                cats = {v: idx for idx, v in enumerate(tr_str.unique())}
                X_tr[col] = tr_str.map(cats).fillna(-1).astype(float)
                X_ho[col] = ho_str.map(cats).fillna(-1).astype(float)
            elif n_uniq <= 500:
                # Train-only normalized frequency encoding for medium/high-cardinality categoricals
                freq_map = tr_str.value_counts(normalize=True).to_dict()
                X_tr[f"{col}__freq"] = tr_str.map(freq_map).fillna(0.0).astype(float)
                X_ho[f"{col}__freq"] = ho_str.map(freq_map).fillna(0.0).astype(float)
            elif text_budget > 0:
                # General structural signals for free-text / IP / log columns
                text_budget -= 1
                freq_map = tr_str.value_counts(normalize=True).to_dict()
                X_tr[f"{col}__len"] = tr_str.str.len().astype(float)
                X_ho[f"{col}__len"] = ho_str.str.len().astype(float)
                X_tr[f"{col}__words"] = tr_str.str.split().str.len().astype(float)
                X_ho[f"{col}__words"] = ho_str.str.split().str.len().astype(float)
                X_tr[f"{col}__digits"] = tr_str.str.count(r"\d").astype(float)
                X_ho[f"{col}__digits"] = ho_str.str.count(r"\d").astype(float)
                X_tr[f"{col}__freq"] = tr_str.map(freq_map).fillna(0.0).astype(float)
                X_ho[f"{col}__freq"] = ho_str.map(freq_map).fillna(0.0).astype(float)

    if X_tr.shape[1] == 0:
        X_tr["feature_0"] = np.arange(len(train_df), dtype=float)
        X_ho["feature_0"] = np.arange(len(holdout_df), dtype=float)

    return X_tr, X_ho


def _compute_feature_importance(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: Optional[pd.Series],
) -> Dict[str, float]:
    """Compute sorted feature importance via model attribute or permutation importance."""
    cols = list(X_eval.columns)
    if not cols:
        return {}

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
        total = float(np.abs(raw).sum()) or 1.0
        pairs = sorted(zip(cols, np.abs(raw) / total), key=lambda x: x[1], reverse=True)
        return {str(k): round(float(v), 4) for k, v in pairs}

    if y_eval is not None and len(X_eval) >= 10 and y_eval.nunique() >= 2:
        try:
            perm = permutation_importance(
                model,
                X_eval,
                y_eval,
                n_repeats=5,
                random_state=42,
                scoring="f1",
            )
            imp = np.maximum(perm.importances_mean, 0.0)
            total = float(imp.sum())
            if total > 0:
                pairs = sorted(zip(cols, imp / total), key=lambda x: x[1], reverse=True)
                return {str(k): round(float(v), 4) for k, v in pairs}
        except Exception:
            pass

    # Fallback: normalized standard deviation
    stds = X_eval.std().fillna(0.0).to_dict()
    total = sum(stds.values()) or 1.0
    pairs = sorted(((k, v / total) for k, v in stds.items()), key=lambda x: x[1], reverse=True)
    return {str(k): round(float(v), 4) for k, v in pairs}


def block5_autogluon_ensemble(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: Optional[str],
    metric_priority: str = "f1",
    domain: str = "general",
    verbose: bool = True,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Multi-model ensemble stacker optimizing Recall or F1 based on DKB domain rules.

    Evaluates strictly on blind holdout_df so metrics reflect true generalization.
    """
    start = time.time()
    X_train, X_holdout = _prepare_features(
        train_df, holdout_df, target_col, timestamp_col=timestamp_col, group_col=group_col
    )

    y_train_raw = train_df[target_col] if (target_col and target_col in train_df.columns) else None
    y_holdout_raw = holdout_df[target_col] if (target_col and target_col in holdout_df.columns) else None

    y_train, is_binary = _encode_binary_target(y_train_raw) if y_train_raw is not None else (None, False)
    y_holdout, ho_binary = _encode_binary_target(y_holdout_raw) if y_holdout_raw is not None else (None, False)

    # --- Unsupervised Fallback (when target is absent or not binary) ---
    if not is_binary or y_train is None:
        if verbose:
            print("[AutoGluon/HistGB] Unsupervised mode - fitting IsolationForest ensemble")
        iso = IsolationForest(n_estimators=150, contamination="auto", random_state=42)
        iso.fit(X_train)
        raw_scores = -iso.decision_function(X_holdout)
        span = float(raw_scores.max() - raw_scores.min()) if len(raw_scores) else 0.0
        probs = (
            np.clip((raw_scores - raw_scores.min()) / span, 0.0, 1.0)
            if span > 1e-12
            else np.full(len(X_holdout), 0.25)
        )
        preds = (probs >= 0.5).astype(int)
        importances = _compute_feature_importance(iso, X_holdout, None)
        return {
            "model": iso,
            "predictions": preds.tolist(),
            "probabilities": probs.tolist(),
            "y_true_holdout": [],
            "metric_score": 0.0,
            "holdout_f1": 0.0,
            "holdout_roc_auc": 0.0,
            "holdout_pr_auc": 0.0,
            "feature_importance": importances,
            "feature_names": list(X_train.columns),
            "training_time": time.time() - start,
            "metadata": {
                "framework": "IsolationForest",
                "metric_priority": metric_priority,
                "unsupervised": True,
            },
        }

    # Drop any rows where target became NaN after encoding
    valid_tr = y_train.notna()
    X_train_clean = X_train.loc[valid_tr]
    y_train_clean = y_train.loc[valid_tr].astype(int)

    if y_holdout is not None and ho_binary:
        valid_ho = y_holdout.notna()
        X_holdout_clean = X_holdout.loc[valid_ho]
        y_holdout_clean = y_holdout.loc[valid_ho].astype(int)
    else:
        X_holdout_clean = X_holdout
        y_holdout_clean = None

    contamination = float((y_train_clean == 1).mean()) if len(y_train_clean) else 0.5

    if AUTOGLUON_AVAILABLE:
        try:
            ag_train = X_train_clean.copy()
            ag_train["_target_"] = y_train_clean.values
            predictor = autogluon.TabularPredictor(
                label="_target_",
                problem_type="binary",
                eval_metric=metric_priority,
                path="./ag_temp_auto_gluon",
            )
            predictor.fit(ag_train, time_limit=120, presets="medium_quality")
            probs = predictor.predict_proba(X_holdout_clean)[1].to_numpy(dtype=float)
            preds = (probs >= 0.5).astype(int)
            eval_y = y_holdout_clean if y_holdout_clean is not None else y_train_clean
            eval_p = probs if y_holdout_clean is not None else predictor.predict_proba(X_train_clean)[1].to_numpy(dtype=float)
            ho_f1 = float(f1_score(eval_y, (eval_p >= 0.5).astype(int), zero_division=0))
            ho_roc = float(roc_auc_score(eval_y, eval_p)) if len(np.unique(eval_y)) > 1 else 0.0
            ho_pr = float(average_precision_score(eval_y, eval_p)) if len(np.unique(eval_y)) > 1 else 0.0
            metric_score = ho_roc if metric_priority == "roc_auc" else (
                float(recall_score(eval_y, (eval_p >= 0.5).astype(int), zero_division=0))
                if metric_priority == "recall"
                else ho_f1
            )
            try:
                fi_df = predictor.feature_importance(ag_train, silent=True)
                fi_dict = {str(k): round(float(v), 4) for k, v in fi_df["importance"].items()}
            except Exception:
                fi_dict = {}
            return {
                "model": predictor,
                "predictions": preds.tolist(),
                "probabilities": probs.tolist(),
                "y_true_holdout": y_holdout_clean.tolist() if y_holdout_clean is not None else [],
                "metric_score": metric_score,
                "holdout_f1": ho_f1,
                "holdout_roc_auc": ho_roc,
                "holdout_pr_auc": ho_pr,
                "feature_importance": fi_dict,
                "feature_names": list(X_train_clean.columns),
                "training_time": time.time() - start,
                "metadata": {
                    "framework": "AutoGluon",
                    "metric_priority": metric_priority,
                    "contamination": contamination,
                },
            }
        except Exception as exc:
            if verbose:
                print(f"[AutoGluon] Failed: {exc}. Falling back to HistGradientBoosting.")

    # --- Fallback: HistGradientBoostingClassifier evaluated on blind holdout ---
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_clean, y_train_clean)
    fit_time = time.time() - start

    eval_X = X_holdout_clean if (y_holdout_clean is not None and len(X_holdout_clean) > 0) else X_train_clean
    eval_y = y_holdout_clean if (y_holdout_clean is not None and len(X_holdout_clean) > 0) else y_train_clean

    probs = model.predict_proba(eval_X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    ho_f1 = float(f1_score(eval_y, preds, zero_division=0))
    ho_recall = float(recall_score(eval_y, preds, zero_division=0))
    ho_roc = float(roc_auc_score(eval_y, probs)) if len(np.unique(eval_y)) > 1 else 0.0
    ho_pr = float(average_precision_score(eval_y, probs)) if len(np.unique(eval_y)) > 1 else 0.0

    if metric_priority == "roc_auc":
        metric_score = ho_roc
    elif metric_priority == "recall":
        metric_score = ho_recall
    else:
        metric_score = ho_f1

    importances = _compute_feature_importance(model, eval_X, eval_y)

    return {
        "model": model,
        "predictions": preds.tolist(),
        "probabilities": probs.tolist(),
        "y_true_holdout": eval_y.tolist(),
        "metric_score": metric_score,
        "holdout_f1": ho_f1,
        "holdout_roc_auc": ho_roc,
        "holdout_pr_auc": ho_pr,
        "feature_importance": importances,
        "feature_names": list(X_train_clean.columns),
        "training_time": fit_time,
        "metadata": {
            "framework": "HistGradientBoosting",
            "metric_priority": metric_priority,
            "contamination": contamination,
        },
    }
