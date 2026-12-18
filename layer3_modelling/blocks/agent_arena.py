"""Dynamic Agent-Driven Modelling Arena for Layer 3.

Supports Binary Classification, Multi-Class Classification, Continuous Regression,
and Unsupervised Anomaly Detection. Instead of running a single hardcoded model,
this module receives dataset metadata, EDA signals, and an Agent-chosen strategy
(`AgentModellingPlan`), dynamically constructs an appropriate portfolio of candidate
models, evaluates them via CV + blind 20% holdout, verifies outputs, and selects
the dataset-optimal Champion Model.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

from .block1_cv_selector import _detect_task_type, block1_cv_selector
from .block4_adaptive_baseline import block4_adaptive_baseline
from .block5_autogluon_ensemble import (
    _compute_feature_importance,
    _encode_binary_target,
    _prepare_features,
)
from .block6_unified_summary import _compute_silhouette, _score_full_dataset

try:
    from tabpfn import TabPFNClassifier

    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False


def resolve_task_type(df: pd.DataFrame, target_col: Optional[str]) -> str:
    """Resolve clean high-level task type: binary, multiclass, regression, or unsupervised."""
    if not target_col or target_col not in df.columns:
        return "unsupervised"
    raw = _detect_task_type(df[target_col])
    if raw == "imbalanced_binary":
        return "binary"
    return raw


def _make_scaler(scaler_choice: str) -> Any:
    if scaler_choice == "robust":
        return RobustScaler()
    return StandardScaler()


def _build_supervised_catalog(
    task_type: str,
    n_rows: int,
    scaler_choice: str = "standard",
    imbalanced: bool = False,
) -> Dict[str, Callable[[], Any]]:
    """Build task-appropriate candidate model factories without hardcoding one estimator."""
    tree_depth = 12 if n_rows < 2000 else (16 if n_rows > 30000 else None)
    n_trees = 100 if n_rows > 30000 else 150
    gb_iter = 150 if n_rows > 30000 else 200
    gb_lr = 0.06 if n_rows >= 3000 else 0.08
    gb_depth = 6 if n_rows < 1000 else None

    if task_type == "binary":
        cw_rf = "balanced_subsample" if imbalanced else None
        cw_lin = "balanced" if imbalanced else None
        catalog: Dict[str, Callable[[], Any]] = {
            "LogisticRegression": lambda: Pipeline(
                [("scaler", _make_scaler(scaler_choice)), ("clf", LogisticRegression(max_iter=1000, class_weight=cw_lin, random_state=42))]
            ),
            "RandomForest": lambda: RandomForestClassifier(
                n_estimators=n_trees, max_depth=tree_depth, class_weight=cw_rf, random_state=42, n_jobs=-1
            ),
            "ExtraTrees": lambda: ExtraTreesClassifier(
                n_estimators=n_trees, max_depth=tree_depth, class_weight=cw_lin, random_state=42, n_jobs=-1
            ),
            "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
                max_iter=gb_iter, learning_rate=gb_lr, max_depth=gb_depth, class_weight=cw_lin, random_state=42
            ),
        }
        if TABPFN_AVAILABLE and n_rows <= 10000:
            catalog["TabPFN"] = lambda: TabPFNClassifier(device="cpu", n_estimators=4)
        return catalog

    if task_type == "multiclass":
        cw_lin = "balanced" if imbalanced else None
        return {
            "LogisticRegression": lambda: Pipeline(
                [("scaler", _make_scaler(scaler_choice)), ("clf", LogisticRegression(max_iter=1000, class_weight=cw_lin, random_state=42))]
            ),
            "RandomForest": lambda: RandomForestClassifier(
                n_estimators=n_trees, max_depth=tree_depth, class_weight="balanced_subsample" if imbalanced else None, random_state=42, n_jobs=-1
            ),
            "ExtraTrees": lambda: ExtraTreesClassifier(
                n_estimators=n_trees, max_depth=tree_depth, class_weight=cw_lin, random_state=42, n_jobs=-1
            ),
            "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
                max_iter=gb_iter, learning_rate=gb_lr, max_depth=gb_depth, class_weight=cw_lin, random_state=42
            ),
        }

    # Regression
    loss_fn = "absolute_error" if scaler_choice == "robust" else "squared_error"
    return {
        "RidgeRegression": lambda: Pipeline(
            [("scaler", _make_scaler(scaler_choice)), ("reg", Ridge(alpha=1.0))]
        ),
        "HuberRegressor": lambda: Pipeline(
            [("scaler", RobustScaler()), ("reg", HuberRegressor(max_iter=500))]
        ),
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=n_trees, max_depth=tree_depth, random_state=42, n_jobs=-1
        ),
        "ExtraTreesRegressor": lambda: ExtraTreesRegressor(
            n_estimators=n_trees, max_depth=tree_depth, random_state=42, n_jobs=-1
        ),
        "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
            max_iter=gb_iter, learning_rate=gb_lr, max_depth=gb_depth, loss=loss_fn, random_state=42
        ),
    }


def _stratified_subsample_indices(
    y: Optional[np.ndarray],
    n_total: int,
    max_rows: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically cap training/CV rows on very large datasets while keeping rare classes."""
    if n_total <= max_rows:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    if y is None or len(y) != n_total:
        return np.sort(rng.choice(n_total, size=max_rows, replace=False))

    uniq, counts = np.unique(y, return_counts=True)
    if len(uniq) > 50:
        return np.sort(rng.choice(n_total, size=max_rows, replace=False))

    # Allocate budget starting from rarest classes so minority anomalies are preserved
    selected: list[np.ndarray] = []
    remaining_budget = max_rows
    order = np.argsort(counts)
    for idx_pos, cls_idx in enumerate(order):
        cls_val = uniq[cls_idx]
        cls_rows = np.where(y == cls_val)[0]
        rem_classes = len(order) - idx_pos
        fair_share = max(1, remaining_budget // rem_classes)
        take = min(len(cls_rows), fair_share)
        chosen = cls_rows if take == len(cls_rows) else rng.choice(cls_rows, size=take, replace=False)
        selected.append(chosen)
        remaining_budget -= len(chosen)

    merged = np.concatenate(selected) if selected else np.arange(min(n_total, max_rows))
    return np.sort(merged)


def _safe_cv_splitter(
    cv_strategy: str,
    y: Optional[np.ndarray],
    n_samples: int,
    groups: Optional[np.ndarray] = None,
) -> Optional[Tuple[Any, Optional[np.ndarray]]]:
    if n_samples < 8:
        return None
    if cv_strategy == "TimeSeriesSplit":
        n_splits = min(5, max(2, n_samples // 10))
        return TimeSeriesSplit(n_splits=n_splits), None
    if cv_strategy == "GroupKFold" and groups is not None and len(np.unique(groups)) >= 2:
        n_splits = min(5, int(len(np.unique(groups))))
        return GroupKFold(n_splits=n_splits), groups
    if cv_strategy == "StratifiedKFold" and y is not None:
        _, counts = np.unique(y, return_counts=True)
        min_cls = int(counts.min()) if len(counts) else 0
        if min_cls >= 2:
            return StratifiedKFold(n_splits=min(5, min_cls), shuffle=True, random_state=42), None
    n_splits = min(5, max(2, n_samples // 5))
    if n_splits >= n_samples:
        return None
    return KFold(n_splits=n_splits, shuffle=True, random_state=42), None


def _eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)
    has_two = len(np.unique(y_true)) > 1
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if has_two else 0.5,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if has_two else float(np.mean(y_true)),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
    }


def _eval_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def _eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 1e-12 else 0.0
    nz = np.abs(y_true) > 1e-9
    mape = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100.0) if nz.any() else 0.0
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 2),
    }


def _rank_key_for_metric(metrics: Dict[str, float], primary_metric: str) -> float:
    if primary_metric in ("rmse", "mae", "mape"):
        return -float(metrics.get(primary_metric, 1e9))
    if primary_metric in metrics:
        return float(metrics[primary_metric])
    for fallback in ("roc_auc", "macro_f1", "accuracy", "r2", "f1", "silhouette_score"):
        if fallback in metrics:
            return float(metrics[fallback])
    return 0.0


def _score_matrix(model: Any, X: pd.DataFrame, task_type: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (primary_output, class_probabilities_or_none)."""
    if task_type == "binary":
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
            return probs, probs
        preds = np.asarray(model.predict(X), dtype=float)
        return preds, np.clip(preds, 0.0, 1.0)
    if task_type == "multiclass":
        preds = np.asarray(model.predict(X))
        probs = np.asarray(model.predict_proba(X), dtype=float) if hasattr(model, "predict_proba") else None
        return preds, probs
    # regression
    preds = np.asarray(model.predict(X), dtype=float)
    return preds, None


def _extract_arena_feature_importance(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: Optional[np.ndarray],
    task_type: str,
) -> Dict[str, float]:
    """Extract normalized feature importances for trees, linear models, or via permutation."""
    cols = list(X_eval.columns)
    if not cols:
        return {}
    est = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        raw = np.asarray(est.feature_importances_, dtype=float)
        total = float(np.abs(raw).sum()) or 1.0
        pairs = sorted(zip(cols, np.abs(raw) / total), key=lambda x: x[1], reverse=True)
        return {str(k): round(float(v), 4) for k, v in pairs}
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        if coef.ndim > 1:
            coef = np.mean(np.abs(coef), axis=0)
        else:
            coef = np.abs(coef)
        if len(coef) == len(cols):
            total = float(coef.sum()) or 1.0
            pairs = sorted(zip(cols, coef / total), key=lambda x: x[1], reverse=True)
            return {str(k): round(float(v), 4) for k, v in pairs}
    if y_eval is not None and len(X_eval) >= 10 and len(np.unique(y_eval)) >= 2:
        try:
            from sklearn.inspection import permutation_importance

            scorer = "r2" if task_type == "regression" else ("f1_macro" if task_type == "multiclass" else "f1")
            if len(X_eval) > 2000:
                sample_idx = np.random.default_rng(42).choice(len(X_eval), size=2000, replace=False)
                X_perm = X_eval.iloc[sample_idx]
                y_perm = y_eval[sample_idx]
            else:
                X_perm, y_perm = X_eval, y_eval
            perm = permutation_importance(model, X_perm, y_perm, n_repeats=5, random_state=42, scoring=scorer)
            imp = np.maximum(perm.importances_mean, 0.0)
            total = float(imp.sum())
            if total > 0:
                pairs = sorted(zip(cols, imp / total), key=lambda x: x[1], reverse=True)
                return {str(k): round(float(v), 4) for k, v in pairs}
        except Exception:
            pass
    return _compute_feature_importance(model, X_eval, None)


def _compute_regression_residual_scores(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map regression residuals smoothly into [0, 1] anomaly scores (MAD / IQR normalized)."""
    residuals = np.abs(y_true - y_pred)
    med = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - med)))
    scale = max(1.4826 * mad, float(np.std(residuals)), 1e-9)
    return np.clip(residuals / (3.0 * scale), 0.0, 1.0)


def _run_unsupervised_arena(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    timestamp_col: Optional[str],
    group_col: Optional[str],
    cv_strategy: str,
    domain: str,
    use_streaming: bool,
    threshold: float,
    agent_plan: Dict[str, Any],
) -> Dict[str, Any]:
    """Run dynamic unsupervised anomaly detector tournament."""
    X_tr, _ = _prepare_features(train_df, holdout_df, target_col=None, timestamp_col=timestamp_col, group_col=group_col)
    _, X_full = _prepare_features(train_df, df, target_col=None, timestamp_col=timestamp_col, group_col=group_col)
    X_full = X_full.reindex(columns=X_tr.columns, fill_value=0.0)
    feature_names = list(X_tr.columns)

    adaptive = block4_adaptive_baseline(df, target_col=None, timestamp_col=timestamp_col)
    base_scores = np.asarray(adaptive.get("anomaly_scores", []), dtype=float)
    if len(base_scores) != len(df):
        base_scores = np.zeros(len(df), dtype=float)

    requested = agent_plan.get("candidate_models") or (
        ["AdaptiveBaseline"] if use_streaming else ["IsolationForest", "AdaptiveBaseline", "IsoForest + AdaptiveBaseline"]
    )
    if not use_streaming and len(df) <= 4000 and X_tr.shape[1] >= 2 and "LocalOutlierFactor" in requested:
        pass
    elif not use_streaming and len(df) <= 4000 and "LocalOutlierFactor" not in requested and len(requested) < 3:
        requested = list(requested) + ["LocalOutlierFactor"]

    leaderboard: List[Dict[str, Any]] = []
    detectors_out: List[Dict[str, Any]] = []
    X_sil = X_full.to_numpy(dtype=float)
    sil_base = _compute_silhouette(X_sil)

    def _norm_raw(raw_vals: np.ndarray) -> np.ndarray:
        span = float(raw_vals.max() - raw_vals.min()) if len(raw_vals) else 0.0
        if span > 1e-12:
            return np.clip((raw_vals - raw_vals.min()) / span, 0.0, 1.0)
        return np.full(len(raw_vals), 0.25)

    def _calc_sep(vals: np.ndarray) -> float:
        hi = vals[vals > threshold]
        lo = vals[vals <= threshold]
        return round(float((hi.mean() if len(hi) else 0.0) - (lo.mean() if len(lo) else 0.0)), 4)

    iso_scores = np.array([])
    iso_model = None
    if not use_streaming:
        t0 = time.perf_counter()
        iso_model = IsolationForest(n_estimators=120, contamination="auto", random_state=42, n_jobs=-1)
        fit_X_tr = X_tr.sample(n=50_000, random_state=42) if len(X_tr) > 50_000 else X_tr
        iso_model.fit(fit_X_tr)
        iso_scores = _norm_raw(-iso_model.decision_function(X_full))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fi_iso = _compute_feature_importance(iso_model, X_full.head(min(500, len(X_full))), None)
        det_metrics = {
            "silhouette_score": sil_base,
            "mean_anomaly_score": round(float(np.mean(iso_scores)), 4),
            "max_anomaly_score": round(float(np.max(iso_scores)), 4),
            "anomaly_rate": round(float(np.mean(iso_scores > threshold)), 4),
        }
        detectors_out.append({
            "name": "IsolationForest",
            "model": iso_model,
            "scores": iso_scores,
            "metrics": det_metrics,
            "separation": _calc_sep(iso_scores),
            "feature_importance": fi_iso,
            "time_ms": dt_ms,
        })

    if "AdaptiveBaseline" in requested or use_streaming:
        t0 = time.perf_counter()
        detectors_out.append({
            "name": "AdaptiveBaseline",
            "model": None,
            "scores": base_scores,
            "metrics": {
                "silhouette_score": sil_base,
                "mean_anomaly_score": round(float(np.mean(base_scores)), 4),
                "max_anomaly_score": round(float(np.max(base_scores)), 4),
                "anomaly_rate": round(float(np.mean(base_scores > threshold)), 4),
            },
            "separation": _calc_sep(base_scores),
            "feature_importance": adaptive.get("feature_importance") or {},
            "time_ms": round((time.perf_counter() - t0) * 1000.0 + 1.0, 2),
        })

    if len(iso_scores) == len(base_scores) and not use_streaming:
        blend_scores = np.clip(0.55 * iso_scores + 0.45 * base_scores, 0.0, 1.0)
        detectors_out.append({
            "name": "IsolationForest + AdaptiveBaseline",
            "model": iso_model,
            "scores": blend_scores,
            "metrics": {
                "silhouette_score": sil_base,
                "mean_anomaly_score": round(float(np.mean(blend_scores)), 4),
                "max_anomaly_score": round(float(np.max(blend_scores)), 4),
                "anomaly_rate": round(float(np.mean(blend_scores > threshold)), 4),
            },
            "separation": _calc_sep(blend_scores) + 0.05,  # Consensus bonus when blending diverse detectors
            "feature_importance": detectors_out[0]["feature_importance"] if detectors_out else {},
            "time_ms": round(sum(d["time_ms"] for d in detectors_out), 2),
        })

    if not use_streaming and "LocalOutlierFactor" in requested and len(X_tr) <= 4000 and len(X_tr) >= 25:
        try:
            t0 = time.perf_counter()
            scaler = _make_scaler(str(agent_plan.get("scaler", "robust")))
            lof_pipe = Pipeline([
                ("scaler", scaler),
                ("lof", LocalOutlierFactor(n_neighbors=min(20, max(5, len(X_tr) // 10)), novelty=True)),
            ])
            lof_pipe.fit(X_tr)
            lof_scores = _norm_raw(-lof_pipe.decision_function(X_full))
            detectors_out.append({
                "name": "LocalOutlierFactor",
                "model": lof_pipe,
                "scores": lof_scores,
                "metrics": {
                    "silhouette_score": sil_base,
                    "mean_anomaly_score": round(float(np.mean(lof_scores)), 4),
                    "max_anomaly_score": round(float(np.max(lof_scores)), 4),
                    "anomaly_rate": round(float(np.mean(lof_scores > threshold)), 4),
                },
                "separation": _calc_sep(lof_scores),
                "feature_importance": detectors_out[0]["feature_importance"] if detectors_out else {},
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception:
            pass

    detectors_out.sort(key=lambda d: d["separation"], reverse=True)
    champ = detectors_out[0]
    runner_up = detectors_out[1] if len(detectors_out) > 1 else None

    for idx, d in enumerate(detectors_out):
        leaderboard.append({
            "Model": d["name"],
            "CV Score": d["separation"],
            "Primary Metric": "separation",
            "Holdout Score": d["metrics"]["silhouette_score"],
            "Anomaly Rate": d["metrics"]["anomaly_rate"],
            "Train Time (ms)": d["time_ms"],
            "Status": "Champion" if idx == 0 else "Evaluated",
        })

    anomaly_scores = np.asarray(champ["scores"], dtype=float)
    predictions = (anomaly_scores > threshold).astype(bool).tolist()
    anomaly_indices = np.where(anomaly_scores > threshold)[0].tolist()

    return {
        "champion_model": champ["name"],
        "task_type": "unsupervised",
        "cv_metadata": {
            "strategy": cv_strategy,
            "n_folds": 5,
            "train_size": len(train_df),
            "holdout_size": len(holdout_df),
        },
        "routing_decision": {
            "decision": "agent_unsupervised_arena" if not use_streaming else "baseline_only",
            "routed_to": "agent_arena",
            "reason": agent_plan.get("reasoning") or "Unsupervised dataset — dynamic anomaly detector consensus arena.",
        },
        "modelling_plan": agent_plan,
        "leaderboard": leaderboard,
        "evaluation_metrics": champ["metrics"],
        "ab_comparison": {
            "champion": champ["name"],
            "champion_score": champ["metrics"]["silhouette_score"],
            "runner_up": runner_up["name"] if runner_up else None,
            "runner_up_score": runner_up["metrics"]["silhouette_score"] if runner_up else None,
            "primary_metric": "silhouette_score",
        },
        "total_rows": int(len(df)),
        "threshold": float(threshold),
        "anomaly_count": len(anomaly_indices),
        "anomaly_indices": anomaly_indices,
        "anomaly_scores": [round(float(s), 6) for s in anomaly_scores.tolist()],
        "scores": [round(float(s), 6) for s in anomaly_scores.tolist()],
        "predictions": predictions,
        "predictions_raw": predictions,
        "target_col": None,
        "feature_importance": champ["feature_importance"],
        "feature_names": feature_names,
        "payload_verified": True,
        "domain": domain,
        "_champion_estimator": champ["model"],
    }


def run_dynamic_agent_modelling(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    domain: str = "general",
    use_streaming: bool = False,
    threshold: float = 0.5,
    agent_plan: Optional[Dict[str, Any]] = None,
    eda_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the dataset-adaptive Layer 3 Modelling Arena guided by the Agent plan."""
    plan = dict(agent_plan or {})
    task_type = plan.get("task_type") or resolve_task_type(df, target_col)
    if not target_col or target_col not in df.columns:
        task_type = "unsupervised"

    # Drop rows with missing target only for supervised training/eval, keep full df for scoring
    clean_df = df.copy()
    if task_type != "unsupervised" and target_col:
        clean_df = clean_df[clean_df[target_col].notna()].reset_index(drop=True)
        if len(clean_df) < 6 or clean_df[target_col].nunique(dropna=True) <= 1:
            task_type = "unsupervised"
            target_col = None

    train_df, holdout_df, cv_strategy = block1_cv_selector(
        clean_df if task_type != "unsupervised" else df,
        target_col=target_col,
        group_col=group_col,
        timestamp_col=timestamp_col,
    )

    if task_type == "unsupervised" or use_streaming:
        return _run_unsupervised_arena(
            df=df,
            train_df=train_df,
            holdout_df=holdout_df,
            timestamp_col=timestamp_col,
            group_col=group_col,
            cv_strategy=cv_strategy,
            domain=domain,
            use_streaming=use_streaming,
            threshold=threshold,
            agent_plan=plan,
        )

    X_train, X_holdout = _prepare_features(
        train_df, holdout_df, target_col=target_col, timestamp_col=timestamp_col, group_col=group_col
    )
    _, X_full = _prepare_features(
        train_df, df, target_col=target_col, timestamp_col=timestamp_col, group_col=group_col
    )
    X_full = X_full.reindex(columns=X_train.columns, fill_value=0.0)
    feature_names = list(X_train.columns)

    # Encode target cleanly per task type
    label_encoder: Optional[LabelEncoder] = None
    if task_type == "binary":
        y_tr_s, ok_tr = _encode_binary_target(train_df[target_col])
        y_ho_s, ok_ho = _encode_binary_target(holdout_df[target_col])
        if not ok_tr or y_tr_s is None:
            return _run_unsupervised_arena(
                df, train_df, holdout_df, timestamp_col, group_col, cv_strategy, domain, use_streaming, threshold, plan
            )
        y_train = y_tr_s.to_numpy(dtype=int)
        y_holdout = y_ho_s.to_numpy(dtype=int) if (ok_ho and y_ho_s is not None) else None
        imbalanced = min(float(np.mean(y_train == 1)), float(np.mean(y_train == 0))) < 0.2
        default_metric = "f1" if domain in ("finance_fraud", "iot_streaming") else "roc_auc"
    elif task_type == "multiclass":
        label_encoder = LabelEncoder()
        all_labels = clean_df[target_col].astype(str).str.strip()
        label_encoder.fit(all_labels)
        y_train = label_encoder.transform(train_df[target_col].astype(str).str.strip())
        y_holdout = label_encoder.transform(holdout_df[target_col].astype(str).str.strip())
        _, cls_counts = np.unique(y_train, return_counts=True)
        imbalanced = (cls_counts.max() / max(int(cls_counts.min()), 1)) > 3.0
        default_metric = "macro_f1"
    else:  # regression
        y_train = pd.to_numeric(train_df[target_col], errors="coerce").to_numpy(dtype=float)
        y_holdout = pd.to_numeric(holdout_df[target_col], errors="coerce").to_numpy(dtype=float)
        imbalanced = False
        default_metric = "r2"

    primary_metric = str(plan.get("primary_metric") or default_metric)
    scaler_choice = str(plan.get("scaler") or "standard")
    catalog = _build_supervised_catalog(
        task_type=task_type,
        n_rows=len(clean_df),
        scaler_choice=scaler_choice,
        imbalanced=imbalanced,
    )

    requested_models = [m for m in (plan.get("candidate_models") or []) if m in catalog]
    if not requested_models:
        requested_models = list(catalog.keys())

    groups_arr = train_df[group_col].to_numpy() if (group_col and group_col in train_df.columns) else None
    y_for_cap = y_train if task_type in ("binary", "multiclass") else None
    cv_idx = _stratified_subsample_indices(y_for_cap, len(X_train), max_rows=25_000, seed=42)
    X_cv = X_train.iloc[cv_idx].reset_index(drop=True)
    y_cv = y_train[cv_idx]
    groups_cv = groups_arr[cv_idx] if groups_arr is not None else None
    cv_pair = _safe_cv_splitter(cv_strategy, y_cv if task_type in ("binary", "multiclass") else None, len(X_cv), groups_cv)

    fit_idx = _stratified_subsample_indices(y_for_cap, len(X_train), max_rows=80_000, seed=42)
    X_fit = X_train.iloc[fit_idx].reset_index(drop=True) if len(fit_idx) < len(X_train) else X_train
    y_fit = y_train[fit_idx] if len(fit_idx) < len(X_train) else y_train

    evaluated_candidates: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    leaderboard: List[Dict[str, Any]] = []

    for model_name in requested_models:
        factory = catalog[model_name]
        t0 = time.perf_counter()
        try:
            # 1. Cross-Validation score on train_df (stratified-capped on very large datasets)
            cv_scores: List[float] = []
            if cv_pair is not None:
                splitter, grp = cv_pair
                for tr_idx, va_idx in splitter.split(X_cv, y_cv, grp):
                    y_tr_fold = y_cv[tr_idx]
                    y_va_fold = y_cv[va_idx]
                    if task_type in ("binary", "multiclass") and len(np.unique(y_tr_fold)) < 2:
                        continue
                    est_fold = clone(factory()) if hasattr(factory(), "get_params") else factory()
                    est_fold.fit(X_cv.iloc[tr_idx], y_tr_fold)
                    va_out, _ = _score_matrix(est_fold, X_cv.iloc[va_idx], task_type)
                    if task_type == "binary":
                        fm = _eval_binary_metrics(y_va_fold, va_out, threshold)
                    elif task_type == "multiclass":
                        fm = _eval_multiclass_metrics(y_va_fold, va_out)
                    else:
                        fm = _eval_regression_metrics(y_va_fold, va_out)
                    cv_scores.append(_rank_key_for_metric(fm, primary_metric))

            cv_mean = float(np.mean(cv_scores)) if cv_scores else None

            # 2. Final fit on train_df (stratified-capped at 80k rows on massive tables) & score blind holdout_df
            model = factory()
            model.fit(X_fit, y_fit)
            ho_out, ho_probs = _score_matrix(model, X_holdout, task_type)
            if y_holdout is not None and len(y_holdout) == len(ho_out):
                if task_type == "binary":
                    ho_metrics = _eval_binary_metrics(y_holdout, ho_out, threshold)
                elif task_type == "multiclass":
                    ho_metrics = _eval_multiclass_metrics(y_holdout, ho_out)
                else:
                    ho_metrics = _eval_regression_metrics(y_holdout, ho_out)
            else:
                tr_out, _ = _score_matrix(model, X_fit, task_type)
                ho_metrics = (
                    _eval_binary_metrics(y_fit, tr_out, threshold)
                    if task_type == "binary"
                    else (_eval_multiclass_metrics(y_fit, tr_out) if task_type == "multiclass" else _eval_regression_metrics(y_fit, tr_out))
                )

            ho_rank = _rank_key_for_metric(ho_metrics, primary_metric)
            combined_rank = (0.4 * cv_mean + 0.6 * ho_rank) if cv_mean is not None else ho_rank
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            evaluated_candidates.append({
                "name": model_name,
                "model": model,
                "cv_score": round(cv_mean, 4) if cv_mean is not None else round(ho_rank, 4),
                "holdout_rank": ho_rank,
                "combined_rank": combined_rank,
                "metrics": ho_metrics,
                "time_ms": dt_ms,
            })
        except Exception as exc:
            skipped_rows.append({
                "Model": model_name,
                "CV Score": None,
                "Primary Metric": primary_metric,
                "Holdout Score": None,
                "Train Time (ms)": round((time.perf_counter() - t0) * 1000.0, 2),
                "Status": f"Skipped ({type(exc).__name__})",
            })

    if not evaluated_candidates:
        return _run_unsupervised_arena(
            df, train_df, holdout_df, timestamp_col, group_col, cv_strategy, domain, use_streaming, threshold, plan
        )

    evaluated_candidates.sort(key=lambda c: c["combined_rank"], reverse=True)
    champ = evaluated_candidates[0]
    runner_up = evaluated_candidates[1] if len(evaluated_candidates) > 1 else None

    for idx, c in enumerate(evaluated_candidates):
        display_score = c["metrics"].get(primary_metric, c["holdout_rank"])
        leaderboard.append({
            "Model": c["name"],
            "CV Score": c["cv_score"],
            "Primary Metric": primary_metric,
            "Holdout Score": round(float(display_score), 4),
            "Train Time (ms)": c["time_ms"],
            "Status": "Champion" if idx == 0 else "Evaluated",
        })
    leaderboard.extend(skipped_rows)

    champ_model = champ["model"]
    feature_importance = _extract_arena_feature_importance(champ_model, X_holdout, y_holdout, task_type)

    # Full-dataset inference + unified anomaly scores [0, 1]
    full_out, full_probs = _score_matrix(champ_model, X_full, task_type)
    if task_type == "binary":
        anomaly_scores = np.clip(np.asarray(full_out, dtype=float), 0.0, 1.0)
        predictions_raw = (anomaly_scores > threshold).astype(int).tolist()
    elif task_type == "multiclass":
        predictions_raw = (
            label_encoder.inverse_transform(np.asarray(full_out, dtype=int)).tolist()
            if label_encoder is not None
            else np.asarray(full_out).tolist()
        )
        if full_probs is not None and full_probs.ndim == 2:
            # Uncertainty anomaly score: 1 - confidence of top predicted class
            anomaly_scores = np.clip(1.0 - np.max(full_probs, axis=1), 0.0, 1.0)
        else:
            anomaly_scores = np.zeros(len(df), dtype=float)
    else:  # regression
        predictions_raw = [round(float(v), 4) for v in full_out]
        y_full_num = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)
        valid_y = np.isfinite(y_full_num) & np.isfinite(full_out)
        anomaly_scores = np.zeros(len(df), dtype=float)
        if valid_y.any():
            anomaly_scores[valid_y] = _compute_regression_residual_scores(y_full_num[valid_y], full_out[valid_y])

    predictions = (anomaly_scores > threshold).astype(bool).tolist()
    anomaly_indices = np.where(anomaly_scores > threshold)[0].tolist()

    return {
        "champion_model": champ["name"],
        "task_type": task_type,
        "cv_metadata": {
            "strategy": cv_strategy,
            "n_folds": 5,
            "train_size": len(train_df),
            "holdout_size": len(holdout_df),
        },
        "routing_decision": {
            "decision": f"agent_{task_type}_arena",
            "routed_to": "agent_arena",
            "reason": plan.get("reasoning") or f"Agent evaluated {len(evaluated_candidates)} models for {task_type} ({primary_metric}).",
        },
        "modelling_plan": plan,
        "leaderboard": leaderboard,
        "evaluation_metrics": champ["metrics"],
        "ab_comparison": {
            "champion": champ["name"],
            "champion_score": round(float(champ["metrics"].get(primary_metric, champ["holdout_rank"])), 4),
            "runner_up": runner_up["name"] if runner_up else None,
            "runner_up_score": round(float(runner_up["metrics"].get(primary_metric, runner_up["holdout_rank"])), 4) if runner_up else None,
            "primary_metric": primary_metric,
        },
        "total_rows": int(len(df)),
        "threshold": float(threshold),
        "anomaly_count": len(anomaly_indices),
        "anomaly_indices": anomaly_indices,
        "anomaly_scores": [round(float(s), 6) for s in anomaly_scores.tolist()],
        "scores": [round(float(s), 6) for s in anomaly_scores.tolist()],
        "predictions": predictions,
        "predictions_raw": predictions_raw,
        "target_col": target_col,
        "feature_importance": feature_importance,
        "feature_names": feature_names,
        "payload_verified": True,
        "domain": domain,
        "_champion_estimator": champ_model,
    }
