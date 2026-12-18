"""Layer 1: Deterministic Validation Checks, Target Configurator & Cleaning Engine.

Provides Python/Pandas statistical calculations and deterministic verification
checks that supply evidence to the LLM and execute user-approved cleaning safely
on a working copy while preserving the original dataset untouched.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

_NON_NEGATIVE_HINTS = (
    "age",
    "price",
    "amount",
    "income",
    "salary",
    "cost",
    "revenue",
    "quantity",
    "qty",
    "count",
    "duration",
    "distance",
    "weight",
    "height",
)

_LEAKAGE_HINTS = (
    "pred",
    "prediction",
    "predicted",
    "leak",
    "post_outcome",
    "ground_truth",
    "anomaly_score",
)

_BINARY_TOKENS = {
    "0", "1", "true", "false", "yes", "no", "y", "n", "0.0", "1.0",
    "confirmed", "false positive", "positive", "negative", "anomaly", "normal",
    "attack", "malicious", "intrusion",
    "pass", "fail", "fraud", "legit", "fault", "healthy", "present", "absent",
    "malignant", "benign",
}


def is_id_like_column(col_name: Any, series: Optional[pd.Series] = None) -> bool:
    """Return True if a column looks like a row/entity identifier rather than a target."""
    col_l = re.sub(r"\s+", "_", str(col_name).strip().lower())
    if col_l in {"id", "row_id", "index", "idx", "kepid", "uid", "uuid", "record_id"}:
        return True
    if col_l.endswith(("_id", "_nr", "_idx", "_uuid")) or col_l.startswith(("id_", "record_#")):
        return True
    if series is not None and len(series) >= 10:
        non_null = series.dropna()
        if len(non_null) == len(series) and non_null.nunique() == len(series):
            if pd.api.types.is_integer_dtype(series):
                diffs = np.diff(series.to_numpy(dtype=np.int64))
                if diffs.size > 0 and np.all(diffs == 1):
                    return True
    return False


def infer_column_task_type(series: pd.Series) -> str:
    """Infer whether a single target column is binary, multi-class, continuous, or constant."""
    non_null = series.dropna()
    n_unique = int(non_null.nunique())
    if n_unique <= 1:
        return "constant"
    if n_unique == 2:
        return "binary"
    if pd.api.types.is_bool_dtype(non_null):
        return "binary"
    if pd.api.types.is_numeric_dtype(non_null):
        vals = pd.to_numeric(non_null, errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size > 0 and pd.api.types.is_float_dtype(non_null):
            if not np.allclose(vals, np.round(vals)):
                return "continuous"
        if n_unique > min(20, max(5, int(len(non_null) * 0.25))):
            return "continuous"
        return "multi-class"
    if n_unique <= 30:
        return "multi-class"
    return "high-cardinality-text"


def configure_targets(
    df: pd.DataFrame,
    target_cols: Optional[Iterable[str]] = None,
    target_col: Optional[str] = None,
    unsupervised: bool = False,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    manual_override: bool = False,
) -> Dict[str, Any]:
    """Validate and configure single, multiple, or unsupervised target selections.

    Supports:
    - Unsupervised (0 targets)
    - Univariate (1 target)
    - Bivariate (2 targets)
    - Multivariate (>2 targets)
    While exposing ``primary_target_col`` for backward compatibility.
    """
    selected: List[str] = []
    if not unsupervised:
        if target_cols is not None:
            for item in target_cols:
                raw_s = str(item)
                s = raw_s if raw_s in df.columns else raw_s.strip()
                if s and s != "__UNSUPERVISED__":
                    selected.append(s)
        elif target_col and str(target_col).strip() and str(target_col).strip() != "__UNSUPERVISED__":
            raw_t = str(target_col)
            selected = [raw_t if raw_t in df.columns else raw_t.strip()]

    # Deduplicate while preserving order
    dedup_selected: List[str] = []
    duplicate_selections: List[str] = []
    for c in selected:
        if c not in dedup_selected:
            dedup_selected.append(c)
        else:
            duplicate_selections.append(c)

    missing_cols = [c for c in dedup_selected if c not in df.columns]
    valid_cols = [c for c in dedup_selected if c in df.columns]

    errors: List[str] = []
    warnings: List[str] = []
    conflicts: List[str] = []
    target_details: List[Dict[str, Any]] = []

    if duplicate_selections:
        warnings.append(f"Duplicate target selections ignored: {duplicate_selections}.")

    if missing_cols:
        errors.append(
            f"Selected target column(s) do not exist in the dataset: {missing_cols}."
        )

    for col in valid_cols:
        col_obj = df[col]
        if isinstance(col_obj, pd.DataFrame):
            col_obj = col_obj.iloc[:, 0]
            warnings.append(f"Target column '{col}' appears multiple times in dataset headers.")
        t_type = infer_column_task_type(col_obj)
        n_missing = int(col_obj.isna().sum())
        n_unique = int(col_obj.dropna().nunique())

        target_details.append(
            {
                "column": col,
                "dtype": str(col_obj.dtype),
                "inferred_task": t_type,
                "missing_count": n_missing,
                "unique_count": n_unique,
            }
        )

        if timestamp_col and col == timestamp_col:
            conflicts.append(
                f"Conflict: '{col}' is selected as both a target column and the timestamp column."
            )
        if group_col and col == group_col:
            conflicts.append(
                f"Conflict: '{col}' is selected as both a target column and the group/ID column."
            )
        if t_type == "constant":
            errors.append(
                f"Target column '{col}' has {n_unique} unique value(s) (constant) and cannot separate anomalies from normal records."
            )
        if is_id_like_column(col, col_obj):
            warnings.append(
                f"Target column '{col}' looks like an identifier column ({n_unique} unique values); training on an ID will not generalize."
            )
        if t_type == "high-cardinality-text":
            warnings.append(
                f"Target column '{col}' has {n_unique} distinct text categories; this may be free text rather than a clean target."
            )
        if n_missing > 0:
            warnings.append(
                f"Target column '{col}' contains {n_missing} missing value(s) ({n_missing / max(len(df), 1):.1%})."
            )
        if t_type == "binary":
            counts = col_obj.dropna().value_counts()
            if len(counts) == 2 and counts.min() < max(5, int(len(df) * 0.01)):
                warnings.append(
                    f"Target column '{col}' is heavily imbalanced (minority count={int(counts.min())})."
                )

    errors.extend(conflicts)

    n_targets = len(valid_cols)
    if missing_cols and n_targets == 0:
        config_type = "invalid"
        detected_target_type = "unknown"
        consequences = "Invalid target selection: specified column(s) were not found in the dataset."
    elif unsupervised or n_targets == 0:
        config_type = "unsupervised"
        detected_target_type = "unsupervised"
        consequences = (
            "Unsupervised mode active: no target column will be used. Downstream anomaly detection "
            "models (e.g., IsolationForest / AdaptiveBaseline) will detect structural and statistical "
            "outliers without ground-truth labels."
        )
    elif n_targets == 1:
        config_type = "univariate"
        detected_target_type = target_details[0]["inferred_task"] if target_details else "unknown"
        consequences = (
            f"Univariate supervised configuration targeting '{valid_cols[0]}' "
            f"(inferred type: {detected_target_type}). Downstream EDA, leakage checks, and "
            "supervised models will evaluate against this single target."
        )
    elif n_targets == 2:
        config_type = "bivariate"
        tasks = [d["inferred_task"] for d in target_details]
        detected_target_type = tasks[0] if len(set(tasks)) == 1 else "multivariate"
        if len(set(tasks)) > 1:
            warnings.append(
                f"Bivariate targets {valid_cols} mix task types ({tasks}); downstream single-target modelling will use primary target '{valid_cols[0]}'."
            )
        consequences = (
            f"Bivariate configuration with 2 targets {valid_cols}. Validation checks both targets "
            f"for quality, leakage, and joint suitability. For backward compatibility with single-target "
            f"downstream Layers 2-5, '{valid_cols[0]}' is exposed as primary `target_col`."
        )
    else:
        config_type = "multivariate"
        tasks = [d["inferred_task"] for d in target_details]
        detected_target_type = "multivariate"
        if len(set(tasks)) > 1:
            warnings.append(
                f"Multivariate targets {valid_cols} mix task types ({tasks})."
            )
        consequences = (
            f"Multivariate configuration with {n_targets} targets {valid_cols}. Validation evaluates all "
            f"selected targets; downstream single-target Layers 2-5 receive primary `target_col='{valid_cols[0]}'` "
            "for backward compatibility."
        )

    return {
        "valid": len(errors) == 0,
        "config_type": config_type,
        "unsupervised": config_type == "unsupervised",
        "manual_override": bool(manual_override),
        "target_cols": valid_cols,
        "requested_target_cols": dedup_selected,
        "primary_target_col": valid_cols[0] if valid_cols else None,
        "detected_target_type": detected_target_type,
        "target_details": target_details,
        "missing_columns": missing_cols,
        "conflicts": conflicts,
        "errors": errors,
        "warnings": warnings,
        "consequences": consequences,
    }


def run_deterministic_checks(
    df: pd.DataFrame,
    target_cols: Optional[List[str]] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic Python/Pandas quality and schema checks across the dataset.

    Returns structured findings with concrete Python-calculated evidence, plus
    compact deterministic target/timestamp/group fallback candidates.
    """
    n_rows, n_cols = df.shape
    target_set = set(target_cols or [])
    findings: List[Dict[str, Any]] = []
    cleaning_candidates: List[Dict[str, Any]] = []

    def _add_finding(
        fid: str,
        title: str,
        category: str,
        severity: str,
        columns: List[str],
        what: str,
        why_detected: str,
        why_matters: str,
        evidence: Dict[str, Any],
        recommended_action: str,
        if_ignored: str,
    ) -> None:
        findings.append(
            {
                "id": fid,
                "title": title,
                "category": category,
                "severity": severity,  # "error" | "warning" | "observation"
                "affected_columns": columns,
                "source": "deterministic_python",
                "what_was_detected": what,
                "why_detected": why_detected,
                "why_it_matters": why_matters,
                "evidence": evidence,
                "recommended_action": recommended_action,
                "if_ignored": if_ignored,
            }
        )

    if n_rows == 0 or n_cols == 0:
        _add_finding(
            "empty_dataset",
            "Empty Dataset",
            "schema",
            "error",
            [],
            f"Dataset has {n_rows} rows and {n_cols} columns.",
            "Row or column count is zero.",
            "No validation, analysis, or anomaly modelling can run on an empty table.",
            {"row_count": n_rows, "column_count": n_cols},
            "Upload a non-empty dataset with header columns and data rows.",
            "Pipeline execution must halt safely.",
        )
        return {
            "findings": findings,
            "cleaning_candidates": cleaning_candidates,
            "stats": {"row_count": n_rows, "column_count": n_cols},
        }

    # 1. Duplicate column names
    col_names = [str(c) for c in df.columns]
    dup_cols: List[str] = []
    seen_cols: Dict[str, int] = {}
    for c in col_names:
        seen_cols[c] = seen_cols.get(c, 0) + 1
        if seen_cols[c] == 2:
            dup_cols.append(c)
    if dup_cols:
        _add_finding(
            "duplicate_columns",
            "Duplicate Column Names",
            "schema",
            "error",
            dup_cols,
            f"Found duplicate column header(s): {dup_cols}.",
            "Two or more columns share the exact same column name.",
            "Selecting df[col] in Pandas returns a multi-column DataFrame instead of a Series, causing subtle crashes downstream.",
            {"duplicate_column_names": dup_cols},
            "Rename duplicate columns uniquely (e.g. col__dup1).",
            "Downstream feature engineering or model training may fail with shape errors.",
        )
        cleaning_candidates.append(
            {
                "action_id": "clean_dedup_cols",
                "action_type": "deduplicate_columns",
                "target_columns": dup_cols,
                "strategy": "suffix_dup",
                "reason": "Duplicate column headers break column-wise indexing.",
                "why_recommended": "Makes every column uniquely addressable without losing data.",
                "if_ignored": "Pandas indexing errors in EDA and modelling.",
                "estimated_affected_count": len(dup_cols),
                "destructive": False,
            }
        )

    # 2. Duplicate rows
    try:
        dup_row_mask = df.duplicated() if not dup_cols else pd.Series(False, index=df.index)
        dup_row_count = int(dup_row_mask.sum())
    except Exception:
        dup_row_count = 0
    if dup_row_count > 0:
        dup_pct = round((dup_row_count / n_rows) * 100, 2)
        sev = "warning"
        _add_finding(
            "duplicate_rows",
            "Duplicate Records Detected",
            "duplicates",
            sev,
            [],
            f"Detected {dup_row_count} exact duplicate row(s) ({dup_pct}% of dataset).",
            "Multiple rows have identical values across every column.",
            "Duplicate rows can bias summary statistics, inflate model accuracy via train/test leakage, and distort anomaly rates.",
            {"duplicate_row_count": dup_row_count, "duplicate_pct": dup_pct},
            "Review whether duplicates represent repeated events or ingestion errors, then approve deduplication if appropriate.",
            "Models may overfit repeated rows or leak identical records into validation splits.",
        )
        cleaning_candidates.append(
            {
                "action_id": "clean_drop_duplicates",
                "action_type": "drop_duplicates",
                "target_columns": [],
                "strategy": "keep_first",
                "reason": f"Remove {dup_row_count} exact duplicate row(s).",
                "why_recommended": "Prevents identical records from skewing distributions and leaking across CV folds.",
                "if_ignored": "Biased metrics and inflated anomaly or normal counts.",
                "estimated_affected_count": dup_row_count,
                "destructive": True,
            }
        )

    # 3. Per-column deterministic checks
    inf_cols: List[str] = []
    total_inf = 0
    missing_cols_info: Dict[str, int] = {}
    outlier_summary: Dict[str, int] = {}
    constant_cols: List[str] = []
    near_constant_cols: List[str] = []

    for idx in range(n_cols):
        col = col_names[idx]
        s = df.iloc[:, idx]
        miss_cnt = int(s.isna().sum())
        if miss_cnt > 0:
            missing_cols_info[col] = miss_cnt
            miss_pct = round((miss_cnt / n_rows) * 100, 2)
            sev = "error" if (col in target_set and miss_pct >= 80) else "warning"
            strategy = "mode" if col in target_set else ("median" if pd.api.types.is_numeric_dtype(s) else "constant_unknown")
            _add_finding(
                f"missing_{idx}_{col}",
                f"Missing Values in '{col}'",
                "missing_values",
                sev,
                [col],
                f"Column '{col}' has {miss_cnt} missing value(s) ({miss_pct}%).",
                "Null / NaN entries were counted across all rows.",
                "Many ML estimators cannot train with NaNs and missing target labels cannot be supervised.",
                {"column": col, "missing_count": miss_cnt, "missing_pct": miss_pct},
                f"Impute missing values using '{strategy}' (or drop rows if target is missing).",
                "Downstream models may drop rows unpredictably or raise ValueError on NaN inputs.",
            )
            cleaning_candidates.append(
                {
                    "action_id": f"clean_missing_{idx}",
                    "action_type": "impute_missing",
                    "target_columns": [col],
                    "strategy": strategy,
                    "reason": f"Fill {miss_cnt} missing value(s) in '{col}' using {strategy}.",
                    "why_recommended": f"Preserves all {n_rows} rows while making '{col}' safe for numeric/categorical models.",
                    "if_ignored": "Missing values can cause downstream model crashes or dropped rows.",
                    "estimated_affected_count": miss_cnt,
                    "destructive": False,
                }
            )

        non_null = s.dropna()
        n_uniq = int(non_null.nunique()) if len(non_null) > 0 else 0

        # Constant / near-constant
        if n_uniq <= 1 and n_rows > 1:
            constant_cols.append(col)
            _add_finding(
                f"constant_{idx}_{col}",
                f"Constant Column '{col}'",
                "constant_column",
                "error" if col in target_set else "warning",
                [col],
                f"Column '{col}' contains only {n_uniq} unique non-null value(s).",
                "Zero variance across all non-missing rows.",
                "Constant columns carry zero predictive signal and can divide by zero in scaling/correlation.",
                {"column": col, "unique_count": n_uniq},
                "Keep for audit or approve dropping this zero-variance column before modelling.",
                "Adds noise/zero-division risk in normalization and feature engineering.",
            )
            if col not in target_set:
                cleaning_candidates.append(
                    {
                        "action_id": f"clean_drop_const_{idx}",
                        "action_type": "drop_columns",
                        "target_columns": [col],
                        "strategy": "drop_constant",
                        "reason": f"Drop constant zero-variance column '{col}'.",
                        "why_recommended": "Removes uninformative column that cannot help anomaly detection.",
                        "if_ignored": "Wasted compute and potential zero-variance warnings in Layer 2.",
                        "estimated_affected_count": n_rows,
                        "destructive": True,
                    }
                )
        elif len(non_null) >= 20:
            top_ratio = float(non_null.value_counts().iloc[0] / len(non_null))
            if top_ratio >= 0.99:
                near_constant_cols.append(col)
                _add_finding(
                    f"near_constant_{idx}_{col}",
                    f"Near-Constant Column '{col}'",
                    "constant_column",
                    "observation",
                    [col],
                    f"Column '{col}' has a single value accounting for {top_ratio:.1%} of rows.",
                    "Dominant value frequency exceeds 99%.",
                    "Near-constant features may still hold rare anomaly signals, so verify before removing.",
                    {"column": col, "dominant_ratio": round(top_ratio, 4), "unique_count": n_uniq},
                    "Inspect rare values—do not drop blindly if the 1% minority represents anomalies.",
                    "Low variance in normal splits, though harmless if handled by tree models.",
                )

        # Numeric checks: inf, invalid negative values, IQR outliers
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            inf_cnt = int(np.isinf(arr).sum())
            if inf_cnt > 0:
                inf_cols.append(col)
                total_inf += inf_cnt
                _add_finding(
                    f"inf_{idx}_{col}",
                    f"Infinite Values in '{col}'",
                    "invalid_values",
                    "error",
                    [col],
                    f"Column '{col}' contains {inf_cnt} +/-inf value(s).",
                    "np.isinf detected non-finite floating-point values.",
                    "Infinite values break scalers, mean/std calculations, and scikit-learn estimators.",
                    {"column": col, "inf_count": inf_cnt},
                    "Replace +/-inf with NaN and impute with median.",
                    "Layer 2/3 numerical pipelines will fail or produce NaN outputs.",
                )
                cleaning_candidates.append(
                    {
                        "action_id": f"clean_inf_{idx}",
                        "action_type": "replace_inf",
                        "target_columns": [col],
                        "strategy": "replace_with_median",
                        "reason": f"Replace {inf_cnt} infinite value(s) in '{col}' with median.",
                        "why_recommended": "Restores finite numeric bounds required by ML algorithms.",
                        "if_ignored": "Mathematical overflow / estimator ValueError.",
                        "estimated_affected_count": inf_cnt,
                        "destructive": False,
                    }
                )

            finite = arr[np.isfinite(arr)]
            if finite.size >= 10 and n_uniq > 2 and col not in target_set:
                q1, q3 = np.percentile(finite, [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    out_cnt = int(((finite < lower) | (finite > upper)).sum())
                    if out_cnt > 0:
                        outlier_summary[col] = out_cnt
                        out_pct = round((out_cnt / len(finite)) * 100, 2)
                        _add_finding(
                            f"outliers_{idx}_{col}",
                            f"Statistical Outliers in '{col}'",
                            "outliers",
                            "observation" if out_pct <= 10 else "warning",
                            [col],
                            f"Column '{col}' has {out_cnt} value(s) ({out_pct}%) outside IQR bounds [{lower:.3g}, {upper:.3g}].",
                            "Computed 1.5 * IQR fence on finite numeric values.",
                            "In anomaly detection, extreme values are often legitimate anomaly signals rather than data-entry errors.",
                            {
                                "column": col,
                                "outlier_count": out_cnt,
                                "outlier_pct": out_pct,
                                "iqr_lower": round(float(lower), 4),
                                "iqr_upper": round(float(upper), 4),
                            },
                            "Review domain context before clipping; preserve extreme values if they represent anomalies you want to detect.",
                            "Leaving true anomalies unclipped is usually desired; leaving sensor glitches unclipped can skew linear scalers.",
                        )
                        if out_pct > 5:
                            cleaning_candidates.append(
                                {
                                    "action_id": f"clean_outliers_{idx}",
                                    "action_type": "handle_outliers",
                                    "target_columns": [col],
                                    "strategy": "flag_only",
                                    "reason": f"Add outlier flag column for '{col}' ({out_cnt} extreme values) without overwriting raw values.",
                                    "why_recommended": "Preserves potential anomaly signals while surfacing extreme points explicitly.",
                                    "if_ignored": "Outliers remain unflagged in raw feature space.",
                                    "estimated_affected_count": out_cnt,
                                    "destructive": False,
                                }
                            )

            # Domain-semantic invalid values (e.g. negative age/price/quantity)
            col_low = col.lower()
            if finite.size > 0 and any(tok in col_low.split("_") or col_low == tok for tok in _NON_NEGATIVE_HINTS):
                neg_cnt = int((finite < 0).sum())
                if neg_cnt > 0:
                    _add_finding(
                        f"negative_{idx}_{col}",
                        f"Negative Values in Non-Negative Column '{col}'",
                        "invalid_values",
                        "warning",
                        [col],
                        f"Column '{col}' has {neg_cnt} negative value(s) (min={float(np.min(finite)):.3g}).",
                        "Column name indicates a physically non-negative quantity, yet values < 0 exist.",
                        "Negative values may indicate refunds, deltas, normalized data, sentinel codes, or corrupted records.",
                        {"column": col, "negative_count": neg_cnt, "min": float(np.min(finite))},
                        "Inspect whether negative values represent signed deltas/sentinels or require cleaning.",
                        "Unverified negative entries can skew distributions and anomaly thresholds.",
                    )
            if "age" in col_low.split("_") and finite.size > 0:
                too_old = int((finite > 130).sum())
                if too_old > 0:
                    _add_finding(
                        f"age_range_{idx}_{col}",
                        f"Implausible Age Values in '{col}'",
                        "invalid_values",
                        "warning",
                        [col],
                        f"Column '{col}' has {too_old} value(s) above 130 (max={float(np.max(finite)):.3g}).",
                        "Human age above 130 exceeds plausible biological bounds.",
                        "Implausible values may indicate unit mismatches (e.g. months) or corrupted records.",
                        {"column": col, "count_gt_130": too_old, "max": float(np.max(finite))},
                        "Verify units or cap/clean implausible values.",
                        "Skews averages and may trigger false-positive anomalies.",
                    )

        # Object / string checks: mixed types, numeric-as-string, datetime-as-string, categorical inconsistencies
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            if not non_null.empty:
                py_types = {type(v).__name__ for v in non_null.head(500)}
                if len(py_types) > 1:
                    _add_finding(
                        f"mixed_type_{idx}_{col}",
                        f"Mixed Python Types in '{col}'",
                        "data_types",
                        "warning",
                        [col],
                        f"Column '{col}' mixes Python types {sorted(py_types)}.",
                        "Different value types coexist inside an object column.",
                        "Mixed types can cause sorting, serialization, and encoding failures.",
                        {"column": col, "detected_types": sorted(py_types)},
                        "Convert column to a uniform type (numeric, datetime, or string).",
                        "Parquet export or categorical encoding may raise TypeError.",
                    )

                str_vals = non_null.astype(str)
                stripped = str_vals.str.strip()
                sample_s = stripped.head(200)

                # Numeric stored as string
                cleaned_num = sample_s.str.replace(r"[,$]", "", regex=True)
                num_ratio = float(pd.to_numeric(cleaned_num, errors="coerce").notna().mean())
                if num_ratio >= 0.8:
                    non_num_cnt = int(pd.to_numeric(stripped.str.replace(r"[,$]", "", regex=True), errors="coerce").isna().sum())
                    _add_finding(
                        f"numeric_str_{idx}_{col}",
                        f"Numeric Values Stored as Text in '{col}'",
                        "data_types",
                        "warning",
                        [col],
                        f"Column '{col}' has object/string dtype, but {num_ratio:.0%} of sampled values parse as numbers ({non_num_cnt} non-numeric entries).",
                        "Numeric parsing succeeded on >= 80% of sampled values.",
                        "Numeric columns stored as strings cannot be used in math, correlations, or numeric anomaly models.",
                        {"column": col, "numeric_parse_ratio": round(num_ratio, 3), "unparseable_count": non_num_cnt},
                        "Cast column to numeric (coercing invalid tokens to NaN).",
                        "Column will be treated as text/categorical and ignored or mis-encoded by models.",
                    )
                    cleaning_candidates.append(
                        {
                            "action_id": f"clean_cast_num_{idx}",
                            "action_type": "cast_dtype",
                            "target_columns": [col],
                            "strategy": "to_numeric",
                            "reason": f"Convert '{col}' from text to numeric dtype.",
                            "why_recommended": "Unlocks numeric statistics, correlations, and ML modelling.",
                            "if_ignored": "Numeric feature excluded from quantitative modelling.",
                            "estimated_affected_count": int(len(non_null)),
                            "destructive": False,
                        }
                    )
                else:
                    # Datetime inconsistencies in string columns
                    dt_parsed = pd.to_datetime(sample_s, errors="coerce", format="mixed")
                    dt_ratio = float(dt_parsed.notna().mean())
                    is_ts_named = col == timestamp_col or any(
                        kw in col.lower() for kw in ("time", "date", "timestamp", "created_at", "updated_at")
                    )
                    if dt_ratio >= 0.5 or (is_ts_named and dt_ratio > 0):
                        full_dt = pd.to_datetime(stripped, errors="coerce", format="mixed")
                        bad_dt = int(full_dt.isna().sum())
                        if bad_dt > 0 or not pd.api.types.is_datetime64_any_dtype(s):
                            sev = "warning"
                            _add_finding(
                                f"datetime_{idx}_{col}",
                                f"Datetime Format / Type Inconsistency in '{col}'",
                                "datetime",
                                sev,
                                [col],
                                f"Column '{col}' contains {dt_ratio:.0%} parseable dates with {bad_dt} unparseable value(s).",
                                "Checked datetime parsing across non-null string entries.",
                                "Unparsed or string timestamps prevent chronological train/test splits and time-series CV.",
                                {"column": col, "valid_date_ratio": round(dt_ratio, 3), "invalid_date_count": bad_dt},
                                "Parse column to standard datetime64 dtype.",
                                "Chronological sorting and TimeSeriesSplit may misorder or fail.",
                            )
                            if dt_ratio >= 0.7:
                                cleaning_candidates.append(
                                    {
                                        "action_id": f"clean_cast_dt_{idx}",
                                        "action_type": "cast_dtype",
                                        "target_columns": [col],
                                        "strategy": "to_datetime",
                                        "reason": f"Parse '{col}' strings into standardized datetime64.",
                                        "why_recommended": "Enables chronological ordering and datetime validation.",
                                        "if_ignored": "Time-based splits treat timestamps lexicographically or fail.",
                                        "estimated_affected_count": int(len(non_null)),
                                        "destructive": False,
                                    }
                                )
                    elif n_uniq <= 50:
                        # Categorical whitespace / casing inconsistency
                        norm = stripped.str.lower()
                        n_raw_uniq = int(str_vals.nunique())
                        n_norm_uniq = int(norm.nunique())
                        if n_norm_uniq < n_raw_uniq:
                            variants_merged = n_raw_uniq - n_norm_uniq
                            _add_finding(
                                f"cat_inconsistent_{idx}_{col}",
                                f"Inconsistent Categorical Formatting in '{col}'",
                                "categorical",
                                "warning",
                                [col],
                                f"Column '{col}' has {n_raw_uniq} raw categories that collapse to {n_norm_uniq} after trimming whitespace and normalizing case.",
                                "Detected duplicate category labels differing only by whitespace or capitalization.",
                                "Split categories dilute group counts and create spurious extra one-hot features.",
                                {"column": col, "raw_unique": n_raw_uniq, "normalized_unique": n_norm_uniq},
                                "Standardize categorical casing and strip whitespace.",
                                "Same category is treated as multiple separate classes/groups.",
                            )
                            cleaning_candidates.append(
                                {
                                    "action_id": f"clean_cat_{idx}",
                                    "action_type": "standardize_categorical",
                                    "target_columns": [col],
                                    "strategy": "strip_canonical_case",
                                    "reason": f"Trim whitespace and standardize {variants_merged} inconsistent category variant(s) in '{col}'.",
                                    "why_recommended": "Merges duplicate labels like 'Fraud' and 'fraud ' cleanly.",
                                    "if_ignored": "Inflated category cardinality and inconsistent target labels.",
                                    "estimated_affected_count": int(len(non_null)),
                                    "destructive": False,
                                }
                            )

        # Datetime column monotonicity check
        if pd.api.types.is_datetime64_any_dtype(s) or col == timestamp_col:
            parsed_ts = s if pd.api.types.is_datetime64_any_dtype(s) else pd.to_datetime(s, errors="coerce", format="mixed")
            valid_ts = parsed_ts.dropna()
            if len(valid_ts) >= 3 and not valid_ts.is_monotonic_increasing:
                _add_finding(
                    f"ts_unsorted_{idx}_{col}",
                    f"Non-Monotonic Timestamps in '{col}'",
                    "datetime",
                    "observation",
                    [col],
                    f"Timestamp column '{col}' is not sorted in chronological order.",
                    "Checked monotonic increasing order across non-null timestamps.",
                    "Rolling windows and chronological splits assume time order (Layer 3 sorts before splitting, but raw sequence checks should note this).",
                    {"column": col, "is_monotonic_increasing": False},
                    "Sort by timestamp before streaming or rolling-window baseline evaluation.",
                    "Rolling features computed prior to sorting may mix future and past records.",
                )

        # Potential leakage or ID column warnings
        col_low = col.lower()
        if col not in target_set and is_id_like_column(col, s):
            _add_finding(
                f"id_col_{idx}_{col}",
                f"Identifier Column Detected: '{col}'",
                "irrelevant_or_id",
                "observation",
                [col],
                f"Column '{col}' appears to be a record/entity identifier.",
                "Column name or strictly monotonic unique integers match identifier patterns.",
                "Identifiers should not be used as predictive targets or raw numeric features (though useful as GroupKFold IDs).",
                {"column": col, "unique_count": n_uniq},
                "Exclude from target candidates and model feature matrix.",
                "Models may memorize IDs instead of learning real anomaly patterns.",
            )
        elif col not in target_set and any(lk in col_low for lk in _LEAKAGE_HINTS):
            _add_finding(
                f"leak_hint_{idx}_{col}",
                f"Potential Target Leakage Column: '{col}'",
                "leakage",
                "warning",
                [col],
                f"Column '{col}' has a name suggesting a post-outcome score or prediction.",
                "Column name matches known leakage keyword hints.",
                "Including outcome proxies or scores as input features causes unrealistically high validation metrics that fail in production.",
                {"column": col},
                "Verify whether this column is available at prediction time; drop before training if it leaks the label.",
                "Artificially inflated ROC-AUC/F1 during evaluation.",
            )

    # Numeric correlation leakage check against numeric targets
    for t_col in target_cols or []:
        if t_col in df.columns and pd.api.types.is_numeric_dtype(df[t_col]):
            t_num = pd.to_numeric(df[t_col], errors="coerce")
            for idx in range(n_cols):
                col = col_names[idx]
                if col == t_col:
                    continue
                s = df.iloc[:, idx]
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique(dropna=True) > 1:
                    s_num = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
                    t_clean = t_num.replace([np.inf, -np.inf], np.nan)
                    if s_num.dropna().nunique() > 1 and t_clean.dropna().nunique() > 1:
                        corr = abs(float(s_num.corr(t_clean)))
                    else:
                        corr = float("nan")
                    if np.isfinite(corr) and corr >= 0.98:
                        _add_finding(
                            f"corr_leak_{idx}_{col}",
                            f"High Correlation Leakage Risk: '{col}' vs '{t_col}'",
                            "leakage",
                            "warning",
                            [col, t_col],
                            f"Feature '{col}' has |Pearson r| = {corr:.4f} with target '{t_col}'.",
                            "Computed pairwise Pearson correlation >= 0.98.",
                            "Near-identical correlation with the target often indicates duplicate target encoding or data leakage.",
                            {"feature": col, "target": t_col, "abs_pearson_r": round(corr, 4)},
                            "Inspect whether this column is derived from the target and remove if leaked.",
                            "Model performance estimates may be invalid due to target leakage.",
                        )

    return {
        "findings": findings,
        "cleaning_candidates": cleaning_candidates,
        "stats": {
            "row_count": n_rows,
            "column_count": n_cols,
            "duplicate_columns": dup_cols,
            "duplicate_rows": dup_row_count,
            "missing_columns": missing_cols_info,
            "infinite_columns": inf_cols,
            "total_infinite_values": total_inf,
            "constant_columns": constant_cols,
            "near_constant_columns": near_constant_cols,
            "outlier_counts": outlier_summary,
        },
    }


def detect_fallback_roles(df: pd.DataFrame) -> Dict[str, Any]:
    """Deterministic fallback role detector used ONLY when LLM is unavailable."""
    n_rows = len(df)
    preferred_targets = (
        "target", "anomaly", "is_anomaly", "anomaly_flag", "label",
        "fraud", "is_fraud", "fault", "disposition", "koi_disposition",
        "normal/attack", "attack_type", "attack", "class",
        "outcome", "churn", "default", "diagnosis", "diabetic", "diabetes",
    )
    suggested_targets: List[Dict[str, Any]] = []
    non_targets: List[Dict[str, Any]] = []

    for pref in preferred_targets:
        for idx, col in enumerate(df.columns):
            if str(col).strip().lower() == pref:
                s = df.iloc[:, idx]
                if s.dropna().nunique() >= 2:
                    suggested_targets.append(
                        {
                            "column": str(col),
                            "task_type": infer_column_task_type(s),
                            "confidence": "high",
                            "suitability_reason": (
                                f"Column name '{col}' matches standard anomaly/target naming ({s.dropna().nunique()} distinct values)."
                            ),
                        }
                    )

    if not suggested_targets and len(df.columns) > 0:
        scan_order = [len(df.columns) - 1, *range(len(df.columns) - 1)]
        for idx in scan_order:
            col = df.columns[idx]
            s = df.iloc[:, idx]
            if is_id_like_column(col, s):
                non_targets.append({"column": str(col), "reason_not_target": "Identifier column."})
                continue
            clean_vals = {str(x).strip().lower() for x in s.dropna().unique() if str(x).strip() != ""}
            if len(clean_vals) == 2 and clean_vals.issubset(_BINARY_TOKENS):
                suggested_targets.append(
                    {
                        "column": str(col),
                        "task_type": "binary",
                        "confidence": "medium",
                        "suitability_reason": (
                            f"Binary column '{col}' contains standard class/flag tokens."
                        ),
                    }
                )
                break

    for idx, col in enumerate(df.columns):
        s = df.iloc[:, idx]
        col_str = str(col)
        if any(t["column"] == col_str for t in suggested_targets):
            continue
        if is_id_like_column(col_str, s):
            if not any(nt["column"] == col_str for nt in non_targets):
                non_targets.append({"column": col_str, "reason_not_target": "Row or entity identifier."})
        elif s.dropna().nunique() <= 1:
            non_targets.append({"column": col_str, "reason_not_target": "Constant column (zero variance)."})

    detected_ts: Optional[str] = None
    duration_hints = (
        "service time", "service_time", "absenteeism time", "lead time",
        "wait time", "response time", "in hours", "duration", "elapsed",
    )
    exact_ts = {"time", "date", "ts", "dt", "step", "cycle"}
    ts_kws = ("timestamp", "datetime", "created_at", "updated_at", "event_time", "time_in_cycles", "cycle", "epoch", "date")
    for idx, col in enumerate(df.columns):
        s = df.iloc[:, idx]
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            detected_ts = str(col)
            break
        col_lower = str(col).strip().lower()
        if any(d in col_lower for d in duration_hints):
            continue
        if col_lower in exact_ts or any(kw in col_lower for kw in ts_kws) or col_lower.endswith(("_time", "_date", "_ts", "_dt")):
            if pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
                detected_ts = str(col)
                break
            sample = s.dropna().astype(str).head(50)
            if not sample.empty and float(pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()) >= 0.8:
                detected_ts = str(col)
                break

    detected_grp: Optional[str] = None
    target_names = {t["column"] for t in suggested_targets}
    for idx, col in enumerate(df.columns):
        col_str = str(col)
        if col_str in target_names or col_str == detected_ts:
            continue
        col_lower = col_str.lower()
        if any(kw in col_lower for kw in ("device_id", "group", "machine_id", "user_id", "cell_id", "unit_nr", "engine_id", "device", "member")):
            if df.iloc[:, idx].nunique() < max(n_rows * 0.5, 2):
                detected_grp = col_str
                break

    return {
        "recommended_mode": "univariate" if len(suggested_targets) == 1 else ("bivariate" if len(suggested_targets) == 2 else ("multivariate" if len(suggested_targets) > 2 else "unsupervised")),
        "suggested_targets": suggested_targets,
        "non_target_columns": non_targets,
        "detected_timestamp_col": detected_ts,
        "detected_group_col": detected_grp,
    }


def apply_approved_cleaning(
    df_original: pd.DataFrame,
    recommendations: List[Dict[str, Any]],
    approved_action_ids: Optional[Iterable[str]] = None,
    rejected_action_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Apply ONLY user-approved cleaning actions onto a working copy of ``df_original``.

    Never mutates ``df_original``. Rejects or leaves pending all unapproved actions,
    tracks affected row/value counts, and handles failures safely per action.
    """
    working_df = df_original.copy(deep=True)
    approved_set = set(approved_action_ids or [])
    rejected_set = set(rejected_action_ids or [])

    applied_actions: List[Dict[str, Any]] = []
    rejected_actions: List[Dict[str, Any]] = []
    pending_actions: List[Dict[str, Any]] = []
    failed_actions: List[Dict[str, Any]] = []
    total_affected = 0

    for rec in recommendations:
        aid = str(rec.get("action_id", ""))
        atype = str(rec.get("action_type", ""))
        cols = [str(c) for c in (rec.get("target_columns") or [])]
        strategy = str(rec.get("strategy", ""))

        if aid in rejected_set:
            entry = {**rec, "status": "rejected", "records_or_values_affected": 0}
            rejected_actions.append(entry)
            continue

        if aid not in approved_set:
            entry = {**rec, "status": "pending_approval", "records_or_values_affected": 0}
            pending_actions.append(entry)
            continue

        try:
            affected = 0
            detail = ""
            if atype == "deduplicate_columns":
                seen: Dict[str, int] = {}
                new_cols: List[str] = []
                for c in working_df.columns:
                    name = str(c)
                    seen[name] = seen.get(name, 0) + 1
                    if seen[name] == 1:
                        new_cols.append(name)
                    else:
                        new_cols.append(f"{name}__dup{seen[name] - 1}")
                        affected += 1
                working_df.columns = new_cols
                detail = f"Renamed {affected} duplicate column header(s)."

            elif atype == "drop_duplicates":
                before = len(working_df)
                working_df = working_df.drop_duplicates().reset_index(drop=True)
                affected = before - len(working_df)
                detail = f"Removed {affected} exact duplicate row(s)."

            elif atype == "drop_columns":
                existing = [c for c in cols if c in working_df.columns]
                if not existing:
                    raise ValueError(f"Column(s) {cols} not found in dataframe.")
                affected = len(working_df) * len(existing)
                working_df = working_df.drop(columns=existing)
                detail = f"Dropped column(s) {existing}."

            elif atype == "replace_inf":
                for c in cols:
                    if c not in working_df.columns:
                        raise ValueError(f"Column '{c}' not found.")
                    num_s = pd.to_numeric(working_df[c], errors="coerce")
                    inf_mask = np.isinf(num_s.to_numpy(dtype=float))
                    cnt = int(inf_mask.sum())
                    if cnt > 0:
                        working_df[c] = num_s.replace([np.inf, -np.inf], np.nan)
                        med = working_df[c].median()
                        working_df[c] = working_df[c].fillna(0.0 if pd.isna(med) else med)
                        affected += cnt
                detail = f"Replaced {affected} infinite value(s) with column median."

            elif atype == "impute_missing":
                if strategy == "drop_rows":
                    existing = [c for c in cols if c in working_df.columns]
                    before = len(working_df)
                    working_df = working_df.dropna(subset=existing).reset_index(drop=True)
                    affected = before - len(working_df)
                    detail = f"Dropped {affected} row(s) with missing values in {existing}."
                else:
                    for c in cols:
                        if c not in working_df.columns:
                            raise ValueError(f"Column '{c}' not found.")
                        na_cnt = int(working_df[c].isna().sum())
                        if na_cnt == 0:
                            continue
                        if strategy == "median" and pd.api.types.is_numeric_dtype(working_df[c]):
                            med = working_df[c].median()
                            working_df[c] = working_df[c].fillna(0.0 if pd.isna(med) else med)
                        elif strategy == "mean" and pd.api.types.is_numeric_dtype(working_df[c]):
                            mean_v = working_df[c].mean()
                            working_df[c] = working_df[c].fillna(0.0 if pd.isna(mean_v) else mean_v)
                        elif strategy == "mode":
                            modes = working_df[c].mode(dropna=True)
                            fill_val = modes.iloc[0] if not modes.empty else ("unknown" if working_df[c].dtype == object else 0)
                            working_df[c] = working_df[c].fillna(fill_val)
                        elif strategy == "ffill":
                            working_df[c] = working_df[c].ffill().bfill()
                        else:
                            if pd.api.types.is_numeric_dtype(working_df[c]):
                                med = working_df[c].median()
                                working_df[c] = working_df[c].fillna(0.0 if pd.isna(med) else med)
                            else:
                                working_df[c] = working_df[c].fillna("unknown")
                        affected += na_cnt
                    detail = f"Imputed {affected} missing value(s) in {cols} using '{strategy}'."

            elif atype == "cast_dtype":
                for c in cols:
                    if c not in working_df.columns:
                        raise ValueError(f"Column '{c}' not found.")
                    if strategy == "to_numeric":
                        cleaned = working_df[c].astype(str).str.strip().str.replace(r"[,$]", "", regex=True)
                        working_df[c] = pd.to_numeric(cleaned, errors="coerce")
                        affected += int(working_df[c].notna().sum())
                    elif strategy == "to_datetime":
                        working_df[c] = pd.to_datetime(working_df[c], errors="coerce", format="mixed")
                        affected += int(working_df[c].notna().sum())
                    else:
                        raise ValueError(f"Unsupported cast strategy '{strategy}'.")
                detail = f"Converted {cols} using '{strategy}'."

            elif atype == "standardize_categorical":
                for c in cols:
                    if c not in working_df.columns:
                        raise ValueError(f"Column '{c}' not found.")
                    s = working_df[c]
                    mask = s.notna()
                    stripped = s[mask].astype(str).str.strip()
                    lowered = stripped.str.lower()
                    # Map each lowercase key to its most common stripped form
                    canonical_map: Dict[str, str] = {}
                    for norm_val, grp in stripped.groupby(lowered):
                        canonical_map[str(norm_val)] = str(grp.mode().iloc[0])
                    mapped = lowered.map(canonical_map)
                    changed = int((s[mask].astype(str) != mapped).sum())
                    working_df.loc[mask, c] = mapped
                    affected += changed
                detail = f"Standardized {affected} inconsistent categorical value(s) in {cols}."

            elif atype == "handle_outliers":
                for c in cols:
                    if c not in working_df.columns:
                        raise ValueError(f"Column '{c}' not found.")
                    num = pd.to_numeric(working_df[c], errors="coerce")
                    finite = num.dropna()
                    if finite.empty:
                        continue
                    q1, q3 = np.percentile(finite, [25, 75])
                    iqr = q3 - q1
                    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    out_mask = (num < lower) | (num > upper)
                    cnt = int(out_mask.sum())
                    if strategy == "clip_iqr" and iqr > 0:
                        working_df[c] = num.clip(lower=lower, upper=upper)
                        affected += cnt
                        detail = f"Clipped {affected} outlier(s) in {cols} to IQR bounds."
                    else:
                        flag_col = f"{c}_is_outlier"
                        working_df[flag_col] = out_mask.fillna(False).astype(bool)
                        affected += cnt
                        detail = f"Added non-destructive outlier indicator column '{flag_col}' ({cnt} flagged)."
            else:
                raise ValueError(f"Unsupported cleaning action_type '{atype}'.")

            total_affected += affected
            applied_actions.append(
                {
                    **rec,
                    "status": "applied",
                    "records_or_values_affected": affected,
                    "details": detail,
                }
            )
        except Exception as exc:
            failed_actions.append(
                {
                    **rec,
                    "status": "failed",
                    "records_or_values_affected": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    return {
        "df_original": df_original,
        "df_cleaned": working_df,
        "applied_actions": applied_actions,
        "rejected_actions": rejected_actions,
        "pending_actions": pending_actions,
        "failed_actions": failed_actions,
        "total_records_or_values_affected": total_affected,
        "before_shape": list(df_original.shape),
        "after_shape": list(working_df.shape),
        "original_preserved": True,
    }


__all__ = [
    "is_id_like_column",
    "infer_column_task_type",
    "configure_targets",
    "run_deterministic_checks",
    "detect_fallback_roles",
    "apply_approved_cleaning",
]
