"""Layer 1: Validation Agent.

Validates uploaded data for quality, schema compliance, and target consistency.

Functions:
- validate_data_schema: Check column types, missing values, data quality
- detect_target_type: Determine if target is binary, multi-class, or continuous
- detect_timestamp_col: Detect potential timestamp columns
- detect_group_col: Detect potential group/device ID columns
- clean_data: Handle NaN, inf, mixed types in dataframe
"""
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple


def validate_data_schema(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate the data schema and quality.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str, optional
        Name of the target/anomaly flag column
    timestamp_col : str, optional
        Name of the timestamp column
    group_col : str, optional
        Name of the group/device ID column
    
    Returns:
    --------
    dict with keys:
        - is_valid: bool
        - errors: list of error messages
        - warnings: list of warning messages
        - data_profile: dict with column types, row count, missing data ratio
        - detected_target_type: str ('binary', 'multi-class', 'continuous')
        - detected_timestamp_col: str or None
        - detected_group_col: str or None
    """
    errors = []
    warnings = []
    
    # Basic data profile
    n_rows, n_cols = df.shape
    data_profile = {
        "row_count": n_rows,
        "column_count": n_cols,
        "missing_ratio": df.isnull().sum().sum() / (n_rows * n_cols) if n_rows > 0 else 0,
        "column_types": {col: str(df[col].dtype) for col in df.columns},
    }
    
    # Check for empty dataframe
    if n_rows == 0:
        errors.append("Dataframe is empty")
        return {
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "data_profile": data_profile,
            "detected_target_type": "unknown",
            "detected_timestamp_col": None,
            "detected_group_col": None,
        }
    
    # Detect target column type
    detected_target_type = "unknown"
    binary_tokens = {
        "0", "1", "true", "false", "yes", "no", "y", "n", "0.0", "1.0",
        "confirmed", "false positive", "positive", "negative", "anomaly", "normal",
        "pass", "fail", "fraud", "legit", "fault", "healthy", "present", "absent",
        "malignant", "benign",
    }
    if target_col and target_col in df.columns:
        target_values = df[target_col].dropna().unique()
        n_unique = len(target_values)

        if n_unique == 2:
            detected_target_type = "binary"
        elif n_unique > 2:
            numeric_target = pd.to_numeric(target_values, errors="coerce")
            if not pd.isna(numeric_target).all() and n_unique > min(20, max(5, int(n_rows * 0.25))):
                detected_target_type = "continuous"
            else:
                detected_target_type = "multi-class"
        else:
            detected_target_type = "continuous"
    else:
        # Auto-detect only explicit target-like names or non-ID binary columns
        preferred_names = (
            "target", "anomaly", "is_anomaly", "anomaly_flag", "label",
            "fraud", "fault", "is_fraud", "disposition", "koi_disposition",
            "outcome", "churn", "default", "diagnosis",
        )
        for pref in preferred_names:
            for col in df.columns:
                if str(col).strip().lower() == pref:
                    unique_vals = df[col].dropna().unique()
                    if len(unique_vals) == 2:
                        detected_target_type = "binary"
                    elif len(unique_vals) > 2:
                        detected_target_type = "multi-class"
                    target_col = col
                    break
            if target_col:
                break

        if not target_col:
            for col in df.columns:
                col_lower = str(col).strip().lower()
                if col_lower in ("id", "row_id", "index", "idx", "kepid", "uid", "uuid") or col_lower.endswith(("_id", "_nr", "_idx")):
                    continue
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) == 2:
                    if set(map(lambda x: str(x).strip().lower(), unique_vals)).issubset(binary_tokens):
                        detected_target_type = "binary"
                        target_col = col
                        break
                    try:
                        numeric_vals = pd.to_numeric(unique_vals, errors="coerce")
                        if not pd.isna(numeric_vals).all():
                            detected_target_type = "binary"
                            target_col = col
                            break
                    except Exception:
                        pass

        if detected_target_type == "unknown":
            detected_target_type = "unsupervised"
    
    # Detect timestamp column
    detected_timestamp = None
    if timestamp_col and timestamp_col in df.columns:
        # Basic check: column should be datetime, numeric, or parseable datetime strings
        col_type = df[timestamp_col].dtype
        if pd.api.types.is_datetime64_any_dtype(col_type) or (
            pd.api.types.is_numeric_dtype(col_type) and not pd.api.types.is_bool_dtype(col_type)
        ):
            detected_timestamp = timestamp_col
        else:
            sample = df[timestamp_col].dropna().astype(str).head(200)
            if not sample.empty and float(pd.to_datetime(sample, errors="coerce").notna().mean()) >= 0.8:
                detected_timestamp = timestamp_col
            else:
                warnings.append(f"Timestamp column '{timestamp_col}' may not be in proper format")
                detected_timestamp = timestamp_col
    elif timestamp_col is None:
        # Auto-detect: look for genuine datetime / time-index columns (not duration features)
        duration_hints = (
            "service time", "service_time", "absenteeism time", "lead time",
            "wait time", "response time", "in hours", "duration", "elapsed",
        )
        exact_ts = {"time", "date", "ts", "dt", "step", "cycle"}
        ts_kws = ("timestamp", "datetime", "created_at", "updated_at", "event_time", "time_in_cycles", "cycle", "epoch", "date")
        for col in df.columns:
            col_type = df[col].dtype
            if pd.api.types.is_datetime64_any_dtype(col_type):
                detected_timestamp = col
                break
            col_lower = str(col).strip().lower()
            if any(dur in col_lower for dur in duration_hints):
                continue
            if col_lower in exact_ts or any(kw in col_lower for kw in ts_kws) or col_lower.endswith(("_time", "_date", "_ts", "_dt")):
                if pd.api.types.is_numeric_dtype(col_type) and not pd.api.types.is_bool_dtype(col_type):
                    detected_timestamp = col
                    break
                sample = df[col].dropna().astype(str).head(50)
                if not sample.empty and float(pd.to_datetime(sample, errors="coerce").notna().mean()) >= 0.8:
                    detected_timestamp = col
                    break
    
    # Detect group column
    detected_group = None
    if group_col and group_col in df.columns:
        detected_group = group_col
    elif group_col is None:
        # Auto-detect: look for columns that might be IDs or groups
        for col in df.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in ['id', 'device', 'group', 'member', 'sid']):
                if df[col].nunique() < n_rows * 0.5:  # Not too many unique values
                    detected_group = col
                    break
    
    # Validate target column if specified
    if target_col and target_col in df.columns:
        # Check for NaN in target
        target_nans = df[target_col].isna().sum()
        if target_nans > 0:
            warnings.append(f"Target column has {target_nans} NaN values")
        
        # Check for constant target
        if df[target_col].nunique() == 1:
            errors.append("Target column has only one unique value - cannot be used for anomaly detection")
    
    # Check for infinite values
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        inf_count = (np.isinf(numeric_df) | np.isnan(numeric_df)).sum().sum()
        if inf_count > 0:
            warnings.append(f"Found {inf_count} NaN/inf values in numeric columns")
    
    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "data_profile": data_profile,
        "detected_target_type": detected_target_type,
        "detected_timestamp_col": detected_timestamp,
        "detected_group_col": detected_group,
    }


def clean_data(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Clean the dataframe by handling NaN, inf, and mixed types.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str, optional
        Target column name
    timestamp_col : str, optional
        Timestamp column name
    group_col : str, optional
        Group column name
    
    Returns:
    --------
    cleaned dataframe
    """
    df = df.copy()
    
    # Replace inf with NaN then fill
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values
    for col in df.columns:
        if col == target_col:
            # For target column, fill with mode or 'unknown'
            if df[col].dtype == object:
                df[col] = df[col].fillna('unknown')
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 0)
        elif col == timestamp_col:
            # For timestamp, try to convert to datetime
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except Exception:
                df[col] = df[col].fillna(method='ffill')
        elif col == group_col:
            # For group/ID column, fill with 'unknown'
            if df[col].dtype == object:
                df[col] = df[col].fillna('unknown')
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 0)
        else:
            # For other numeric columns, fill with median
            if pd.api.types.is_numeric_dtype(df[col].dtype):
                df[col] = df[col].fillna(df[col].median())
            elif df[col].dtype == object:
                df[col] = df[col].fillna('unknown')
    
    return df


# Legacy compatibility - safe import
__all__ = ['validate_data_schema', 'clean_data']