"""Layer 2: EDA Agent.

Performs Exploratory Data Analysis including:
- Univariate distribution analysis
- Bivariate correlation analysis
- Outlier detection
- Missing value patterns
- Data quality metrics

Returns analysis results dict with keys:
- profile: dict with column statistics
- correlations: dict with feature correlations
- outliers: dict with outlier information
- missing_patterns: dict with missing data patterns
- quality_metrics: dict with overall quality scores
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Any, Dict, List, Optional, Tuple


def profile_data(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate comprehensive data profile.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str, optional
        Name of target column
    
    Returns:
    --------
    profile dict with:
        - row_count: int
        - column_count: int
        - column_profiles: dict with per-column statistics
        - target_distribution: dict if target_col provided
        - memory_usage: str
    """
    n_rows, n_cols = df.shape
    column_profiles = {}
    
    for col in df.columns:
        col_data = df[col]
        profile = {
            "dtype": str(col_data.dtype),
            "missing_count": int(col_data.isnull().sum()),
            "missing_ratio": float(col_data.isnull().sum() / n_rows),
            "unique_count": int(col_data.nunique()),
            "unique_values": col_data.unique().tolist()[:10],  # Top 10 unique values
        }
        
        # Add numeric statistics if applicable
        if pd.api.types.is_numeric_dtype(col_data.dtype) and not pd.api.types.is_bool_dtype(col_data.dtype):
            valid_num = pd.to_numeric(col_data, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not valid_num.empty:
                mean_v = float(valid_num.mean())
                std_v = float(valid_num.std()) if len(valid_num) > 1 else 0.0
                profile.update({
                    "mean": mean_v if np.isfinite(mean_v) else None,
                    "std": std_v if np.isfinite(std_v) else None,
                    "min": float(valid_num.min()),
                    "max": float(valid_num.max()),
                    "median": float(valid_num.median()),
                })
            else:
                profile.update({
                    "mean": None,
                    "std": None,
                    "min": None,
                    "max": None,
                    "median": None,
                })
        
        column_profiles[col] = profile
    
    # Target distribution if specified
    target_distribution = None
    if target_col and target_col in df.columns:
        target_data = df[target_col]
        if target_data.dtype in [np.float64, np.int64, int]:
            counts = target_data.value_counts().to_dict()
            target_distribution = {
                "unique_values": int(target_data.nunique()),
                "distribution": {str(k): int(v) for k, v in counts.items()}
            }
        else:
            # Categorical target
            counts = target_data.value_counts().to_dict()
            target_distribution = {
                "unique_values": int(target_data.nunique()),
                "distribution": {str(k): int(v) for k, v in counts.items()}
            }
    
    # Memory usage
    memory_usage = float(df.memory_usage(deep=True).sum()) / 1024 / 1024  # MB
    
    return {
        "row_count": n_rows,
        "column_count": n_cols,
        "column_profiles": column_profiles,
        "target_distribution": target_distribution,
        "memory_usage_mb": round(memory_usage, 2),
    }


def compute_correlations(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    method: str = "pearson",
) -> Dict[str, Any]:
    """
    Compute correlation matrix for numeric features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str, optional
        Name of target column to compute correlations with
    method : str
        Correlation method: 'pearson', 'spearman', 'kendall'
    
    Returns:
    --------
    correlations dict with:
        - matrix: 2D correlation matrix
        - top_correlated: list of (feature, correlation) tuples with target
    """
    # Select numeric columns with non-zero variance (avoid NaN divide warnings on constant/empty cols)
    numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if len(numeric_df) > 100_000:
        numeric_df = numeric_df.sample(n=100_000, random_state=42)
    numeric_df = numeric_df.loc[:, numeric_df.nunique(dropna=True) > 1]

    if numeric_df.shape[1] < 2:
        return {
            "matrix": None,
            "top_correlated": [],
            "message": "Not enough numeric columns for correlation analysis"
        }
    
    # Compute correlation matrix
    try:
        corr_matrix = numeric_df.corr(method=method)
    except Exception:
        return {
            "matrix": None,
            "top_correlated": [],
            "message": "Error computing correlations"
        }
    
    top_correlated = []
    if target_col and target_col in df.columns:
        # Correlations with target
        if target_col in numeric_df.columns:
            target_corrs = corr_matrix[target_col].drop(target_col)
            top_correlated = [
                (col, round(float(corr), 4))
                for col, corr in target_corrs.items()
                if not np.isnan(corr)
            ]
            top_correlated.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Overall top correlations (absolute value)
    if len(corr_matrix.columns) > 0:
        stack = corr_matrix.stack().reset_index()
        stack.columns = ["var1", "var2", "correlation"]
        # Remove self-correlations (1.0)
        stack = stack[stack["var1"] != stack["var2"]]
        stack = stack[stack["correlation"].abs() < 1.0]
        if len(stack) > 0:
            top_correlated_general = [
                (row["var1"], row["var2"], round(float(row["correlation"]), 4))
                for _, row in stack.sort_values("correlation", key=abs, ascending=False).head(10).iterrows()
            ]
        else:
            top_correlated_general = []
    else:
        top_correlated_general = []
    
    return {
        "matrix": corr_matrix.to_dict() if corr_matrix is not None else None,
        "top_correlated": top_correlated,
        "top_correlated_general": top_correlated_general,
        "method": method,
    }


def detect_outliers(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    method: str = "iqr",
    threshold: float = 1.5,
) -> Dict[str, Any]:
    """
    Detect outliers in numeric columns using IQR or Z-score method.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    numeric_cols : list, optional
        List of numeric column names to check
    method : str
        Outlier detection method: 'iqr' or 'zscore'
    threshold : float
        Threshold for outlier detection (1.5 for IQR, 3 for Z-score)
    
    Returns:
    --------
    outliers dict with:
        - outlier_counts: dict with outlier count per column
        - outlier_indices: dict with indices of outliers per column
        - summary: total number of outliers detected
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        return {
            "outlier_counts": {},
            "outlier_indices": {},
            "summary": 0,
            "method": method,
            "message": "No numeric columns found"
        }
    
    outlier_counts = {}
    outlier_indices = {}
    total_outliers = 0
    
    for col in numeric_cols:
        if col not in df.columns:
            continue
        
        col_data = df[col].dropna()
        if len(col_data) < 3:
            continue
        
        if method == "iqr":
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            col_outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
        
        elif method == "zscore":
            mean = col_data.mean()
            std = col_data.std()
            if std == 0 or np.isnan(std):
                continue
            z_scores = (col_data - mean) / std
            col_outliers = col_data[abs(z_scores) > threshold]
        
        else:
            continue
        
        outlier_count = len(col_outliers)
        outlier_count_total = outlier_count
        
        outlier_counts[col] = outlier_count
        outlier_indices[col] = col_outliers.index.tolist()[:20]  # Top 20 indices
        total_outliers += outlier_count
    
    return {
        "outlier_counts": outlier_counts,
        "outlier_indices": outlier_indices,
        "summary": total_outliers,
        "method": method,
        "threshold": threshold,
    }


def run_eda_analysis(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run complete EDA analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str, optional
        Name of target column
    
    Returns:
    --------
    Complete EDA report dict
    """
    profile = profile_data(df, target_col)
    correlations = compute_correlations(df, target_col)
    outliers = detect_outliers(df)
    
    return {
        "profile": profile,
        "correlations": correlations,
        "outliers": outliers,
        "eda_summary": {
            "total_columns": profile["column_count"],
            "numeric_columns": len([c for c in df.columns if pd.api.types.is_numeric_dtype(df[c].dtype)]),
            "categorical_columns": len([c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c].dtype)]),
            "has_target": target_col is not None and target_col in df.columns,
            "target_type": profile["target_distribution"]["unique_values"] if profile["target_distribution"] else None,
        } if profile else {}
    }


__all__ = ['profile_data', 'compute_correlations', 'detect_outliers', 'run_eda_analysis']