"""Layer 2: Analysis.

Performs Exploratory Data Analysis (EDA), feature distributions, correlation analysis,
drift detection, outlier detection, and feature importance.

Features:
- Data profiling and summary statistics
- Correlation analysis between features
- Outlier detection and treatment
- Missing value patterns
- Feature importance basics
- Drift detection (if comparison data provided)
- Data quality metrics

Returns an analysis report dict with keys:
- profile: dict with column-level statistics
- correlations: dict with feature correlations
- outliers: dict with outlier information
- quality_metrics: dict with overall quality scores
- drift_metrics: dict (if comparison data provided)
- feature_importance: dict (basic feature importance)
"""
from __future__ import annotations

import os

from .blocks.eda_agent import profile_data, compute_correlations, detect_outliers, run_eda_analysis
from .blocks.pandas_ai_eda import PANDASAI_AVAILABLE, SmartEDACopilot, ask_eda_copilot


def get_eda_module_info() -> dict:
    """Return module information for Layer 2."""
    return {
        "name": "Exploratory Data Analysis",
        "version": "1.0.0",
        "description": "Performs EDA, feature distributions, correlation analysis, and drift detection",
        "functions": ["profile_data", "compute_correlations", "detect_outliers", "run_eda_analysis"],
    }


def get_module_info() -> dict:
    """Return module information for Layer 2."""
    return get_eda_module_info()