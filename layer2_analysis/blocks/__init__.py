"""Layer 2: Analysis Blocks.

Public API for Layer 2 data analysis and EDA.

Exports:
- profile_data: Generate comprehensive data profile
- compute_correlations: Compute correlation matrix
- detect_outliers: Detect outliers in numeric features
- run_eda_analysis: Run complete EDA analysis
- get_eda_module_info: Get module information
"""
from __future__ import annotations

import os

from .eda_agent import profile_data, compute_correlations, detect_outliers, run_eda_analysis
from .pandas_ai_eda import PANDASAI_AVAILABLE, SmartEDACopilot, ask_eda_copilot


def get_eda_module_info() -> dict:
    """Return module information for Layer 2."""
    return {
        "name": "Exploratory Data Analysis",
        "version": "1.0.0",
        "description": "Performs EDA, feature distributions, correlation analysis, and drift detection",
        "functions": [
            "profile_data",
            "compute_correlations",
            "detect_outliers",
            "run_eda_analysis",
            "SmartEDACopilot",
            "ask_eda_copilot",
        ],
    }