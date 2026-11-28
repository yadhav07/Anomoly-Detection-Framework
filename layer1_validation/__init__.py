"""Layer 1: Data Validation.

Validates uploaded CSV/parquet data for quality, schema compliance, and target consistency.

Features:
- Data type detection and cleaning
- NaN/inf handling
- Target column validation (binary/anomaly flag validation)
- Timestamp column validation
- Group/Device ID column detection
- Data profile reporting
- Schema compliance checks

Returns a validation report dict with keys:
- is_valid: bool
- errors: list of error messages
- warnings: list of warning messages
- data_profile: dict with column types, row count, missing data ratio
- detected_target_type: str ('binary', 'multi-class', 'continuous')
- detected_timestamp_col: str or None
- detected_group_col: str or None
"""

from __future__ import annotations

import os

from .blocks.validation_agent import validate_data_schema, clean_data
from .blocks import get_validation_module_info


def validate_upload(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> dict:
    """
    Validate uploaded data and return a comprehensive report.
    
    This is the main entry point for Layer 1 validation.
    """
    result = validate_data_schema(df, target_col, timestamp_col, group_col)
    return result


def get_module_info() -> dict:
    """Get module information for Layer 1."""
    return get_validation_module_info()