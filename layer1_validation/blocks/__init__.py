"""Layer 1: Validation Blocks.

Public API for Layer 1 data validation.

Exports:
- validate_data_schema: Validate data schema and quality
- clean_data: Clean dataframe by handling NaN, inf, mixed types
"""
from __future__ import annotations

from .validation_agent import validate_data_schema, clean_data


def get_validation_module_info() -> dict:
    """Return module information for Layer 1."""
    return {
        "name": "Data Validation",
        "version": "1.0.0",
        "description": "Validates uploaded data for quality, schema compliance, and target consistency",
        "functions": ["validate_data_schema", "clean_data"],
    }