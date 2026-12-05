"""Layer 1: LLM-Driven Data Validation.

Validates uploaded CSV/Excel/Parquet data for quality, schema compliance,
dataset understanding, multi-target/unsupervised configuration, beginner-friendly
decision explanations, and approval-gated cleaning.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional

import pandas as pd

from .blocks import (
    Layer1LLMClient,
    apply_approved_cleaning,
    clean_data,
    configure_targets,
    get_validation_module_info,
    ingest_dataset,
    validate_data_schema,
)
from .blocks.llm_client import AgentMode
from .pipeline import (
    ValidationPipeline,
    build_validation_report,
    run_validation_pipeline,
    validation_report_to_json,
)


def validate_upload(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    *,
    target_cols: Optional[Iterable[str]] = None,
    unsupervised: bool = False,
    manual_override: bool = False,
    agent_mode: AgentMode = "auto",
    llm_model: Optional[str] = None,
    api_key: Optional[str] = None,
    llm_callable: Optional[Callable[[str, str], str]] = None,
    approved_cleaning_ids: Optional[Iterable[str]] = None,
    rejected_cleaning_ids: Optional[Iterable[str]] = None,
    dataset_name: str = "uploaded_dataset",
) -> Dict[str, Any]:
    """Validate an uploaded DataFrame and return a comprehensive, backward-compatible report."""
    result = validate_data_schema(
        df,
        target_col=target_col,
        timestamp_col=timestamp_col,
        group_col=group_col,
        target_cols=target_cols,
        unsupervised=unsupervised,
        manual_override=manual_override,
        agent_mode=agent_mode,
        llm_model=llm_model,
        api_key=api_key,
        llm_callable=llm_callable,
        approved_cleaning_ids=approved_cleaning_ids,
        rejected_cleaning_ids=rejected_cleaning_ids,
        dataset_name=dataset_name,
    )
    result["validation_report"] = build_validation_report(result)
    return result


def get_module_info() -> dict:
    """Get module information for Layer 1."""
    return get_validation_module_info()


__all__ = [
    "validate_upload",
    "validate_data_schema",
    "clean_data",
    "configure_targets",
    "apply_approved_cleaning",
    "ingest_dataset",
    "ValidationPipeline",
    "run_validation_pipeline",
    "build_validation_report",
    "validation_report_to_json",
    "Layer1LLMClient",
    "get_module_info",
]