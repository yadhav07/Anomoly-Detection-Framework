"""Layer 1: Validation Pipeline & Structured Validation Report Builder.

Orchestrates:
1. Dataset ingestion & original/working copy separation (`data_ingestion.py`)
2. Compact metadata profiling for LLM context
3. LLM-driven dataset understanding & intelligent target identification
4. Multi-target / unsupervised configuration validation
5. Deterministic Python quality checks + LLM validation reasoning & explanations
6. Approval-gated data cleaning on a separate working copy
7. Comprehensive JSON-serializable Validation Report generation
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import pandas as pd

from .blocks.checks import apply_approved_cleaning, configure_targets
from .blocks.data_ingestion import ingest_dataset
from .blocks.llm_client import AgentMode
from .blocks.validation_agent import validate_data_schema


def build_validation_report(validation_result: Dict[str, Any]) -> Dict[str, Any]:
    """Build a JSON-serializable Validation Report from a Layer 1 validation result.

    Explicitly separates deterministic Python calculations from LLM-generated
    interpretations so users can audit every finding and decision.
    """
    target_cfg = validation_result.get("target_configuration") or {}
    understanding = validation_result.get("dataset_understanding") or {}
    suggested = validation_result.get("suggested_targets") or {}
    llm_status = validation_result.get("llm_status") or {}
    cleaning_exec = validation_result.get("cleaning_execution") or {}
    findings = validation_result.get("validation_findings") or []

    return {
        "report_version": "2.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "source": "deterministic_python",
            **(validation_result.get("dataset_summary") or validation_result.get("data_profile") or {}),
        },
        "dataset_understanding": understanding,
        "llm_status": llm_status,
        "suggested_target_columns": suggested,
        "user_selected_target_columns": validation_result.get("target_cols", []),
        "primary_target_col": validation_result.get("target_col"),
        "target_configuration": target_cfg,
        "target_configuration_type": target_cfg.get("config_type", "unsupervised"),
        "validation_findings": findings,
        "severity_summary": validation_result.get("severity_summary", {}),
        "deterministic_evidence": {
            "source": "deterministic_python",
            "stats": validation_result.get("deterministic_stats", {}),
        },
        "decision_explanations": [
            {
                "id": f.get("id"),
                "title": f.get("title"),
                "severity": f.get("severity"),
                "source": f.get("source"),
                "what_was_detected": f.get("what_was_detected"),
                "why_detected": f.get("why_detected"),
                "why_it_matters": f.get("why_it_matters"),
                "evidence": f.get("evidence"),
                "recommended_action": f.get("recommended_action"),
                "if_ignored": f.get("if_ignored"),
            }
            for f in findings
        ],
        "recommended_remediation": validation_result.get("recommended_cleaning", []),
        "cleaning_actions_summary": {
            "approved_actions": cleaning_exec.get("applied_actions", []),
            "rejected_actions": cleaning_exec.get("rejected_actions", []),
            "pending_actions": cleaning_exec.get("pending_actions", []),
            "failed_actions": cleaning_exec.get("failed_actions", []),
            "total_records_or_values_affected": cleaning_exec.get("total_records_or_values_affected", 0),
            "original_preserved": cleaning_exec.get("original_preserved", True),
        },
        "overall_assessment": validation_result.get("overall_assessment", ""),
        "final_validation_status": validation_result.get("validation_status", "PASS" if validation_result.get("is_valid") else "FAIL"),
        "is_valid": bool(validation_result.get("is_valid", False)),
    }


def validation_report_to_json(report: Dict[str, Any]) -> str:
    """Serialize a Validation Report dictionary to formatted JSON."""
    clean = {k: v for k, v in report.items() if k not in ("df_original", "df_cleaned")}
    return json.dumps(clean, indent=2, default=str)


class ValidationPipeline:
    """Stateful or single-call coordinator for Layer 1 ingestion, LLM validation, and cleaning."""

    def __init__(
        self,
        agent_mode: AgentMode = "auto",
        llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
        llm_callable: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.agent_mode = agent_mode
        self.llm_model = llm_model
        self.api_key = api_key
        self.llm_callable = llm_callable

    def run(
        self,
        source: Union[pd.DataFrame, str, bytes, Any],
        dataset_name: Optional[str] = None,
        target_col: Optional[str] = None,
        target_cols: Optional[Iterable[str]] = None,
        unsupervised: bool = False,
        manual_override: bool = False,
        timestamp_col: Optional[str] = None,
        group_col: Optional[str] = None,
        approved_cleaning_ids: Optional[Iterable[str]] = None,
        rejected_cleaning_ids: Optional[Iterable[str]] = None,
        sheet_name: Union[str, int] = 0,
    ) -> Dict[str, Any]:
        """Run the full Layer 1 pipeline from ingestion through report generation."""
        ingested = ingest_dataset(source, dataset_name=dataset_name, sheet_name=sheet_name)
        df_orig = ingested["original_df"]

        result = validate_data_schema(
            df_orig,
            target_col=target_col,
            timestamp_col=timestamp_col,
            group_col=group_col,
            target_cols=target_cols,
            unsupervised=unsupervised,
            manual_override=manual_override,
            agent_mode=self.agent_mode,
            llm_model=self.llm_model,
            api_key=self.api_key,
            llm_callable=self.llm_callable,
            approved_cleaning_ids=approved_cleaning_ids,
            rejected_cleaning_ids=rejected_cleaning_ids,
            dataset_name=ingested["dataset_name"],
        )
        result["ingestion_metadata"] = {
            "dataset_name": ingested["dataset_name"],
            "source_type": ingested["source_type"],
            "file_size_bytes": ingested["file_size_bytes"],
        }
        result["validation_report"] = build_validation_report(result)
        return result

    @staticmethod
    def apply_cleaning(
        df_original: pd.DataFrame,
        recommendations: List[Dict[str, Any]],
        approved_action_ids: Optional[Iterable[str]] = None,
        rejected_action_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Execute user-approved cleaning actions on a working copy without mutating ``df_original``."""
        return apply_approved_cleaning(
            df_original,
            recommendations,
            approved_action_ids=approved_action_ids,
            rejected_action_ids=rejected_action_ids,
        )

    @staticmethod
    def update_target_configuration(
        df: pd.DataFrame,
        target_cols: Optional[Iterable[str]] = None,
        unsupervised: bool = False,
        timestamp_col: Optional[str] = None,
        group_col: Optional[str] = None,
        manual_override: bool = True,
    ) -> Dict[str, Any]:
        """Re-validate target configuration when a user manually adds/removes targets."""
        return configure_targets(
            df,
            target_cols=target_cols,
            unsupervised=unsupervised,
            timestamp_col=timestamp_col,
            group_col=group_col,
            manual_override=manual_override,
        )


def run_validation_pipeline(
    source: Union[pd.DataFrame, str, bytes, Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Convenience entry point to execute the full Layer 1 ValidationPipeline."""
    agent_mode = kwargs.pop("agent_mode", "auto")
    llm_model = kwargs.pop("llm_model", None)
    api_key = kwargs.pop("api_key", None)
    llm_callable = kwargs.pop("llm_callable", None)
    pipe = ValidationPipeline(
        agent_mode=agent_mode,
        llm_model=llm_model,
        api_key=api_key,
        llm_callable=llm_callable,
    )
    return pipe.run(source, **kwargs)


__all__ = [
    "ValidationPipeline",
    "run_validation_pipeline",
    "build_validation_report",
    "validation_report_to_json",
]