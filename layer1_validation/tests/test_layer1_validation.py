"""Comprehensive unit and integration tests for Layer 1 (Validation Layer)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer1_validation import (  # noqa: E402
    ValidationPipeline,
    apply_approved_cleaning,
    build_validation_report,
    clean_data,
    configure_targets,
    get_module_info,
    ingest_dataset,
    run_validation_pipeline,
    validate_data_schema,
    validate_upload,
    validation_report_to_json,
)
from layer1_validation.blocks.data_ingestion import build_llm_dataset_context  # noqa: E402


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
            "event_time": [
                "2026-01-01 00:00:00",
                "2026-01-01 01:00:00",
                "2026-01-01 02:00:00",
                "2026-01-01 03:00:00",
                "2026-01-01 04:00:00",
                "2026-01-01 05:00:00",
                "2026-01-01 06:00:00",
                "2026-01-01 07:00:00",
                "2026-01-01 08:00:00",
                "2026-01-01 09:00:00",
            ],
            "amount": [10.0, 20.0, 15.0, np.nan, 18.0, 12.0, 500.0, 14.0, 16.0, 11.0],
            "channel": ["web", "Web ", "mobile", "mobile", "web", "web", "MOBILE", "web", "mobile", "web"],
            "is_fraud": [0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
            "risk_level": ["low", "low", "med", "low", "high", "low", "high", "low", "low", "low"],
            "severity_score": [0.1, 0.2, 0.3, 0.2, 0.9, 0.1, 0.95, 0.15, 0.2, 0.1],
        }
    )


def _mock_llm_responder(system_prompt: str, user_prompt: str) -> str:
    """Deterministic mock LLM returning structured JSON per Layer 1 prompt stage."""
    if "Analyze this compact dataset metadata" in user_prompt:
        return json.dumps(
            {
                "dataset_purpose": "Payment transaction monitoring dataset for fraud anomaly detection.",
                "domain_guess": "finance_fraud",
                "column_interpretations": [
                    {"column": "record_id", "semantic_type": "identifier", "meaning": "Unique transaction ID", "role_hint": "identifier", "notes": "Exclude from features/targets"},
                    {"column": "amount", "semantic_type": "numeric", "meaning": "Transaction amount", "role_hint": "feature", "notes": "Contains 1 missing value"},
                    {"column": "is_fraud", "semantic_type": "boolean", "meaning": "Fraud indicator label", "role_hint": "target_candidate", "notes": "Binary anomaly flag"},
                ],
                "potential_quality_issues": ["Missing value in amount", "Inconsistent casing in channel"],
                "suspicious_or_irrelevant_columns": [{"column": "record_id", "reason": "Sequential identifier"}],
                "human_summary": "This dataset tracks transactions with timestamps, amounts, channels, and fraud labels.",
            }
        )
    if "Identify candidate target column(s)" in user_prompt:
        return json.dumps(
            {
                "recommended_mode": "univariate",
                "suggested_targets": [
                    {
                        "column": "is_fraud",
                        "task_type": "binary",
                        "confidence": "high",
                        "suitability_reason": "Explicit binary fraud outcome column; avoids record_id.",
                    }
                ],
                "non_target_columns": [
                    {"column": "record_id", "reason_not_target": "Unique identifier"},
                    {"column": "event_time", "reason_not_target": "Timestamp column"},
                ],
                "detected_timestamp_col": "event_time",
                "detected_group_col": None,
                "overall_reasoning": "Selected 'is_fraud' as the binary target and excluded identifier/timestamp columns.",
            }
        )
    return json.dumps(
        {
            "overall_assessment": "Dataset is usable after reviewing missing value and categorical casing warnings.",
            "finding_reviews": [],
            "additional_findings": [],
            "cleaning_advice": [],
        }
    )


# 1. Dataset upload and ingestion
def test_dataset_upload_and_ingestion(tmp_path: Path) -> None:
    df = _make_sample_df()
    csv_path = tmp_path / "transactions.csv"
    df.to_csv(csv_path, index=False)

    res_csv = ingest_dataset(csv_path)
    assert res_csv["source_type"] == "csv"
    assert res_csv["original_df"].shape == df.shape
    assert res_csv["working_df"] is not res_csv["original_df"]

    parquet_path = tmp_path / "transactions.parquet"
    df.to_parquet(parquet_path, index=False)
    res_pq = ingest_dataset(parquet_path)
    assert res_pq["source_type"] == "parquet"
    assert res_pq["original_df"].shape == df.shape

    buf = io.BytesIO(csv_path.read_bytes())
    buf.name = "upload_stream.csv"
    res_stream = ingest_dataset(buf)
    assert res_stream["dataset_name"] == "upload_stream.csv"
    assert res_stream["metadata"]["row_count"] == len(df)

    ctx = build_llm_dataset_context(df, dataset_name="transactions.csv")
    assert ctx["row_count"] == len(df)
    assert ctx["column_count"] == df.shape[1]
    assert len(ctx["columns"]) == df.shape[1]


# 2. Dataset understanding (mocked LLM)
def test_dataset_understanding_with_mocked_llm() -> None:
    df = _make_sample_df()
    res = run_validation_pipeline(df, agent_mode="ollama", llm_callable=_mock_llm_responder)
    understanding = res["dataset_understanding"]
    assert understanding["source"] == "llm"
    assert "fraud" in understanding["dataset_purpose"].lower()
    assert understanding["domain_guess"] == "finance_fraud"
    assert res["llm_status"]["llm_used"] is True
    assert res["llm_status"]["fallback_used"] is False


# 3. LLM-driven target identification (does not blindly pick first column)
def test_llm_target_identification_avoids_first_id_col() -> None:
    df = _make_sample_df()
    res = validate_upload(df, agent_mode="ollama", llm_callable=_mock_llm_responder)
    suggested = res["suggested_targets"]
    assert suggested["source"] == "llm"
    assert suggested["suggested_targets"][0]["column"] == "is_fraud"
    assert res["target_col"] == "is_fraud"
    assert res["target_col"] != "record_id"


# 4, 5, 6. Single-target, multiple-target, univariate/bivariate/multivariate configurations
def test_univariate_bivariate_multivariate_target_configs() -> None:
    df = _make_sample_df()

    uni = configure_targets(df, target_cols=["is_fraud"])
    assert uni["valid"] is True
    assert uni["config_type"] == "univariate"
    assert uni["primary_target_col"] == "is_fraud"

    bi = configure_targets(df, target_cols=["is_fraud", "risk_level"])
    assert bi["valid"] is True
    assert bi["config_type"] == "bivariate"
    assert bi["target_cols"] == ["is_fraud", "risk_level"]
    assert bi["primary_target_col"] == "is_fraud"

    multi = configure_targets(df, target_cols=["is_fraud", "risk_level", "severity_score"])
    assert multi["valid"] is True
    assert multi["config_type"] == "multivariate"
    assert len(multi["target_cols"]) == 3
    assert "mixed" in " ".join(multi["warnings"]).lower() or "multivariate" in multi["consequences"].lower()


# 7. Unsupervised mode
def test_unsupervised_mode() -> None:
    df = pd.DataFrame({"sensor_a": [1.0, 2.0, 3.0, 99.0], "sensor_b": [4.0, 5.0, 6.0, 5.5]})
    res = validate_upload(df, unsupervised=True, agent_mode="rule_based")
    assert res["is_valid"] is True
    assert res["target_col"] is None
    assert res["target_cols"] == []
    assert res["target_configuration"]["config_type"] == "unsupervised"
    assert res["detected_target_type"] == "unsupervised"


# 8. Manual target override
def test_manual_target_override() -> None:
    df = _make_sample_df()
    res = validate_upload(
        df,
        target_cols=["risk_level", "severity_score"],
        manual_override=True,
        agent_mode="ollama",
        llm_callable=_mock_llm_responder,
    )
    assert res["target_configuration"]["manual_override"] is True
    assert res["target_cols"] == ["risk_level", "severity_score"]
    assert res["target_col"] == "risk_level"
    assert res["target_configuration"]["config_type"] == "bivariate"


# 9. Invalid target selection
def test_invalid_and_conflicting_target_selection() -> None:
    df = _make_sample_df()
    df["always_zero"] = 0

    missing_cfg = configure_targets(df, target_cols=["does_not_exist"])
    assert missing_cfg["valid"] is False
    assert any("do not exist" in e for e in missing_cfg["errors"])

    const_cfg = configure_targets(df, target_cols=["always_zero"])
    assert const_cfg["valid"] is False
    assert any("constant" in e.lower() for e in const_cfg["errors"])

    conflict_cfg = configure_targets(df, target_cols=["event_time"], timestamp_col="event_time")
    assert conflict_cfg["valid"] is False
    assert any("conflict" in e.lower() for e in conflict_cfg["conflicts"])


# 10, 11, 12. Missing values, duplicate rows/columns, data types & invalid values
def test_missing_duplicates_and_datatype_validation() -> None:
    df = pd.DataFrame(
        {
            "age": [25, -5, 30, 30, np.nan],
            "price_str": ["10.5", "20.0", "bad", "20.0", "15.0"],
            "event_dt": ["2026-01-01", "not_a_date", "2026-01-03", "2026-01-03", "2026-01-05"],
            "metric": [1.0, 2.0, np.inf, 2.0, 3.0],
            "target": [0, 1, 0, 0, 1],
        }
    )
    # Add exact duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    res = validate_upload(df, target_col="target", agent_mode="rule_based")
    categories = {f["category"] for f in res["validation_findings"]}
    assert "missing_values" in categories
    assert "duplicates" in categories
    assert "data_types" in categories
    assert "datetime" in categories
    assert "invalid_values" in categories

    # Duplicate column header check
    df_dup_cols = pd.DataFrame([[1, 2, 0], [3, 4, 1]], columns=["x", "x", "target"])
    res_dup = validate_upload(df_dup_cols, target_col="target", agent_mode="rule_based")
    assert res_dup["is_valid"] is False
    assert any("duplicate column" in e.lower() for e in res_dup["errors"])

    # Every finding has 6 beginner-friendly explanation keys
    for f in res["validation_findings"]:
        for key in ("what_was_detected", "why_detected", "why_it_matters", "evidence", "recommended_action", "if_ignored"):
            assert key in f and f[key] is not None


# 13 & 14. Cleaning approval/rejection & preservation of original dataset
def test_cleaning_approval_rejection_and_original_preservation() -> None:
    df = _make_sample_df()
    # Add duplicate row so drop_duplicates recommendation exists
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    snapshot = df.copy(deep=True)

    res = validate_upload(df, target_col="is_fraud", agent_mode="rule_based")
    recs = res["recommended_cleaning"]
    assert len(recs) >= 2

    # Unapproved by default -> working copy untouched
    assert res["df_cleaned"].equals(snapshot)
    assert res["df_original"].equals(snapshot)

    approve_ids = [r["action_id"] for r in recs if r["action_type"] == "impute_missing"]
    reject_ids = [r["action_id"] for r in recs if r["action_type"] == "drop_duplicates"]

    clean_out = apply_approved_cleaning(
        df,
        recs,
        approved_action_ids=approve_ids,
        rejected_action_ids=reject_ids,
    )
    # Original untouched
    pd.testing.assert_frame_equal(df, snapshot)
    pd.testing.assert_frame_equal(clean_out["df_original"], snapshot)

    # Approved applied, rejected not applied
    assert len(clean_out["applied_actions"]) == len(approve_ids)
    assert len(clean_out["rejected_actions"]) == len(reject_ids)
    assert clean_out["df_cleaned"]["amount"].isna().sum() == 0
    assert len(clean_out["df_cleaned"]) == len(snapshot)  # duplicate removal was rejected

    # Failed cleaning action handled safely without crashing
    bad_rec = [{"action_id": "bad_1", "action_type": "drop_columns", "target_columns": ["nonexistent"], "strategy": "drop_constant"}]
    safe_err = apply_approved_cleaning(df, bad_rec, approved_action_ids=["bad_1"])
    assert len(safe_err["failed_actions"]) == 1
    assert "not found" in safe_err["failed_actions"][0]["error"].lower()


# 15. LLM-unavailable behaviour (explicit status, no false LLM claim)
def test_llm_unavailable_fallback_behaviour() -> None:
    df = _make_sample_df()
    # Unreachable Ollama URL forces deterministic fallback
    res = validate_upload(
        df,
        agent_mode="gemini",
        api_key="",  # missing key
    )
    llm_st = res["llm_status"]
    assert llm_st["llm_used"] is False
    assert llm_st["fallback_used"] is True
    assert llm_st["available"] is False
    assert res["dataset_understanding"]["source"] == "deterministic_fallback"
    assert res["suggested_targets"]["source"] == "deterministic_fallback"

    # Rule-based mode also never falsely claims LLM reasoning occurred
    res_rule = validate_upload(df, agent_mode="rule_based")
    assert res_rule["llm_status"]["llm_used"] is False
    assert res_rule["llm_status"]["fallback_used"] is True


# 16. Backward compatibility with existing validation interfaces & Validation Report
def test_backward_compatibility_and_report_structure() -> None:
    df = _make_sample_df()
    res = validate_data_schema(df, target_col="is_fraud", timestamp_col="event_time", agent_mode="rule_based")
    for legacy_key in (
        "is_valid",
        "errors",
        "warnings",
        "data_profile",
        "detected_target_type",
        "detected_timestamp_col",
        "detected_group_col",
    ):
        assert legacy_key in res
    assert res["detected_target_type"] == "binary"
    assert res["detected_timestamp_col"] == "event_time"

    cleaned_legacy = clean_data(df, target_col="is_fraud", timestamp_col="event_time")
    assert cleaned_legacy["amount"].isna().sum() == 0
    assert df["amount"].isna().sum() == 1  # original preserved

    report = build_validation_report(res)
    for req_section in (
        "dataset_summary",
        "dataset_understanding",
        "llm_status",
        "suggested_target_columns",
        "user_selected_target_columns",
        "target_configuration_type",
        "validation_findings",
        "severity_summary",
        "deterministic_evidence",
        "decision_explanations",
        "recommended_remediation",
        "cleaning_actions_summary",
        "final_validation_status",
    ):
        assert req_section in report

    json_str = validation_report_to_json(report)
    assert isinstance(json.loads(json_str), dict)
    info = get_module_info()
    assert "validate_data_schema" in info["functions"]


def test_no_duplicate_findings_for_target_missing_or_constant() -> None:
    df = pd.DataFrame(
        {
            "feature_a": [1.0, 2.0, 3.0, 4.0],
            "const_target": [1, 1, 1, 1],
            "miss_target": [0.0, np.nan, 1.0, 0.0],
        }
    )
    res_const = validate_upload(df, target_col="const_target", agent_mode="rule_based")
    const_findings = [
        f for f in res_const["validation_findings"]
        if "const_target" in (f.get("affected_columns") or [])
    ]
    assert len(const_findings) == 1
    assert len(res_const["errors"]) == len(set(res_const["errors"]))

    res_miss = validate_upload(df, target_col="miss_target", agent_mode="rule_based")
    miss_findings = [
        f for f in res_miss["validation_findings"]
        if "miss_target" in (f.get("affected_columns") or []) and "missing" in f.get("what_was_detected", "").lower()
    ]
    assert len(miss_findings) == 1
    assert len(res_miss["warnings"]) == len(set(res_miss["warnings"]))
