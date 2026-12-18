"""Part 1 Upgraded: Autonomous LangGraph Supervisor Agent Orchestrator across Layers 1-5.

Architecture:
- LangGraph StateGraph with real conditional gates and cycles:
    planner -> layer1_validation
      ├── FAIL     -> layer5_versioning (safe halt + audit log)
      ├── WARNING  -> auto_remediate -> layer2_analysis
      └── PASS     -> layer2_analysis
    layer2_analysis -> feature_gate
      ├── FAIL (retries < 2) -> repair_features -> feature_gate (self-repair cycle)
      └── PASS / WARN        -> layer3_modelling
    layer3_modelling -> layer4_reporting -> layer5_versioning -> END

- Hybrid AgentBrain:
  Reads real Domain Knowledge Base (dkb/domain_rules.yaml), inspects compact
  dataset profiles, and supports Deterministic Rule Policy, Local Ollama, or
  Google Gemini structured tool/JSON decisions with automatic fallback.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterator, Literal, TypedDict
import uuid

from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from dkb import get_metric_priorities, get_thresholds, load_domain_rules
from layer1_validation import validate_upload as layer1_validate
from layer2_analysis import run_eda_analysis as layer2_run
from layer3_modelling.blocks.agent_arena import resolve_task_type
from layer3_modelling.pipeline import run_pipeline as layer3_run
from layer4_reporting.blocks.pipeline import ReportingPipeline
from layer5_versioning import Layer5Pipeline, agent_context, timed_block
from layer5_versioning.blocks.feature_registry import _safe_eval_expression


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Structured Agent Decision Schemas
# ---------------------------------------------------------------------------
class AgentStrategyPlan(BaseModel):
    resolved_domain: Literal["general", "finance_fraud", "iot_streaming"] = "general"
    problem_type: str = "binary_classification"
    recommended_cv: str = "StratifiedKFold"
    recommended_pathway: str = "TabPFN + AutoGluon A/B"
    rationale: str = ""


class FeatureProposalItem(BaseModel):
    name: str
    operation: Literal["ratio", "multiply", "subtract", "add", "log1p", "square"]
    inputs: list[str]
    expression: str
    reason: str


class AgentFeaturePlan(BaseModel):
    problem_type: str = "binary_classification"
    reasoning: str = ""
    features: list[FeatureProposalItem] = Field(default_factory=list)


class AgentDriftActionPlan(BaseModel):
    severity: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    recommended_action: str = "Continue serving; no drift detected."
    retraining_required: bool = False
    explanation: str = ""


class AgentModellingPlan(BaseModel):
    task_type: Literal["binary", "multiclass", "regression", "unsupervised"] = "binary"
    primary_metric: str = "roc_auc"
    scaler: Literal["standard", "robust"] = "standard"
    candidate_models: list[str] = Field(default_factory=list)
    reasoning: str = ""


# ---------------------------------------------------------------------------
# LangChain Tools Exposed to the Agent Brain
# ---------------------------------------------------------------------------
@tool
def inspect_dkb_policy(domain: str) -> dict[str, Any]:
    """Fetch domain rules, anomaly thresholds, and metric priorities from DKB."""
    return {
        "domain": domain,
        "rules": load_domain_rules(domain),
        "thresholds": get_thresholds(domain),
        "metric_priorities": get_metric_priorities(domain),
    }


def _infer_domain(df: pd.DataFrame, requested_domain: str) -> tuple[str, str]:
    """Infer DKB domain from column names when 'auto' is selected."""
    if requested_domain in ("general", "finance_fraud", "iot_streaming"):
        return requested_domain, f"User selected domain '{requested_domain}'."

    cols_lower = " ".join(str(c).lower() for c in df.columns)
    iot_hits = [k for k in ("voltage", "current", "temperature", "cycle", "sensor", "vibration", "device") if k in cols_lower]
    fin_hits = [k for k in ("amount", "income", "debt", "fraud", "transaction", "balance", "credit", "merchant") if k in cols_lower]

    if len(iot_hits) >= 2 or ("voltage" in cols_lower and "current" in cols_lower):
        return "iot_streaming", f"Auto-detected 'iot_streaming' from telemetry columns {iot_hits}."
    if len(fin_hits) >= 2:
        return "finance_fraud", f"Auto-detected 'finance_fraud' from financial columns {fin_hits}."
    if iot_hits:
        return "iot_streaming", f"Auto-detected 'iot_streaming' from column hints {iot_hits}."
    return "general", "Auto-detected 'general' tabular domain."


def _is_id_column(col: Any) -> bool:
    """Return True if a column name looks like an identifier rather than a predictive feature."""
    col_l = re.sub(r"\s+", "_", str(col).strip().lower())
    if col_l in {"id", "row_id", "index", "idx", "kepid", "uid", "uuid", "record_id"}:
        return True
    if col_l.endswith(("_id", "_nr", "_idx")) or col_l.startswith(("id_", "record_#")):
        return True
    if re.fullmatch(r"(id|record)[_#]*\d*", col_l):
        return True
    return False


def _is_likely_timestamp_column(df: pd.DataFrame, col: Any) -> bool:
    """Detect genuine datetime or time-index columns without flagging duration measurements."""
    series = df[col]
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    col_l = re.sub(r"[\s\-]+", "_", str(col).strip().lower())
    duration_hints = (
        "service_time",
        "absenteeism_time",
        "lead_time",
        "wait_time",
        "response_time",
        "cycle_time",
        "processing_time",
        "in_hours",
        "duration",
        "elapsed",
    )
    if any(dur in col_l for dur in duration_hints):
        return False

    exact_ts = {"time", "date", "ts", "dt", "step"}
    ts_tokens = (
        "timestamp",
        "datetime",
        "created_at",
        "updated_at",
        "event_time",
        "event_date",
        "time_in_cycles",
        "cycle",
        "epoch",
        "date",
    )
    has_kw = (
        col_l in exact_ts
        or any(tok in col_l for tok in ts_tokens)
        or col_l.endswith(("_time", "_date", "_ts", "_dt", "_at"))
    )
    if not has_kw:
        return False

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return True

    sample = series.dropna().astype(str).str.strip().head(50)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _detect_roles(
    df: pd.DataFrame,
    target_col: str | None,
    timestamp_col: str | None,
    group_col: str | None,
) -> tuple[str | None, str | None, str | None]:
    if target_col == "__UNSUPERVISED__":
        resolved_target: str | None = None
    else:
        resolved_target = target_col if (target_col and target_col in df.columns) else None
    if resolved_target is None and target_col != "__UNSUPERVISED__":
        preferred_targets = (
            "target",
            "anomaly",
            "is_anomaly",
            "anomaly_flag",
            "label",
            "fraud",
            "is_fraud",
            "fault",
            "disposition",
            "koi_disposition",
            "normal/attack",
            "attack_type",
            "attack",
            "class",
            "outcome",
            "churn",
            "default",
            "diagnosis",
            "diabetic",
            "diabetes",
        )
        for preferred in preferred_targets:
            for col in df.columns:
                col_s = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
                if str(col).strip().lower() == preferred and col_s.dropna().nunique() >= 2:
                    resolved_target = col
                    break
            if resolved_target:
                break
    binary_tokens = {
        "0",
        "1",
        "true",
        "false",
        "yes",
        "no",
        "y",
        "n",
        "0.0",
        "1.0",
        "confirmed",
        "false positive",
        "positive",
        "negative",
        "anomaly",
        "attack",
        "malicious",
        "intrusion",
        "normal",
        "pass",
        "fail",
        "fraud",
        "legit",
        "fault",
        "healthy",
        "present",
        "absent",
        "malignant",
        "benign",
    }
    if resolved_target is None and target_col != "__UNSUPERVISED__" and len(df.columns) > 0:
        scan_cols = [df.columns[-1], *df.columns[:-1]]
        for col in scan_cols:
            if _is_id_column(col):
                continue
            col_s = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
            clean_vals = {str(x).strip().lower() for x in col_s.dropna().unique() if str(x).strip() != ""}
            if len(clean_vals) == 2 and clean_vals.issubset(binary_tokens):
                resolved_target = col
                break

    resolved_ts = timestamp_col if (timestamp_col and timestamp_col in df.columns) else None
    if resolved_ts is None:
        for col in df.columns:
            if _is_likely_timestamp_column(df, col):
                resolved_ts = col
                break

    resolved_grp = group_col if (group_col and group_col in df.columns) else None
    if resolved_grp is None:
        for col in df.columns:
            if col != resolved_target and any(
                k in str(col).lower() for k in ("device_id", "group", "machine_id", "user_id", "cell_id", "unit_nr", "engine_id")
            ):
                resolved_grp = col
                break

    return resolved_target, resolved_ts, resolved_grp


# ---------------------------------------------------------------------------
# Hybrid Model-Agnostic Agent Brain (Rule + DKB / Ollama / Gemini)
# ---------------------------------------------------------------------------
class AgentBrain:
    """Autonomous reasoning engine with structured LLM support and DKB-policy fallback."""

    def __init__(
        self,
        mode: Literal["rule_based", "ollama", "gemini"] = "rule_based",
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.mode = mode
        self.model_name = model_name
        self.api_key = api_key
        self.tools = [inspect_dkb_policy]

    def _call_llm_json(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
    ) -> tuple[BaseModel | None, bool, str | None]:
        """Call Ollama or Gemini with structured output, falling back safely on any error."""
        if self.mode == "rule_based":
            return None, False, None

        try:
            if self.mode == "ollama":
                from langchain_ollama import ChatOllama

                llm = ChatOllama(model=self.model_name or "llama3.2", temperature=0.0)
            elif self.mode == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                key = self.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                if not key:
                    return None, False, "No Gemini API key provided; used DKB rule fallback."
                llm = ChatGoogleGenerativeAI(
                    model=self.model_name or "gemini-2.5-flash",
                    google_api_key=key,
                    temperature=0.0,
                )
            else:
                return None, False, f"Unsupported mode {self.mode}; used DKB rule fallback."

            structured_llm = llm.with_structured_output(schema_cls)
            parsed = structured_llm.invoke(prompt)
            if isinstance(parsed, schema_cls):
                return parsed, True, None
            return schema_cls.model_validate(parsed), True, None
        except Exception as exc:
            return None, False, f"LLM fallback triggered ({type(exc).__name__}: {exc})"

    def plan_strategy(
        self,
        df: pd.DataFrame,
        requested_domain: str,
        target_col: str | None,
        timestamp_col: str | None,
        group_col: str | None,
        use_streaming: bool,
    ) -> tuple[AgentStrategyPlan, dict[str, Any], bool, str | None]:
        """Decide domain policy, CV strategy, and modelling pathway upfront."""
        resolved_domain, domain_note = _infer_domain(df, requested_domain)
        dkb_policy = inspect_dkb_policy.invoke({"domain": resolved_domain})
        rules = dkb_policy["rules"]

        n_rows = len(df)
        max_tabpfn = int(rules.get("max_rows_for_tabpfn", 10000))
        anomaly_ratio = None
        if target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
            anomaly_ratio = float((df[target_col] == 1).mean())

        if timestamp_col:
            rec_cv = "TimeSeriesSplit"
        elif group_col:
            rec_cv = "GroupKFold"
        elif anomaly_ratio is not None and anomaly_ratio < 0.05:
            rec_cv = "StratifiedKFold"
        else:
            rec_cv = str(rules.get("cv_strategy", "StratifiedKFold"))

        if use_streaming:
            rec_pathway = "Adaptive Baseline (Streaming)"
        elif n_rows <= max_tabpfn:
            rec_pathway = "TabPFN + AutoGluon A/B"
        else:
            rec_pathway = "AutoGluon Ensemble"

        problem_type = resolve_task_type(df, target_col) if target_col else "unsupervised"
        fallback_plan = AgentStrategyPlan(
            resolved_domain=resolved_domain,  # type: ignore[arg-type]
            problem_type=problem_type,
            recommended_cv=rec_cv,
            recommended_pathway=rec_pathway,
            rationale=(
                f"{domain_note} DKB max_rows_for_tabpfn={max_tabpfn}, "
                f"threshold={rules.get('anomaly_threshold')}, dataset_rows={n_rows}."
            ),
        )

        if self.mode == "rule_based":
            return fallback_plan, dkb_policy, False, None

        compact = {
            "rows": n_rows,
            "cols": int(df.shape[1]),
            "columns": list(df.columns[:25]),
            "target_col": target_col,
            "timestamp_col": timestamp_col,
            "group_col": group_col,
            "anomaly_ratio": anomaly_ratio,
            "dkb_policy": dkb_policy,
            "use_streaming": use_streaming,
        }
        prompt = (
            "You are the Master Planning Agent for a 5-layer Predictive Analysis Framework.\n"
            "Inspect this compact dataset & DKB summary (no raw rows) and return a structured AgentStrategyPlan.\n"
            f"Summary: {json.dumps(compact, default=str)}"
        )
        parsed, llm_used, note = self._call_llm_json(prompt, AgentStrategyPlan)
        if parsed is not None and isinstance(parsed, AgentStrategyPlan):
            # Re-fetch DKB policy if LLM chose a different valid domain
            if parsed.resolved_domain != resolved_domain:
                dkb_policy = inspect_dkb_policy.invoke({"domain": parsed.resolved_domain})
            return parsed, dkb_policy, llm_used, note
        return fallback_plan, dkb_policy, False, note

    def propose_features(
        self,
        df: pd.DataFrame,
        eda_report: dict[str, Any],
        target_col: str | None,
        domain: str,
    ) -> tuple[AgentFeaturePlan, bool, str | None]:
        """Generate domain-aware + skewness/correlation-ranked feature proposals."""
        def _quote_col(col_name: Any) -> str:
            s = str(col_name)
            return s if s.isidentifier() else f"`{s}`"

        def _safe_feat_name(raw_name: str) -> str:
            cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw_name)).strip("_")
            if not cleaned or cleaned[0].isdigit():
                cleaned = f"feat_{cleaned or 'x'}"
            return cleaned[:64]

        num_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c != target_col
            and not _is_id_column(c)
            and df[c].nunique(dropna=True) > 1
        ]
        proposals: list[FeatureProposalItem] = []

        # 1. Domain Physics / Finance Templates
        cols_map = {str(c).lower(): c for c in num_cols}
        volt_col = next((v for k, v in cols_map.items() if "voltage_mean" in k or k == "voltage"), None)
        curr_col = next((v for k, v in cols_map.items() if "current" in k), None)
        temp_col = next((v for k, v in cols_map.items() if "temp" in k), None)
        inc_col = next((v for k, v in cols_map.items() if "income" in k), None)
        debt_col = next((v for k, v in cols_map.items() if "debt" in k), None)

        if volt_col and curr_col:
            qv, qc = _quote_col(volt_col), _quote_col(curr_col)
            proposals.append(
                FeatureProposalItem(
                    name="electrical_power_proxy",
                    operation="multiply",
                    inputs=[str(volt_col), str(curr_col)],
                    expression=f"{qv} * {qc}",
                    reason="IoT physical law P = V * I captures load anomalies.",
                )
            )
            proposals.append(
                FeatureProposalItem(
                    name="resistance_proxy",
                    operation="ratio",
                    inputs=[str(volt_col), str(curr_col)],
                    expression=f"{qv} / (({qc} ** 2 + 0.01) ** 0.5)",
                    reason="IoT physical law R = V / I detects internal degradation.",
                )
            )
        if temp_col and curr_col:
            qt, qc = _quote_col(temp_col), _quote_col(curr_col)
            proposals.append(
                FeatureProposalItem(
                    name="thermal_load_index",
                    operation="multiply",
                    inputs=[str(temp_col), str(curr_col)],
                    expression=f"{qt} * ({qc} ** 2 + 1.0) ** 0.5",
                    reason="Thermal stress interaction (temperature x current magnitude).",
                )
            )
        if inc_col and debt_col:
            qi, qd = _quote_col(inc_col), _quote_col(debt_col)
            proposals.append(
                FeatureProposalItem(
                    name="ratio_income_debt",
                    operation="ratio",
                    inputs=[str(inc_col), str(debt_col)],
                    expression=f"{qi} / (({qd} ** 2 + 1.0) ** 0.5)",
                    reason="Finance solvency ratio between income and debt.",
                )
            )

        # 2. Data-driven statistical fallback (top correlated / high skew columns)
        if len(proposals) < 2 and len(num_cols) >= 2:
            top_corr_pairs = eda_report.get("correlations", {}).get("top_correlated", [])
            ranked_cols = [feat for feat, _ in top_corr_pairs if feat in num_cols]
            for c in num_cols:
                if c not in ranked_cols:
                    ranked_cols.append(c)
            c0, c1 = ranked_cols[0], ranked_cols[1]
            q0, q1 = _quote_col(c0), _quote_col(c1)
            n0, n1 = _safe_feat_name(str(c0)), _safe_feat_name(str(c1))
            proposals.append(
                FeatureProposalItem(
                    name=f"{n0}_div_{n1}",
                    operation="ratio",
                    inputs=[str(c0), str(c1)],
                    expression=f"{q0} / (({q1} ** 2 + 1.0) ** 0.5)",
                    reason=f"Top statistical interaction ratio between {c0} and {c1}.",
                )
            )
            proposals.append(
                FeatureProposalItem(
                    name=f"{n0}_x_{n1}",
                    operation="multiply",
                    inputs=[str(c0), str(c1)],
                    expression=f"{q0} * {q1}",
                    reason=f"Multiplicative interaction for joint extreme detection ({c0} x {c1}).",
                )
            )

        # Deduplicate and cap at 3
        seen_names: set[str] = set()
        unique_proposals: list[FeatureProposalItem] = []
        for item in proposals:
            if item.name not in seen_names and item.name not in df.columns:
                seen_names.add(item.name)
                unique_proposals.append(item)

        fallback_plan = AgentFeaturePlan(
            problem_type="binary_classification" if target_col else "unsupervised_anomaly",
            reasoning=(
                f"Combined '{domain}' domain physics/templates with EDA correlation ranking "
                f"across {len(num_cols)} numeric columns."
            ),
            features=unique_proposals[:3],
        )

        if self.mode == "rule_based" or len(num_cols) < 2:
            return fallback_plan, False, None

        skew_map = {
            c: round(float(df[c].dropna().skew()), 3)
            for c in num_cols[:10]
            if df[c].dropna().shape[0] > 2
        }
        compact_profile = {
            "rows": int(len(df)),
            "domain": domain,
            "target_col": target_col,
            "numeric_columns": num_cols[:12],
            "skewness": skew_map,
            "top_correlations": eda_report.get("correlations", {}).get("top_correlated", [])[:5],
            "already_planned": [f.name for f in unique_proposals[:3]],
        }
        prompt = (
            "You are the Feature Engineering Agent.\n"
            "Propose up to 3 safe arithmetic features using ONLY column names from numeric_columns "
            "and operators (+, -, *, /, **).\n"
            f"Profile: {json.dumps(compact_profile, default=str)}"
        )
        parsed, llm_used, note = self._call_llm_json(prompt, AgentFeaturePlan)
        if parsed is not None and isinstance(parsed, AgentFeaturePlan) and parsed.features:
            valid_feats = [
                f for f in parsed.features if all(inp in df.columns for inp in f.inputs)
            ]
            if valid_feats:
                parsed.features = valid_feats[:3]
                return parsed, llm_used, note
        return fallback_plan, False, note

    def advise_drift_action(
        self,
        drift_report: dict[str, Any],
        domain: str,
    ) -> tuple[AgentDriftActionPlan, bool, str | None]:
        """Decide operational next action based on drift severity."""
        drifted = drift_report.get("drifted_features", [])
        evaluated = max(int(drift_report.get("evaluated_feature_count", 0)), 1)
        drift_ratio = len(drifted) / evaluated
        max_psi = max(
            (float(v.get("psi", 0.0)) for v in drift_report.get("feature_results", {}).values()),
            default=0.0,
        )

        if not drifted:
            fallback = AgentDriftActionPlan(
                severity="LOW",
                recommended_action="Baseline healthy — keep current model active.",
                retraining_required=False,
                explanation="All monitored features passed KS and PSI checks.",
            )
        elif drift_ratio >= 0.5 or max_psi >= 1.0:
            fallback = AgentDriftActionPlan(
                severity="HIGH",
                recommended_action=f"Trigger model retraining & refresh '{domain}' drift baseline.",
                retraining_required=True,
                explanation=f"{len(drifted)}/{evaluated} features drifted (max PSI={max_psi:.2f} >= 1.0).",
            )
        else:
            fallback = AgentDriftActionPlan(
                severity="MEDIUM",
                recommended_action="Increase monitoring frequency and inspect drifted features.",
                retraining_required=False,
                explanation=f"{len(drifted)}/{evaluated} features shifted moderately (max PSI={max_psi:.2f}).",
            )

        if self.mode == "rule_based":
            return fallback, False, None

        compact = {
            "domain": domain,
            "drifted_features": drifted,
            "evaluated_feature_count": evaluated,
            "max_psi": round(max_psi, 4),
        }
        prompt = (
            "You are the MLOps Drift Remediation Agent.\n"
            "Given this drift summary, return an AgentDriftActionPlan.\n"
            f"Summary: {json.dumps(compact)}"
        )
        parsed, llm_used, note = self._call_llm_json(prompt, AgentDriftActionPlan)
        if parsed is not None and isinstance(parsed, AgentDriftActionPlan):
            return parsed, llm_used, note
        return fallback, False, note

    def plan_modelling(
        self,
        df: pd.DataFrame,
        eda_report: dict[str, Any],
        target_col: str | None,
        timestamp_col: str | None,
        group_col: str | None,
        domain: str,
        use_streaming: bool,
        dkb_rules: dict[str, Any],
    ) -> tuple[AgentModellingPlan, bool, str | None]:
        """Dynamically select modelling task, preprocessing, and model arena portfolio for any dataset."""
        task_type = resolve_task_type(df, target_col) if (target_col and target_col in df.columns) else "unsupervised"
        n_rows = int(len(df))
        n_cols = int(df.shape[1])

        outlier_total = int((eda_report.get("outliers") or {}).get("summary", 0))
        num_count = max(len(df.select_dtypes(include=[np.number]).columns), 1)
        outlier_rate = outlier_total / max(n_rows * num_count, 1)
        scaler: Literal["standard", "robust"] = "robust" if outlier_rate > 0.08 else "standard"

        if use_streaming or task_type == "unsupervised":
            task_type = "unsupervised"
            primary_metric = "silhouette_score"
            if use_streaming:
                candidates = ["AdaptiveBaseline"]
                why = f"Streaming mode active -> low-latency AdaptiveBaseline (window={dkb_rules.get('rolling_window_size', 10)})."
            else:
                candidates = ["IsolationForest", "AdaptiveBaseline"]
                if n_rows <= 4000 and num_count >= 2:
                    candidates.append("LocalOutlierFactor")
                why = f"No labeled target detected ({n_rows}x{n_cols}, outlier_rate={outlier_rate:.1%}) -> Agent unsupervised consensus arena {candidates}."
        elif task_type == "regression":
            primary_metric = "r2"
            if n_rows > 12000:
                candidates = ["HistGradientBoostingRegressor", "RidgeRegression", "RandomForestRegressor"]
            elif outlier_rate > 0.10:
                candidates = ["HistGradientBoostingRegressor", "HuberRegressor", "RandomForestRegressor", "ExtraTreesRegressor"]
            else:
                candidates = ["HistGradientBoostingRegressor", "RandomForestRegressor", "ExtraTreesRegressor", "RidgeRegression"]
            why = f"Continuous target '{target_col}' detected ({n_rows}x{n_cols}, scaler={scaler}) -> Agent regression arena comparing {candidates}."
        elif task_type == "multiclass":
            primary_metric = "macro_f1"
            if n_rows > 12000:
                candidates = ["HistGradientBoosting", "LogisticRegression", "RandomForest"]
            else:
                candidates = ["HistGradientBoosting", "RandomForest", "ExtraTrees", "LogisticRegression"]
            why = f"Multi-class target '{target_col}' detected ({n_rows}x{n_cols}, scaler={scaler}) -> Agent multiclass arena comparing {candidates}."
        else:  # binary
            primary_metric = "f1" if domain in ("finance_fraud", "iot_streaming") else "roc_auc"
            if n_rows > 12000:
                candidates = ["HistGradientBoosting", "LogisticRegression", "RandomForest"]
            else:
                candidates = ["HistGradientBoosting", "RandomForest", "ExtraTrees", "LogisticRegression"]
            why = f"Binary target '{target_col}' ({n_rows}x{n_cols}, metric={primary_metric}, scaler={scaler}) -> Agent classification arena comparing {candidates}."

        fallback_plan = AgentModellingPlan(
            task_type=task_type,  # type: ignore[arg-type]
            primary_metric=primary_metric,
            scaler=scaler,
            candidate_models=candidates,
            reasoning=why,
        )

        if self.mode == "rule_based":
            return fallback_plan, False, None

        compact = {
            "task_type": task_type,
            "rows": n_rows,
            "cols": n_cols,
            "domain": domain,
            "target_col": target_col,
            "timestamp_col": timestamp_col,
            "group_col": group_col,
            "outlier_rate": round(outlier_rate, 4),
            "top_correlations": (eda_report.get("correlations") or {}).get("top_correlated", [])[:5],
            "available_models": candidates,
            "suggested_metric": primary_metric,
        }
        prompt = (
            "You are the Autonomous Layer 3 Modelling Agent.\n"
            "Given this dataset profile and EDA summary, choose `task_type`, `primary_metric`, "
            "`scaler` ('standard' or 'robust'), at least 2 `candidate_models` from `available_models`, and concise `reasoning`.\n"
            f"Summary: {json.dumps(compact, default=str)}"
        )
        parsed, llm_used, note = self._call_llm_json(prompt, AgentModellingPlan)
        if parsed is not None and isinstance(parsed, AgentModellingPlan):
            valid_cands = [m for m in parsed.candidate_models if m in candidates]
            parsed.task_type = task_type  # keep validated dataset task type consistent
            parsed.candidate_models = valid_cands or candidates
            return parsed, llm_used, note
        return fallback_plan, False, note


# ---------------------------------------------------------------------------
# LangGraph Shared Pipeline State
# ---------------------------------------------------------------------------
class PipelineState(TypedDict, total=False):
    run_id: str
    mlflow_run_id: str | None
    dataset_name: str
    target_col: str | None
    target_cols: list[str] | None
    unsupervised_mode: bool
    timestamp_col: str | None
    group_col: str | None
    approved_cleaning_ids: list[str] | None
    rejected_cleaning_ids: list[str] | None
    domain: str
    requested_domain: str
    dkb_policy: dict[str, Any]
    strategy_plan: dict[str, Any]
    use_streaming: bool
    threshold: float
    agent_mode: str
    llm_model: str | None
    api_key: str | None
    simulate_bad_feature: bool

    df_raw: pd.DataFrame
    df_validated: pd.DataFrame
    df_engineered: pd.DataFrame

    validation_report: dict[str, Any]
    validation_status: str
    remediation_notes: list[str]

    eda_report: dict[str, Any]
    feature_plan: dict[str, Any]
    planned_features: list[dict[str, Any]]
    bad_features_injected: bool
    gate_result: dict[str, Any]
    gate_status: str
    gate_attempts: int

    modelling_plan: dict[str, Any]
    modelling_decision: dict[str, Any]
    pipeline_result: dict[str, Any]
    reporting_result: dict[str, Any]
    layer5_summary: dict[str, Any]
    drift_report: dict[str, Any]
    drift_action_plan: dict[str, Any]

    node_statuses: dict[str, str]
    agent_decisions: list[dict[str, Any]]
    stopped_early: bool
    error: str | None


# ---------------------------------------------------------------------------
# Live Visual Graphviz Flowchart Builder
# ---------------------------------------------------------------------------
def build_pipeline_graphviz(
    node_statuses: dict[str, str] | None = None,
    modelling_decision: dict[str, Any] | None = None,
    gate_attempts: int = 0,
) -> str:
    """Render live color-coded Graphviz DOT diagram of the upgraded LangGraph workflow."""
    statuses = node_statuses or {}
    palette = {
        "pending": ("#F1F5F9", "#94A3B8", "#334155"),
        "running": ("#FEF3C7", "#D97706", "#78350F"),
        "passed": ("#DCFCE7", "#16A34A", "#14532D"),
        "warning": ("#FFEDD5", "#EA580C", "#7C2D12"),
        "retrying": ("#FFEDD5", "#EA580C", "#7C2D12"),
        "failed": ("#FEE2E2", "#DC2626", "#7F1D1D"),
        "skipped": ("#E2E8F0", "#64748B", "#475569"),
    }

    def _style(node_key: str) -> str:
        st_name = statuses.get(node_key, "pending")
        fill, border, font = palette.get(st_name, palette["pending"])
        return f'style="filled,rounded", fillcolor="{fill}", color="{border}", fontcolor="{font}", penwidth=2'

    route_label = (modelling_decision or {}).get("route_label", "Decision Router")
    repair_edge_style = (
        'color="#EA580C", penwidth=2.5, style="bold"'
        if gate_attempts > 1
        else 'color="#94A3B8", style="dashed"'
    )
    remed_edge_style = (
        'color="#D97706", penwidth=2.0, style="bold"'
        if statuses.get("auto_remediate") == "passed"
        else 'color="#94A3B8", style="dashed"'
    )

    return f"""
digraph Agentic5Layers {{
    rankdir=TB;
    bgcolor="transparent";
    nodesep=0.55;
    ranksep=0.65;
    pad="0.25,0.20";
    node [shape=box, fontname="Segoe UI", fontsize=14, margin="0.24,0.14", height=0.65];
    edge [fontname="Segoe UI", fontsize=11, color="#64748B", penwidth=1.6];

    planner [label="🧠 Supervisor Agent\\n(DKB + Schema + MD5)", {_style("planner")}];
    l1 [label="🛡️ Layer 1\\nValidation", {_style("layer1_validation")}];
    remed [label="🧹 Auto-Remediate\\n(Inf / NaN Clean)", {_style("auto_remediate")}];
    l2 [label="🔬 Layer 2\\nEDA + Feature Plan", {_style("layer2_analysis")}];

    gate [label="🚧 Verification Gate\\n(Leak / Dup / Inf)", shape=diamond, margin="0.22,0.16", {_style("feature_gate")}];
    l3 [label="⚙️ Layer 3\\n{route_label}", {_style("layer3_modelling")}];
    l4 [label="📝 Layer 4\\nSHAP + HTML Report", {_style("layer4_reporting")}];
    l5 [label="📦 Layer 5\\nMLflow + Drift Advisor", {_style("layer5_versioning")}];
    repair [label="🔧 Self-Repair\\nAgent Loop", {_style("repair_features")}];

    {{ rank=same; planner; l1; remed; l2; }}
    {{ rank=same; gate; l3; l4; l5; }}

    planner -> l1;
    l1 -> remed [label="WARN", {remed_edge_style}];
    remed -> l2 [{remed_edge_style}];
    l1 -> l2 [label="PASS"];
    l2 -> gate;
    gate -> l3 [label="PASS / WARN"];
    l3 -> l4;
    l4 -> l5;
    gate -> repair [label="FAIL", {repair_edge_style}];
    repair -> gate [label="Re-check", {repair_edge_style}];
}}
"""


# ---------------------------------------------------------------------------
# Deterministic Feature Verification Gate
# ---------------------------------------------------------------------------
def _verify_engineered_features(
    df_validated: pd.DataFrame,
    df_engineered: pd.DataFrame,
    planned_features: list[dict[str, Any]],
    target_col: str | None,
) -> dict[str, Any]:
    checks: list[dict[str, str]] = []
    failing_features: list[str] = []

    if len(df_engineered) != len(df_validated):
        checks.append(
            {
                "check": "row_count_preserved",
                "level": "FAIL",
                "details": f"Row count changed {len(df_validated)} -> {len(df_engineered)}",
            }
        )
    else:
        checks.append({"check": "row_count_preserved", "level": "PASS", "details": f"{len(df_engineered)} rows"})

    seen_signatures: dict[str, str] = {}
    for feat in planned_features:
        name = feat["name"]
        if name not in df_engineered.columns:
            checks.append({"check": f"exists:{name}", "level": "FAIL", "details": "Missing engineered column"})
            failing_features.append(name)
            continue

        col = df_engineered[name]
        if pd.api.types.is_numeric_dtype(col):
            arr = col.to_numpy(dtype=float)
            if np.isinf(arr).any():
                checks.append({"check": f"finite:{name}", "level": "FAIL", "details": "Contains +/-inf values"})
                failing_features.append(name)
                continue
            nan_ratio = float(col.isna().mean())
            if nan_ratio >= 1.0:
                checks.append({"check": f"nan:{name}", "level": "FAIL", "details": "100% NaN column"})
                failing_features.append(name)
                continue
            if col.nunique(dropna=True) <= 1:
                checks.append({"check": f"variance:{name}", "level": "FAIL", "details": "Zero-variance constant feature"})
                failing_features.append(name)
                continue

            # Duplicate check against earlier engineered columns
            sig = f"{round(float(col.mean()), 6)}_{round(float(col.std() or 0.0), 6)}"
            if sig in seen_signatures:
                checks.append(
                    {
                        "check": f"duplicate:{name}",
                        "level": "FAIL",
                        "details": f"Duplicate statistical signature of {seen_signatures[sig]}",
                    }
                )
                failing_features.append(name)
                continue
            seen_signatures[sig] = name

            if target_col and target_col in df_engineered.columns and pd.api.types.is_numeric_dtype(df_engineered[target_col]):
                corr = abs(float(col.fillna(0).corr(df_engineered[target_col].fillna(0))))
                if np.isfinite(corr) and corr > 0.98:
                    checks.append(
                        {
                            "check": f"leakage:{name}",
                            "level": "FAIL",
                            "details": f"Suspected target leakage (|r|={corr:.4f} > 0.98)",
                        }
                    )
                    failing_features.append(name)
                    continue
        checks.append({"check": f"verified:{name}", "level": "PASS", "details": "Finite, unique, non-constant, no leakage"})

    levels = [c["level"] for c in checks]
    overall = "FAIL" if "FAIL" in levels else ("WARN" if "WARN" in levels else "PASS")
    return {
        "status": overall,
        "checks": checks,
        "failing_features": list(dict.fromkeys(failing_features)),
    }


# ---------------------------------------------------------------------------
# LangGraph Orchestrator
# ---------------------------------------------------------------------------
class AgentOrchestrator:
    """Builds and executes the upgraded LangGraph 5-layer supervisor agent."""

    def __init__(self, workspace_dir: str | os.PathLike[str] | None = None) -> None:
        default_ws = Path(__file__).resolve().parent / "layer5_versioning" / "ui_artifacts"
        self.workspace_dir = Path(workspace_dir) if workspace_dir else default_ws
        self.layer5 = Layer5Pipeline(
            workspace_dir=self.workspace_dir,
            experiment_name="Autonomous_5Layer_Agent",
            lock_readonly=True,
            console_logging=False,
        )
        self.graph = self._build_graph()

    @staticmethod
    def _record_decision(
        decisions: list[dict[str, Any]],
        layer: str,
        node: str,
        decision: str,
        reason: str,
        duration_ms: float,
        llm_used: bool = False,
    ) -> list[dict[str, Any]]:
        updated = list(decisions)
        updated.append(
            {
                "step": len(updated) + 1,
                "layer": layer,
                "node": node,
                "decision": decision,
                "reason": reason,
                "llm_used": llm_used,
                "duration_ms": round(duration_ms, 2),
                "timestamp": _utc_now_iso(),
            }
        )
        return updated

    def _planner_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        df_raw = state["df_raw"].copy()
        run_id = state["run_id"]
        explicit_tcols = state.get("target_cols")
        req_target = (
            "__UNSUPERVISED__"
            if state.get("unsupervised_mode")
            else (explicit_tcols[0] if explicit_tcols else state.get("target_col"))
        )
        target_col, ts_col, grp_col = _detect_roles(
            df_raw,
            req_target,
            state.get("timestamp_col"),
            state.get("group_col"),
        )

        brain = AgentBrain(
            mode=state.get("agent_mode", "rule_based"),  # type: ignore[arg-type]
            model_name=state.get("llm_model"),
            api_key=state.get("api_key"),
        )
        strategy, dkb_policy, llm_used, llm_note = brain.plan_strategy(
            df=df_raw,
            requested_domain=state.get("requested_domain", state.get("domain", "auto")),
            target_col=target_col,
            timestamp_col=ts_col,
            group_col=grp_col,
            use_streaming=bool(state.get("use_streaming", False)),
        )
        resolved_domain = strategy.resolved_domain

        ml_run_id = self.layer5.tracker.start_run(
            run_name=f"agent_{run_id}",
            tags={
                "agent_mode": state.get("agent_mode", "rule_based"),
                "domain": resolved_domain,
            },
        )
        ingested = self.layer5.ingest_dataset(
            df=df_raw,
            dataset_name=state.get("dataset_name", "uploaded_dataset"),
            mlflow_run_id=ml_run_id,
        )
        self.layer5.tracker.log_params(
            {
                "agent.mode": state.get("agent_mode", "rule_based"),
                "agent.run_id": run_id,
                "agent.resolved_domain": resolved_domain,
                "agent.recommended_cv": strategy.recommended_cv,
                "agent.recommended_pathway": strategy.recommended_pathway,
                "resolved.target_col": target_col,
                "resolved.timestamp_col": ts_col,
                "resolved.group_col": grp_col,
            },
            run_id=ml_run_id,
        )

        statuses = dict(state.get("node_statuses", {}))
        statuses["planner"] = "passed"
        statuses["layer1_validation"] = "running"

        elapsed = (time.perf_counter() - t0) * 1000.0
        reason = (
            f"{strategy.rationale} Mapped target={target_col!r}, timestamp={ts_col!r}, group={grp_col!r}. "
            f"Strategy: CV={strategy.recommended_cv}, Pathway={strategy.recommended_pathway}. "
            f"MD5={ingested['md5'][:12]}..., masked PII={ingested['masked_columns']}."
        )
        if llm_note:
            reason += f" ({llm_note})"

        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Supervisor Planner & DKB",
            node="planner",
            decision=f"Domain: {resolved_domain} | Plan: {strategy.recommended_pathway}",
            reason=reason,
            duration_ms=elapsed,
            llm_used=llm_used,
        )
        return {
            "mlflow_run_id": ml_run_id,
            "domain": resolved_domain,
            "dkb_policy": dkb_policy,
            "strategy_plan": strategy.model_dump(),
            "target_col": target_col,
            "timestamp_col": ts_col,
            "group_col": grp_col,
            "layer5_summary": {
                "mlflow_run_id": ml_run_id,
                "dataset_md5": ingested["md5"],
                "masked_columns": ingested["masked_columns"],
                "masked_preview_df": ingested["masked_preview_df"],
                "tracking_uri": self.layer5.tracker.tracking_uri,
            },
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _layer1_validation_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        df = state["df_raw"].copy()
        statuses = dict(state.get("node_statuses", {}))

        with agent_context(agent_id="layer1_validation_agent", run_id=run_id, stage="validation"):
            with timed_block("agent:layer1_validation", logger=self.layer5.logger):
                report = layer1_validate(
                    df,
                    target_col=state.get("target_col"),
                    timestamp_col=state.get("timestamp_col"),
                    group_col=state.get("group_col"),
                    target_cols=state.get("target_cols"),
                    unsupervised=bool(state.get("unsupervised_mode", False)),
                    agent_mode=state.get("agent_mode", "rule_based"),  # type: ignore[arg-type]
                    llm_model=state.get("llm_model"),
                    api_key=state.get("api_key"),
                    approved_cleaning_ids=state.get("approved_cleaning_ids"),
                    rejected_cleaning_ids=state.get("rejected_cleaning_ids"),
                    dataset_name=state.get("dataset_name", "uploaded_dataset"),
                )

        df_working = report.get("df_cleaned") if isinstance(report.get("df_cleaned"), pd.DataFrame) else df
        is_valid = bool(report.get("is_valid", False))
        warnings = list(report.get("warnings", []))
        errors = list(report.get("errors", []))
        has_inf_or_missing = any(
            df_working.iloc[:, i].isna().any()
            or (pd.api.types.is_numeric_dtype(df_working.iloc[:, i]) and np.isinf(df_working.iloc[:, i]).any())
            for i in range(df_working.shape[1])
        )

        # Errors that the Auto-Remediate node can safely repair (e.g. +/-inf) must not
        # hard-stop the pipeline. Only unrecoverable errors (empty data, duplicate
        # headers, implausible negative values, etc.) should halt execution.
        findings = report.get("validation_findings") or []
        recommended = report.get("recommended_cleaning") or []
        remediable_columns: set[str] = set()
        remediable_action_types = {"replace_inf", "impute_missing", "trim_whitespace", "deduplicate_columns", "cast_dtype", "standardize_categorical"}
        has_dedup_cols_action = False
        for rec in recommended:
            atype = str(rec.get("action_type"))
            if atype in remediable_action_types:
                remediable_columns.update(str(c) for c in (rec.get("target_columns") or []))
                if atype == "deduplicate_columns":
                    has_dedup_cols_action = True

        def _is_recoverable_error(finding: dict[str, Any]) -> bool:
            if finding.get("id") == "duplicate_columns" and has_dedup_cols_action:
                return True
            if finding.get("category") != "invalid_values":
                return False
            cols = [str(c) for c in (finding.get("affected_columns") or [])]
            return bool(cols) and all(c in remediable_columns for c in cols)

        if findings:
            blocking_findings = [
                f for f in findings
                if f.get("severity") == "error" and not _is_recoverable_error(f)
            ]
            has_blocking_errors = len(blocking_findings) > 0
        else:
            # Legacy/defensive fallback when detailed findings are unavailable.
            has_blocking_errors = bool(errors) and not remediable_columns

        if has_blocking_errors:
            v_status = "FAIL"
            statuses["layer1_validation"] = "failed"
            statuses["auto_remediate"] = "skipped"
            stopped = True
        elif errors or warnings or has_inf_or_missing:
            v_status = "WARNING"
            statuses["layer1_validation"] = "warning"
            statuses["auto_remediate"] = "running"
            stopped = False
        else:
            v_status = "PASS"
            statuses["layer1_validation"] = "passed"
            statuses["auto_remediate"] = "skipped"
            statuses["layer2_analysis"] = "running"
            stopped = False

        self.layer5.checkpoints.save_checkpoint(
            run_id=run_id,
            stage_name="layer1_validation",
            dataframe=df_working,
            state={"validation_status": v_status, "errors": errors, "warnings": warnings},
        )
        if state.get("mlflow_run_id"):
            self.layer5.tracker.log_param("layer1.status", v_status, run_id=state["mlflow_run_id"])

        elapsed = (time.perf_counter() - t0) * 1000.0
        llm_status = report.get("llm_status") or {}
        l1_llm_used = bool(llm_status.get("llm_used", False))
        reason = (
            f"Verdict={v_status}. Target type={report.get('detected_target_type')}, "
            f"missing_ratio={report.get('data_profile', {}).get('missing_ratio', 0):.2%}, "
            f"warnings={len(warnings)}, errors={len(errors)}. "
            f"({llm_status.get('status_message', 'Deterministic check')})"
        )
        if v_status == "WARNING":
            reason += " Routing to Auto-Remediate Agent before Layer 2."
        elif stopped:
            reason += f" Halting pipeline safely: {'; '.join(errors)}"

        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 1: Validation",
            node="layer1_validation",
            decision=f"Validation Verdict: {v_status}",
            reason=reason,
            duration_ms=elapsed,
            llm_used=l1_llm_used,
        )
        return {
            "df_validated": df_working,
            "validation_report": report,
            "validation_status": v_status,
            "target_col": report.get("target_col", state.get("target_col")),
            "target_cols": report.get("target_cols", state.get("target_cols")),
            "stopped_early": stopped,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _auto_remediate_node(self, state: PipelineState) -> dict[str, Any]:
        """Autonomously sanitize +/-inf, whitespace, and missing feature values when Layer 1 warns."""
        t0 = time.perf_counter()
        run_id = state["run_id"]
        df = state["df_validated"].copy()
        target_set = {state.get("target_col"), *(state.get("target_cols") or [])}
        notes: list[str] = []

        # Deduplicate column headers if duplicate names exist so downstream df[col] returns a Series
        if df.columns.duplicated().any():
            new_cols: list[str] = []
            seen: dict[str, int] = {}
            for raw_c in df.columns:
                c_str = str(raw_c)
                cnt = seen.get(c_str, 0) + 1
                seen[c_str] = cnt
                new_cols.append(c_str if cnt == 1 else f"{c_str}__dup{cnt - 1}")
            df.columns = new_cols
            notes.append("Deduplicated repeated column header(s)")

        inf_fixed = 0
        nan_fixed = 0
        ws_trimmed = 0
        cast_fixed = 0
        for col in df.select_dtypes(include=[np.number]).columns:
            num_arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            inf_mask = np.isinf(num_arr)
            if inf_mask.any():
                inf_fixed += int(inf_mask.sum())
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if col not in target_set and df[col].isna().any():
                n_na = int(df[col].isna().sum())
                nan_fixed += n_na
                med = pd.to_numeric(df[col], errors="coerce").median()
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0 if pd.isna(med) else med)

        for col in list(df.select_dtypes(exclude=[np.number]).columns):
            if pd.api.types.is_datetime64_any_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                continue
            non_na = df[col].notna()
            if non_na.any():
                raw_s = df.loc[non_na, col].astype(str)
                stripped_s = raw_s.str.strip()
                changed = int((raw_s != stripped_s).sum())
                if changed:
                    ws_trimmed += changed
                    df.loc[non_na, col] = stripped_s
                    df.loc[non_na & (df[col] == ""), col] = np.nan
            # Cast non-target, non-timestamp numeric-as-string columns cleanly to float
            if col not in target_set and col != state.get("timestamp_col") and not any(
                kw in str(col).lower() for kw in ("time", "date", "timestamp", "created_at", "updated_at")
            ):
                s_non_na = df[col].dropna().astype(str).str.strip()
                if len(s_non_na) > 0:
                    sample_s = s_non_na.head(500).str.replace(r"[,$]", "", regex=True)
                    num_ratio = float(pd.to_numeric(sample_s, errors="coerce").notna().mean())
                    if num_ratio >= 0.85:
                        coerced = pd.to_numeric(
                            df[col].astype(str).str.strip().str.replace(r"[,$]", "", regex=True),
                            errors="coerce",
                        ).replace([np.inf, -np.inf], np.nan)
                        med = coerced.median()
                        df[col] = coerced.fillna(0.0 if pd.isna(med) else float(med))
                        cast_fixed += 1
                        continue
            if col not in target_set and df[col].isna().any():
                n_na = int(df[col].isna().sum())
                nan_fixed += n_na
                df[col] = df[col].fillna("unknown")

        if inf_fixed:
            notes.append(f"Replaced {inf_fixed} infinite value(s)")
        if cast_fixed:
            notes.append(f"Cast {cast_fixed} numeric-text column(s) to float")
        if ws_trimmed:
            notes.append(f"Trimmed whitespace in {ws_trimmed} cell(s)")
        if nan_fixed:
            notes.append(f"Imputed {nan_fixed} missing feature value(s)")
        if not notes:
            notes.append("Verified schema warnings; dataset preserved safely")

        self.layer5.checkpoints.save_checkpoint(
            run_id=run_id,
            stage_name="auto_remediate",
            dataframe=df,
            state={"remediation_notes": notes},
        )
        statuses = dict(state.get("node_statuses", {}))
        statuses["auto_remediate"] = "passed"
        statuses["layer2_analysis"] = "running"

        elapsed = (time.perf_counter() - t0) * 1000.0
        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Auto-Remediate Agent",
            node="auto_remediate",
            decision=f"Cleaned Data ({inf_fixed} inf, {nan_fixed} NaN)",
            reason="; ".join(notes) + ". Raw data remains preserved in Layer 1 checkpoint.",
            duration_ms=elapsed,
        )
        return {
            "df_validated": df,
            "remediation_notes": notes,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _layer2_analysis_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        df = state["df_validated"].copy()
        target_col = state.get("target_col")
        domain = state.get("domain", "general")
        statuses = dict(state.get("node_statuses", {}))

        with agent_context(agent_id="layer2_analysis_agent", run_id=run_id, stage="analysis"):
            with timed_block("agent:layer2_analysis", logger=self.layer5.logger):
                eda_report = layer2_run(df, target_col=target_col)

        brain = AgentBrain(
            mode=state.get("agent_mode", "rule_based"),  # type: ignore[arg-type]
            model_name=state.get("llm_model"),
            api_key=state.get("api_key"),
        )
        plan, llm_used, llm_note = brain.propose_features(df, eda_report, target_col, domain)
        planned = [f.model_dump() for f in plan.features]

        if state.get("simulate_bad_feature") and not state.get("bad_features_injected"):
            if target_col and target_col in df.columns:
                planned.append(
                    {
                        "name": "leaked_target_proxy",
                        "operation": "multiply",
                        "inputs": [target_col],
                        "expression": f"{target_col} * 1.0",
                        "reason": "Simulated leaked feature to test Gate self-repair.",
                    }
                )
            else:
                planned.append(
                    {
                        "name": "broken_zero_var_feature",
                        "operation": "multiply",
                        "inputs": [],
                        "expression": "0.0",
                        "reason": "Simulated constant feature to test Gate self-repair.",
                    }
                )

        df_eng = df.copy()
        for feat in planned:
            try:
                df_eng[feat["name"]] = _safe_eval_expression(df_eng, feat["expression"])
            except Exception:
                pass

        statuses["layer2_analysis"] = "passed"
        statuses["feature_gate"] = "running"

        elapsed = (time.perf_counter() - t0) * 1000.0
        top_corr = eda_report.get("correlations", {}).get("top_correlated", [])[:2]
        corr_str = ", ".join(f"{feat} ({val:+.2f})" for feat, val in top_corr) if top_corr else "N/A"
        feat_names_str = ", ".join(f["name"] for f in planned) if planned else "none"
        reason = (
            f"{plan.reasoning} Proposed {len(planned)} feature(s): {feat_names_str}. "
            f"Top correlations: {corr_str}."
        )
        if llm_note:
            reason += f" ({llm_note})"

        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 2: Analysis & Feature Plan",
            node="layer2_analysis",
            decision=f"Engineered {len(planned)} Candidate Feature(s)",
            reason=reason,
            duration_ms=elapsed,
            llm_used=llm_used,
        )
        return {
            "df_engineered": df_eng,
            "eda_report": eda_report,
            "feature_plan": plan.model_dump(),
            "planned_features": planned,
            "bad_features_injected": bool(state.get("simulate_bad_feature")),
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _feature_gate_node(self, state: PipelineState) -> dict[str, Any]:
        """Dedicated LangGraph Gate node (supports cycling back from repair_features)."""
        t0 = time.perf_counter()
        run_id = state["run_id"]
        df_val = state["df_validated"]
        df_eng = state["df_engineered"]
        planned = state.get("planned_features", [])
        gate = _verify_engineered_features(df_val, df_eng, planned, state.get("target_col"))
        gate_status = gate["status"]
        attempts = int(state.get("gate_attempts", 0)) + 1

        statuses = dict(state.get("node_statuses", {}))
        statuses["feature_gate"] = "failed" if gate_status == "FAIL" else ("warning" if gate_status == "WARN" else "passed")

        if gate_status == "FAIL" and attempts < 2:
            statuses["repair_features"] = "running"
        else:
            if statuses.get("repair_features") == "pending":
                statuses["repair_features"] = "skipped"
            statuses["layer3_modelling"] = "running"
            applied_defs = {f["name"]: f["expression"] for f in planned if f["name"] in df_eng.columns}
            applied_deps = {f["name"]: f.get("inputs", []) for f in planned if f["name"] in df_eng.columns}
            if applied_defs:
                self.layer5.register_engineered_features(
                    df=df_eng,
                    definitions=applied_defs,
                    dependencies_map=applied_deps,
                    nan_strategy="mean",
                    scaling="standard",
                    mlflow_run_id=state.get("mlflow_run_id"),
                )
            self.layer5.checkpoints.save_checkpoint(
                run_id=run_id,
                stage_name="layer2_analysis",
                dataframe=df_eng,
                state={"gate_status": gate_status, "features": list(applied_defs.keys())},
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        reason = f"Attempt #{attempts}: checked {len(gate['checks'])} gate rules -> {gate_status}."
        if gate["failing_features"]:
            reason += f" Flagged {gate['failing_features']} -> Routing to Self-Repair Agent."
        else:
            reason += " All engineered features verified & registered in Layer 5 Feature Registry."

        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 2: Verification Gate",
            node="feature_gate",
            decision=f"Gate Verdict: {gate_status} (Attempt {attempts})",
            reason=reason,
            duration_ms=elapsed,
        )
        return {
            "gate_result": gate,
            "gate_status": gate_status,
            "gate_attempts": attempts,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _repair_features_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        df_val = state["df_validated"].copy()
        gate = state["gate_result"]
        bad = set(gate.get("failing_features", []))
        kept = [f for f in state.get("planned_features", []) if f["name"] not in bad]

        df_eng = df_val.copy()
        for feat in kept:
            try:
                df_eng[feat["name"]] = _safe_eval_expression(df_eng, feat["expression"])
            except Exception:
                pass

        statuses = dict(state.get("node_statuses", {}))
        statuses["repair_features"] = "passed"
        statuses["feature_gate"] = "running"

        elapsed = (time.perf_counter() - t0) * 1000.0
        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 2: Self-Repair Agent",
            node="repair_features",
            decision=f"Repaired Plan (Dropped {sorted(bad)})",
            reason=f"Removed {sorted(bad)} flagged by Verification Gate and looped back to re-verify {len(kept)} safe feature(s).",
            duration_ms=elapsed,
        )
        return {
            "df_engineered": df_eng,
            "planned_features": kept,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _layer3_modelling_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        df = state["df_engineered"].copy()
        target_col = state.get("target_col")
        ts_col = state.get("timestamp_col")
        grp_col = state.get("group_col")
        domain = state.get("domain", "general")
        use_streaming = bool(state.get("use_streaming", False))
        dkb_rules = (state.get("dkb_policy") or {}).get("rules", load_domain_rules(domain))
        eda_report = state.get("eda_report") or {}

        work_df = df.copy()
        run_target = target_col if (target_col and target_col in work_df.columns) else None
        threshold = float(state.get("threshold", 0.5))

        brain = AgentBrain(
            mode=state.get("agent_mode", "rule_based"),  # type: ignore[arg-type]
            model_name=state.get("llm_model"),
            api_key=state.get("api_key"),
        )
        m_plan, llm_used, llm_note = brain.plan_modelling(
            df=work_df,
            eda_report=eda_report,
            target_col=run_target,
            timestamp_col=ts_col,
            group_col=grp_col,
            domain=domain,
            use_streaming=use_streaming,
            dkb_rules=dkb_rules,
        )
        plan_dict = m_plan.model_dump()
        route_label = f"Agent Arena\\n({m_plan.task_type.title()})"

        with agent_context(agent_id="layer3_modelling_agent", run_id=run_id, stage="modelling"):
            with timed_block("agent:layer3_modelling", logger=self.layer5.logger):
                summary = layer3_run(
                    df=work_df,
                    target_col=run_target,
                    timestamp_col=ts_col,
                    group_col=grp_col,
                    domain=domain,
                    use_streaming=use_streaming,
                    save_results=False,
                    threshold=threshold,
                    agent_plan=plan_dict,
                    eda_report=eda_report,
                )
        summary.pop("_champion_estimator", None)

        ml_run_id = state.get("mlflow_run_id")
        if ml_run_id:
            eval_metrics = summary.get("evaluation_metrics", {})
            num_metrics = {
                f"eval.{k}": float(v)
                for k, v in eval_metrics.items()
                if isinstance(v, (int, float))
            }
            num_metrics["anomaly_count"] = float(summary.get("anomaly_count", 0))
            self.layer5.tracker.log_metrics(num_metrics, run_id=ml_run_id)
            self.layer5.tracker.log_params(
                {
                    "layer3.task_type": summary.get("task_type"),
                    "layer3.champion_model": summary.get("champion_model"),
                    "layer3.cv_strategy": summary.get("cv_metadata", {}).get("strategy"),
                    "layer3.routing": summary.get("routing_decision", {}).get("decision"),
                },
                run_id=ml_run_id,
            )
            self.layer5.tracker.log_dict(summary, "anomaly_summary.json", artifact_path="reports", run_id=ml_run_id)

        self.layer5.checkpoints.save_checkpoint(
            run_id=run_id,
            stage_name="layer3_modelling",
            dataframe=df,
            state={
                "task_type": summary.get("task_type"),
                "champion_model": summary.get("champion_model"),
                "metrics": summary.get("evaluation_metrics"),
            },
        )

        statuses = dict(state.get("node_statuses", {}))
        statuses["layer3_modelling"] = "passed"
        statuses["layer4_reporting"] = "running"

        modelling_decision = {
            "route_label": route_label,
            "task_type": summary.get("task_type", m_plan.task_type),
            "champion_model": summary.get("champion_model", "N/A"),
            "cv_strategy": summary.get("cv_metadata", {}).get("strategy", "N/A"),
            "routing_decision": summary.get("routing_decision", {}),
            "candidates_evaluated": len(summary.get("leaderboard") or []),
        }
        elapsed = (time.perf_counter() - t0) * 1000.0
        eval_m = summary.get("evaluation_metrics") or {}
        metrics_str = ", ".join(
            f"{k.upper().replace('_', '-')}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
            for k, v in list(eval_m.items())[:4]
        ) or "N/A"
        reason = (
            f"{m_plan.reasoning} Evaluators={len(summary.get('leaderboard') or [])}, "
            f"CV={modelling_decision['cv_strategy']}. {metrics_str}."
        )
        if llm_note:
            reason += f" ({llm_note})"
        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 3: Dynamic Agent Arena",
            node="layer3_modelling",
            decision=f"Task: {modelling_decision['task_type']} | Champion: {modelling_decision['champion_model']}",
            reason=reason,
            duration_ms=elapsed,
            llm_used=llm_used,
        )
        return {
            "modelling_plan": plan_dict,
            "modelling_decision": modelling_decision,
            "pipeline_result": summary,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _layer4_reporting_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        model_res = state["pipeline_result"]
        feature_names = model_res.get("feature_names") or [
            c for c in state["df_engineered"].select_dtypes(include=[np.number]).columns if c != state.get("target_col")
        ]

        with agent_context(agent_id="layer4_reporting_agent", run_id=run_id, stage="reporting"):
            with timed_block("agent:layer4_reporting", logger=self.layer5.logger):
                rep_pipe = ReportingPipeline(feature_names=feature_names, title="Autonomous Agentic AI Report")
                eval_cols = [c for c in feature_names if c in state["df_engineered"].columns]
                eval_data = state["df_engineered"][eval_cols] if eval_cols else None
                rep_out = rep_pipe.run(model_res, data=eval_data, feature_names=feature_names)

        report_file = self.workspace_dir / "reports" / f"{run_id}_report.html"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(rep_out.get("html", ""), encoding="utf-8")
        rep_out["html_path"] = str(report_file)

        if state.get("mlflow_run_id"):
            self.layer5.tracker.log_artifact(report_file, artifact_path="reports", run_id=state["mlflow_run_id"])

        self.layer5.checkpoints.save_checkpoint(
            run_id=run_id,
            stage_name="layer4_reporting",
            state={"report_path": str(report_file)},
        )

        statuses = dict(state.get("node_statuses", {}))
        statuses["layer4_reporting"] = "passed"
        statuses["layer5_versioning"] = "running"

        elapsed = (time.perf_counter() - t0) * 1000.0
        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 4: Reporting",
            node="layer4_reporting",
            decision="Built Traceable SHAP & HTML Report",
            reason=f"Generated SHAP/importance + verified narrative summary across {len(feature_names)} feature(s).",
            duration_ms=elapsed,
        )
        return {
            "reporting_result": rep_out,
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    def _layer5_versioning_node(self, state: PipelineState) -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        ml_run_id = state.get("mlflow_run_id")
        domain = state.get("domain", "general")
        df = state.get("df_engineered") if state.get("df_engineered") is not None else state["df_raw"]
        target_col = state.get("target_col")
        statuses = dict(state.get("node_statuses", {}))

        drift_report: dict[str, Any] = {}
        drift_action = AgentDriftActionPlan()
        drift_llm_used = False
        monitor_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c != target_col
            and not _is_id_column(c)
            and c != state.get("timestamp_col")
            and df[c].notna().all()
            and np.isfinite(df[c]).all()
        ][:6]
        if not monitor_cols:
            monitor_cols = [
                c
                for c in df.columns
                if c != target_col and not _is_id_column(c) and 1 < df[c].nunique(dropna=True) <= 200
            ][:6]
        if not monitor_cols:
            monitor_cols = [
                c
                for c in df.columns
                if c != target_col and not _is_id_column(c) and df[c].nunique(dropna=True) > 1
            ][:6]

        if not state.get("stopped_early") and monitor_cols:
            step = max(1, len(df) // 20_000)
            ref_df = df.iloc[::step][monitor_cols].copy() if len(df) > 20_000 else df[monitor_cols].copy()
            self.layer5.fit_and_log_drift_baseline(reference_df=ref_df, mlflow_run_id=ml_run_id)
            split_idx = max(1, int(len(ref_df) * 0.7))
            html_drift = self.workspace_dir / "drift_reports" / f"{run_id}_drift.html"
            drift_report = self.layer5.monitor_drift(
                current_df=ref_df.iloc[split_idx:],
                reference_df=ref_df.iloc[:split_idx],
                mlflow_run_id=ml_run_id,
                html_report_path=html_drift,
            )
            brain = AgentBrain(
                mode=state.get("agent_mode", "rule_based"),  # type: ignore[arg-type]
                model_name=state.get("llm_model"),
                api_key=state.get("api_key"),
            )
            drift_action, drift_llm_used, _ = brain.advise_drift_action(drift_report, domain)

        self.layer5.checkpoints.mark_completed(run_id)
        if ml_run_id:
            self.layer5.tracker.end_run(status="FAILED" if state.get("stopped_early") else "FINISHED")

        statuses["layer5_versioning"] = "passed" if not state.get("stopped_early") else "warning"
        manifest = self.layer5.checkpoints.get_manifest(run_id)
        l5_summary = dict(state.get("layer5_summary") or {})
        l5_summary.update(
            {
                "checkpoint_run_id": run_id,
                "completed_stages": manifest.get("completed_stages", []),
                "registered_features": self.layer5.registry.list_features(),
                "baseline_cols": monitor_cols,
            }
        )

        elapsed = (time.perf_counter() - t0) * 1000.0
        decisions = self._record_decision(
            state.get("agent_decisions", []),
            layer="Layer 5: Versioning & Drift Advisor",
            node="layer5_versioning",
            decision=f"MLOps Locked | Drift Severity: {drift_action.severity}",
            reason=(
                f"Closed MLflow run {ml_run_id}, locked {len(manifest.get('completed_stages', []))} checkpoints read-only. "
                f"Drift Advice: {drift_action.recommended_action} ({drift_action.explanation})"
            ),
            duration_ms=elapsed,
            llm_used=drift_llm_used,
        )
        return {
            "layer5_summary": l5_summary,
            "drift_report": drift_report,
            "drift_action_plan": drift_action.model_dump(),
            "node_statuses": statuses,
            "agent_decisions": decisions,
        }

    @staticmethod
    def _route_after_validation(state: PipelineState) -> str:
        v_status = state.get("validation_status", "PASS")
        if v_status == "FAIL":
            return "stop_to_layer5"
        if state.get("node_statuses", {}).get("auto_remediate") == "running":
            return "remediate"
        return "continue_to_layer2"

    @staticmethod
    def _route_after_gate(state: PipelineState) -> str:
        if state.get("gate_status") == "FAIL" and int(state.get("gate_attempts", 0)) < 2:
            return "repair"
        return "continue_to_layer3"

    def _build_graph(self) -> Any:
        builder = StateGraph(PipelineState)
        builder.add_node("planner", self._planner_node)
        builder.add_node("layer1_validation", self._layer1_validation_node)
        builder.add_node("auto_remediate", self._auto_remediate_node)
        builder.add_node("layer2_analysis", self._layer2_analysis_node)
        builder.add_node("feature_gate", self._feature_gate_node)
        builder.add_node("repair_features", self._repair_features_node)
        builder.add_node("layer3_modelling", self._layer3_modelling_node)
        builder.add_node("layer4_reporting", self._layer4_reporting_node)
        builder.add_node("layer5_versioning", self._layer5_versioning_node)

        builder.set_entry_point("planner")
        builder.add_edge("planner", "layer1_validation")
        builder.add_conditional_edges(
            "layer1_validation",
            self._route_after_validation,
            {
                "stop_to_layer5": "layer5_versioning",
                "remediate": "auto_remediate",
                "continue_to_layer2": "layer2_analysis",
            },
        )
        builder.add_edge("auto_remediate", "layer2_analysis")
        builder.add_edge("layer2_analysis", "feature_gate")
        builder.add_conditional_edges(
            "feature_gate",
            self._route_after_gate,
            {
                "repair": "repair_features",
                "continue_to_layer3": "layer3_modelling",
            },
        )
        # True cycle: repair_features loops back into feature_gate for deterministic re-verification
        builder.add_edge("repair_features", "feature_gate")
        builder.add_edge("layer3_modelling", "layer4_reporting")
        builder.add_edge("layer4_reporting", "layer5_versioning")
        builder.add_edge("layer5_versioning", END)
        return builder.compile()

    def build_initial_state(
        self,
        df: pd.DataFrame,
        dataset_name: str = "uploaded_dataset",
        target_col: str | None = None,
        timestamp_col: str | None = None,
        group_col: str | None = None,
        domain: str = "auto",
        use_streaming: bool = False,
        threshold: float = 0.5,
        agent_mode: Literal["rule_based", "ollama", "gemini"] = "rule_based",
        llm_model: str | None = None,
        api_key: str | None = None,
        simulate_bad_feature: bool = False,
        target_cols: list[str] | None = None,
        unsupervised_mode: bool = False,
        approved_cleaning_ids: list[str] | None = None,
        rejected_cleaning_ids: list[str] | None = None,
    ) -> PipelineState:
        run_id = f"agent_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        return {
            "run_id": run_id,
            "dataset_name": dataset_name,
            "df_raw": df.copy(),
            "target_col": target_col,
            "target_cols": target_cols,
            "unsupervised_mode": unsupervised_mode,
            "timestamp_col": timestamp_col,
            "group_col": group_col,
            "approved_cleaning_ids": approved_cleaning_ids,
            "rejected_cleaning_ids": rejected_cleaning_ids,
            "domain": domain,
            "requested_domain": domain,
            "use_streaming": use_streaming,
            "threshold": threshold,
            "agent_mode": agent_mode,
            "llm_model": llm_model,
            "api_key": api_key,
            "simulate_bad_feature": simulate_bad_feature,
            "bad_features_injected": False,
            "gate_attempts": 0,
            "stopped_early": False,
            "agent_decisions": [],
            "node_statuses": {
                "planner": "running",
                "layer1_validation": "pending",
                "auto_remediate": "pending",
                "layer2_analysis": "pending",
                "feature_gate": "pending",
                "repair_features": "pending",
                "layer3_modelling": "pending",
                "layer4_reporting": "pending",
                "layer5_versioning": "pending",
            },
        }

    def stream_run(self, initial_state: PipelineState) -> Iterator[tuple[str, PipelineState]]:
        """Stream LangGraph node updates live so UI refreshes step by step."""
        merged_state: PipelineState = dict(initial_state)  # type: ignore[assignment]
        for update in self.graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_delta in update.items():
                if isinstance(node_delta, dict):
                    merged_state.update(node_delta)  # type: ignore[typeddict-item]
                yield node_name, merged_state

    def run(
        self,
        df: pd.DataFrame,
        **kwargs: Any,
    ) -> PipelineState:
        """Execute the full 5-layer agent synchronously and return final state."""
        state = self.build_initial_state(df=df, **kwargs)
        final_state = state
        for _, updated in self.stream_run(state):
            final_state = updated
        return final_state
