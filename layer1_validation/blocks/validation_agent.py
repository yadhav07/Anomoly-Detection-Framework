"""Layer 1: LLM-Driven Validation Agent.

The LLM acts as the primary reasoning and decision-making engine for:
1. Dataset understanding from compact metadata & profiling context
2. Intelligent target column identification (univariate, bivariate, multivariate, unsupervised)
3. Target configuration validation & consequence explanation
4. Reasoning over deterministic Python checks (errors vs warnings vs observations)
5. Beginner-friendly decision explanations & approval-gated cleaning recommendations

Deterministic Python/Pandas tools compute all exact statistics, verify findings,
and execute approved cleaning safely without modifying the original dataset.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .checks import (
    apply_approved_cleaning,
    configure_targets,
    detect_fallback_roles,
    infer_column_task_type,
    is_id_like_column,
    run_deterministic_checks,
)
from .data_ingestion import build_llm_dataset_context
from .llm_client import AgentMode, Layer1LLMClient

_SYSTEM_PROMPT = (
    "You are a senior data validation engineer in an anomaly detection framework. "
    "Always reply with a single valid JSON object. Never invent column names or numbers "
    "that are not present in the provided metadata and deterministic evidence. "
    "Explain findings clearly for a beginner without exposing internal chain-of-thought."
)


def _build_fallback_understanding(context: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic fallback understanding used ONLY when LLM is unavailable."""
    cols = context.get("columns", [])
    interpretations: List[Dict[str, Any]] = []
    suspicious: List[Dict[str, str]] = []
    issues: List[str] = []

    num_cnt = 0
    cat_cnt = 0
    dt_cnt = 0
    text_cnt = 0
    for c in cols:
        hint = c.get("semantic_hint", "unknown")
        name = c["name"]
        if hint in ("numeric", "numeric_binary", "numeric_string"):
            num_cnt += 1
        elif hint in ("datetime", "datetime_string"):
            dt_cnt += 1
        elif hint in ("text_or_identifier",):
            text_cnt += 1
        else:
            cat_cnt += 1

        role_hint = "feature"
        if is_id_like_column(name):
            role_hint = "identifier"
            suspicious.append({"column": name, "reason": "Likely row or entity identifier (unsuitable as target or raw numeric feature)."})
        elif hint in ("datetime", "datetime_string"):
            role_hint = "timestamp_candidate"
        elif c.get("unique_count", 0) <= 1:
            role_hint = "constant"
            suspicious.append({"column": name, "reason": "Constant column with <= 1 unique value."})

        interpretations.append(
            {
                "column": name,
                "semantic_type": hint,
                "meaning": f"Column '{name}' (dtype={c.get('dtype')}, unique={c.get('unique_count')}).",
                "role_hint": role_hint,
                "notes": f"Missing: {c.get('null_count', 0)} ({c.get('null_pct', 0)}%).",
            }
        )

    if context.get("missing_ratio", 0) > 0:
        issues.append(f"Dataset has overall missing ratio {context['missing_ratio']:.2%}.")
    if context.get("duplicate_row_count", 0) > 0:
        issues.append(f"Detected {context['duplicate_row_count']} duplicate row(s).")
    if context.get("duplicate_column_names"):
        issues.append(f"Duplicate column names detected: {context['duplicate_column_names']}.")

    return {
        "source": "deterministic_fallback",
        "dataset_purpose": (
            f"Tabular dataset '{context.get('dataset_name', 'uploaded_dataset')}' "
            f"({context.get('row_count', 0)} rows × {context.get('column_count', 0)} columns)."
        ),
        "domain_guess": "general",
        "column_type_breakdown": {
            "numeric": num_cnt,
            "categorical": cat_cnt,
            "datetime": dt_cnt,
            "text_or_id": text_cnt,
        },
        "column_interpretations": interpretations,
        "potential_quality_issues": issues,
        "suspicious_or_irrelevant_columns": suspicious,
        "human_summary": (
            f"{num_cnt} numeric, {cat_cnt} categorical, {dt_cnt} datetime, and {text_cnt} text/ID column(s)."
        ),
    }


def understand_dataset_with_llm(
    context: Dict[str, Any],
    llm_client: Layer1LLMClient,
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Ask the LLM to interpret dataset structure, column meanings, purpose, and risks."""
    fallback = _build_fallback_understanding(context)
    if not llm_client.available:
        return fallback, False, llm_client.status_message

    prompt = (
        "Analyze this compact dataset metadata (no raw dataset dump is sent) and return JSON with keys:\n"
        "- dataset_purpose (string: plain-English summary of what this dataset likely represents)\n"
        "- domain_guess (string: e.g. 'finance_fraud', 'iot_streaming', 'healthcare', 'general')\n"
        "- column_interpretations (list of objects with keys: column, semantic_type [numeric|categorical|datetime|text|boolean|identifier], meaning, role_hint [target_candidate|feature|timestamp|group_id|identifier|irrelevant], notes)\n"
        "- potential_quality_issues (list of concise strings)\n"
        "- suspicious_or_irrelevant_columns (list of objects with keys: column, reason)\n"
        "- human_summary (string: 2-4 beginner-friendly sentences explaining the dataset)\n\n"
        f"Metadata:\n{json.dumps(context, default=str)}"
    )
    parsed, err = llm_client.generate_json(_SYSTEM_PROMPT, prompt)
    if parsed is None:
        return fallback, False, err

    valid_cols = {c["name"] for c in context.get("columns", [])}
    raw_interps = parsed.get("column_interpretations") or []
    cleaned_interps = [
        item for item in raw_interps
        if isinstance(item, dict) and str(item.get("column", "")) in valid_cols
    ]
    # Backfill any column omitted by a small local LLM
    seen = {str(i["column"]) for i in cleaned_interps}
    for fb in fallback["column_interpretations"]:
        if fb["column"] not in seen:
            cleaned_interps.append(fb)

    result = {
        "source": "llm",
        "dataset_purpose": str(parsed.get("dataset_purpose") or fallback["dataset_purpose"]),
        "domain_guess": str(parsed.get("domain_guess") or "general"),
        "column_type_breakdown": fallback["column_type_breakdown"],
        "column_interpretations": cleaned_interps,
        "potential_quality_issues": [str(x) for x in (parsed.get("potential_quality_issues") or fallback["potential_quality_issues"])],
        "suspicious_or_irrelevant_columns": [
            x for x in (parsed.get("suspicious_or_irrelevant_columns") or [])
            if isinstance(x, dict) and str(x.get("column", "")) in valid_cols
        ],
        "human_summary": str(parsed.get("human_summary") or parsed.get("dataset_purpose") or fallback["human_summary"]),
    }
    return result, True, None


def identify_targets_with_llm(
    df: pd.DataFrame,
    context: Dict[str, Any],
    understanding: Dict[str, Any],
    llm_client: Layer1LLMClient,
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Use LLM reasoning to identify candidate targets (single, multiple, or unsupervised)."""
    fb_roles = detect_fallback_roles(df)
    suggested_names = [t["column"] for t in fb_roles["suggested_targets"]]
    fb_reasoning = (
        f"Auto-selected target(s): {', '.join(suggested_names)}."
        if suggested_names
        else "No explicit target label detected; defaulting to unsupervised mode."
    )
    fallback = {
        "source": "deterministic_fallback",
        "recommended_mode": fb_roles["recommended_mode"],
        "suggested_targets": fb_roles["suggested_targets"],
        "non_target_columns": fb_roles["non_target_columns"],
        "detected_timestamp_col": fb_roles["detected_timestamp_col"],
        "detected_group_col": fb_roles["detected_group_col"],
        "overall_reasoning": fb_reasoning,
    }
    if not llm_client.available:
        return fallback, False, llm_client.status_message

    prompt = (
        "Identify candidate target column(s) for anomaly detection / predictive analysis.\n"
        "Rules:\n"
        "- Do NOT blindly pick the first numeric or categorical column.\n"
        "- NEVER pick ID columns (like id, uuid, row_id) or timestamp columns as targets.\n"
        "- If multiple valid targets exist, list them all. If no label/outcome column exists, recommend 'unsupervised'.\n"
        "Return JSON with keys:\n"
        "- recommended_mode: 'univariate' | 'bivariate' | 'multivariate' | 'unsupervised'\n"
        "- suggested_targets: list of {column, task_type, confidence, suitability_reason}\n"
        "- non_target_columns: list of {column, reason_not_target}\n"
        "- detected_timestamp_col: string or null\n"
        "- detected_group_col: string or null\n"
        "- overall_reasoning: beginner-friendly explanation of target choices\n\n"
        f"Metadata:\n{json.dumps(context, default=str)}\n\n"
        f"Dataset Understanding:\n{json.dumps({'purpose': understanding.get('dataset_purpose'), 'suspicious': understanding.get('suspicious_or_irrelevant_columns')}, default=str)}"
    )
    parsed, err = llm_client.generate_json(_SYSTEM_PROMPT, prompt)
    if parsed is None:
        return fallback, False, err

    valid_cols = set(map(str, df.columns))
    suggested: List[Dict[str, Any]] = []
    for item in parsed.get("suggested_targets") or []:
        if not isinstance(item, dict):
            continue
        col = str(item.get("column", ""))
        if col in valid_cols and not is_id_like_column(col, df[col] if not isinstance(df[col], pd.DataFrame) else None):
            col_series = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
            suggested.append(
                {
                    "column": col,
                    "task_type": str(item.get("task_type") or infer_column_task_type(col_series)),
                    "confidence": str(item.get("confidence") or "medium"),
                    "suitability_reason": str(item.get("suitability_reason") or f"Selected by LLM as suitable target '{col}'."),
                }
            )

    non_targets = [
        item for item in (parsed.get("non_target_columns") or [])
        if isinstance(item, dict) and str(item.get("column", "")) in valid_cols
    ]
    ts_col = parsed.get("detected_timestamp_col")
    if ts_col not in valid_cols:
        ts_col = fb_roles["detected_timestamp_col"]
    grp_col = parsed.get("detected_group_col")
    if grp_col not in valid_cols or grp_col in {t["column"] for t in suggested}:
        grp_col = fb_roles["detected_group_col"]

    rec_mode = str(parsed.get("recommended_mode") or "").lower()
    expected_mode = (
        "unsupervised" if len(suggested) == 0 else
        ("univariate" if len(suggested) == 1 else ("bivariate" if len(suggested) == 2 else "multivariate"))
    )
    if rec_mode not in ("univariate", "bivariate", "multivariate", "unsupervised"):
        rec_mode = expected_mode
    elif len(suggested) == 0 or (len(suggested) > 0 and rec_mode == "unsupervised"):
        rec_mode = expected_mode

    return {
        "source": "llm",
        "recommended_mode": rec_mode,
        "suggested_targets": suggested,
        "non_target_columns": non_targets or fallback["non_target_columns"],
        "detected_timestamp_col": ts_col,
        "detected_group_col": grp_col,
        "overall_reasoning": str(parsed.get("overall_reasoning") or "LLM evaluated all columns for target suitability."),
    }, True, None


def validate_with_llm(
    context: Dict[str, Any],
    det_checks: Dict[str, Any],
    target_config: Dict[str, Any],
    llm_client: Layer1LLMClient,
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Have the LLM interpret deterministic Python findings, judge severity, explain decisions, and recommend cleaning."""
    det_findings = list(det_checks.get("findings", []))
    det_cleaning = list(det_checks.get("cleaning_candidates", []))

    # Build index of existing deterministic findings to avoid duplicate target findings
    existing_cat_cols = {
        (f.get("category"), c)
        for f in det_findings
        for c in (f.get("affected_columns") or [])
    }
    has_dup_cols_finding = any(f.get("id") == "duplicate_columns" for f in det_findings)

    # Add target configuration errors/warnings as findings only if not already reported
    for idx, err_msg in enumerate(target_config.get("errors", [])):
        err_lower = err_msg.lower()
        target_cols_list = target_config.get("requested_target_cols", [])
        if "constant" in err_lower and any(("constant_column", c) in existing_cat_cols for c in target_cols_list):
            continue
        det_findings.append(
            {
                "id": f"target_err_{idx}",
                "title": "Target Configuration Error",
                "category": "target_configuration",
                "severity": "error",
                "affected_columns": target_cols_list,
                "source": "deterministic_python",
                "what_was_detected": err_msg,
                "why_detected": "Target selection failed schema or conflict checks.",
                "why_it_matters": "Invalid or conflicting targets prevent valid supervised anomaly detection.",
                "evidence": {"target_config_type": target_config.get("config_type")},
                "recommended_action": "Select valid target column(s) or switch to unsupervised mode.",
                "if_ignored": "Downstream modelling cannot train on missing or invalid targets.",
            }
        )
    for idx, warn_msg in enumerate(target_config.get("warnings", [])):
        warn_lower = warn_msg.lower()
        t_cols = target_config.get("target_cols", [])
        if "missing value" in warn_lower and any(("missing_values", c) in existing_cat_cols for c in t_cols):
            continue
        if "multiple times in dataset headers" in warn_lower and has_dup_cols_finding:
            continue
        det_findings.append(
            {
                "id": f"target_warn_{idx}",
                "title": "Target Configuration Warning",
                "category": "target_configuration",
                "severity": "warning",
                "affected_columns": t_cols,
                "source": "deterministic_python",
                "what_was_detected": warn_msg,
                "why_detected": "Target column profiling flagged imbalance, missingness, or mixed types.",
                "why_it_matters": "Target quality directly controls model evaluation reliability.",
                "evidence": {"target_details": target_config.get("target_details", [])},
                "recommended_action": "Review target selection or approve cleaning before modelling.",
                "if_ignored": "Models may underfit minority anomalies or behave unexpectedly.",
            }
        )

    fallback = {
        "source": "deterministic_fallback",
        "findings": det_findings,
        "cleaning_recommendations": [
            {**rec, "source": "deterministic_fallback", "approved": False}
            for rec in det_cleaning
        ],
        "overall_assessment": "Validation checks completed.",
    }

    if not llm_client.available:
        return fallback, False, llm_client.status_message

    compact_findings = [
        {
            "id": f["id"],
            "title": f["title"],
            "category": f["category"],
            "python_severity": f["severity"],
            "affected_columns": f["affected_columns"],
            "what": f["what_was_detected"],
            "evidence": f["evidence"],
        }
        for f in det_findings[:25]
    ]
    compact_cleaning = [
        {
            "action_id": c["action_id"],
            "action_type": c["action_type"],
            "target_columns": c["target_columns"],
            "strategy": c["strategy"],
            "estimated_affected_count": c["estimated_affected_count"],
        }
        for c in det_cleaning[:20]
    ]

    prompt = (
        "Review these deterministic Python validation checks and target configuration.\n"
        "Distinguish confirmed errors ('error'), warnings ('warning'), and benign/anomaly-signal observations ('observation').\n"
        "Do NOT treat every statistical outlier as an error—for anomaly detection, outliers are often real anomaly signals.\n"
        "Return JSON with keys:\n"
        "- overall_assessment (string: concise beginner-friendly verdict)\n"
        "- finding_reviews: list of {id, severity ('error'|'warning'|'observation'), why_it_matters, recommended_action, if_ignored}\n"
        "- additional_findings: optional list of {title, category, severity, affected_columns, what_was_detected, why_detected, why_it_matters, recommended_action, if_ignored}\n"
        "- cleaning_advice: list of {action_id, why_recommended, if_ignored, priority ('high'|'medium'|'low')}\n\n"
        f"Target Config: {json.dumps({'config_type': target_config.get('config_type'), 'target_cols': target_config.get('target_cols'), 'consequences': target_config.get('consequences')}, default=str)}\n"
        f"Dataset Summary: {json.dumps({'rows': context.get('row_count'), 'cols': context.get('column_count'), 'missing_ratio': context.get('missing_ratio')})}\n"
        f"Deterministic Findings:\n{json.dumps(compact_findings, default=str)}\n"
        f"Candidate Cleaning Actions:\n{json.dumps(compact_cleaning, default=str)}"
    )
    parsed, err = llm_client.generate_json(_SYSTEM_PROMPT, prompt)
    if parsed is None:
        return fallback, False, err

    review_map = {
        str(r.get("id")): r
        for r in (parsed.get("finding_reviews") or [])
        if isinstance(r, dict) and r.get("id")
    }

    enriched_findings: List[Dict[str, Any]] = []
    for f in det_findings:
        rev = review_map.get(f["id"])
        item = dict(f)
        if rev:
            sev = str(rev.get("severity", item["severity"])).lower()
            if sev in ("error", "warning", "observation"):
                # Keep critical schema/target errors as errors
                if item["category"] in ("schema", "target_configuration") and item["severity"] == "error":
                    sev = "error"
                item["severity"] = sev
            item["why_it_matters"] = str(rev.get("why_it_matters") or item["why_it_matters"])
            item["recommended_action"] = str(rev.get("recommended_action") or item["recommended_action"])
            item["if_ignored"] = str(rev.get("if_ignored") or item["if_ignored"])
            item["source"] = "python_verified_llm_interpreted"
        enriched_findings.append(item)

    valid_cols = set(context.get("column_types", {}).keys()) or {c["name"] for c in context.get("columns", [])}
    seen_what = {str(f.get("what_was_detected", "")).strip().lower() for f in enriched_findings}
    for idx, extra in enumerate(parsed.get("additional_findings") or []):
        if not isinstance(extra, dict) or not extra.get("title"):
            continue
        what_txt = str(extra.get("what_was_detected") or extra.get("title"))
        if what_txt.strip().lower() in seen_what:
            continue
        seen_what.add(what_txt.strip().lower())
        sev = str(extra.get("severity", "observation")).lower()
        if sev not in ("error", "warning", "observation"):
            sev = "observation"
        aff_cols = [str(c) for c in (extra.get("affected_columns") or []) if str(c) in valid_cols]
        enriched_findings.append(
            {
                "id": f"llm_finding_{idx}",
                "title": str(extra.get("title")),
                "category": str(extra.get("category") or "semantic_quality"),
                "severity": sev,
                "affected_columns": aff_cols,
                "source": "llm_interpreted",
                "what_was_detected": what_txt,
                "why_detected": str(extra.get("why_detected") or "Identified by LLM semantic review of metadata."),
                "why_it_matters": str(extra.get("why_it_matters") or "May affect downstream analysis quality."),
                "evidence": {"source": "llm_metadata_reasoning"},
                "recommended_action": str(extra.get("recommended_action") or "Review affected column(s)."),
                "if_ignored": str(extra.get("if_ignored") or "Potential degradation in anomaly interpretability."),
            }
        )

    advice_map = {
        str(a.get("action_id")): a
        for a in (parsed.get("cleaning_advice") or [])
        if isinstance(a, dict) and a.get("action_id")
    }
    enriched_cleaning: List[Dict[str, Any]] = []
    for c in det_cleaning:
        adv = advice_map.get(c["action_id"])
        rec = dict(c)
        rec["approved"] = False
        if adv:
            rec["why_recommended"] = str(adv.get("why_recommended") or rec["why_recommended"])
            rec["if_ignored"] = str(adv.get("if_ignored") or rec["if_ignored"])
            rec["priority"] = str(adv.get("priority") or "medium")
            rec["source"] = "llm_recommended"
        else:
            rec["priority"] = "medium"
            rec["source"] = "deterministic_python"
        enriched_cleaning.append(rec)

    return {
        "source": "llm",
        "findings": enriched_findings,
        "cleaning_recommendations": enriched_cleaning,
        "overall_assessment": str(parsed.get("overall_assessment") or "LLM validation reasoning completed."),
    }, True, None


def validate_data_schema(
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
    """Validate dataset schema, roles, targets, and quality using LLM + deterministic checks.

    Maintains 100% backward compatibility with the original return contract
    (``is_valid``, ``errors``, ``warnings``, ``data_profile``, ``detected_target_type``,
    ``detected_timestamp_col``, ``detected_group_col``) while adding full LLM-driven
    understanding, multi-target configuration, decision explanations, and approval-gated cleaning.
    """
    n_rows, n_cols = df.shape
    safe_col_types = {str(df.columns[i]): str(df.iloc[:, i].dtype) for i in range(n_cols)}
    data_profile = {
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "missing_ratio": float(df.isnull().sum().sum() / (n_rows * n_cols)) if n_rows > 0 and n_cols > 0 else 0.0,
        "column_types": safe_col_types,
    }

    if n_rows == 0 or n_cols == 0:
        return {
            "is_valid": False,
            "validation_status": "FAIL",
            "errors": ["Dataframe is empty"],
            "warnings": [],
            "observations": [],
            "data_profile": data_profile,
            "detected_target_type": "unknown",
            "detected_timestamp_col": None,
            "detected_group_col": None,
            "target_col": None,
            "target_cols": [],
            "llm_status": Layer1LLMClient(agent_mode=agent_mode, model_name=llm_model, api_key=api_key, llm_callable=llm_callable).get_status(),
        }

    # Preserve original dataset separately from working copy
    df_original = df.copy(deep=True)
    context = build_llm_dataset_context(df_original, dataset_name=dataset_name)

    llm_client = Layer1LLMClient(
        agent_mode=agent_mode,
        model_name=llm_model,
        api_key=api_key,
        llm_callable=llm_callable,
    )
    calls_attempted = 0
    calls_succeeded = 0

    # 1. Dataset understanding
    if llm_client.available:
        calls_attempted += 1
    understanding, u_ok, _ = understand_dataset_with_llm(context, llm_client)
    if u_ok:
        calls_succeeded += 1

    # 2. Intelligent target identification
    if llm_client.available:
        calls_attempted += 1
    target_id_result, t_ok, _ = identify_targets_with_llm(df_original, context, understanding, llm_client)
    if t_ok:
        calls_succeeded += 1

    # 3. Resolve effective target configuration
    explicit_unsupervised = unsupervised or (target_col == "__UNSUPERVISED__")
    has_explicit_targets = (
        explicit_unsupervised
        or (target_cols is not None)
        or (target_col is not None and str(target_col).strip() != "")
    )
    if has_explicit_targets:
        chosen_targets = [] if explicit_unsupervised else (list(target_cols) if target_cols is not None else [str(target_col)])
        is_manual = manual_override or True
    else:
        chosen_targets = [t["column"] for t in target_id_result.get("suggested_targets", [])[:1]]
        is_manual = False

    resolved_ts = timestamp_col if (timestamp_col and timestamp_col in df_original.columns) else target_id_result.get("detected_timestamp_col")
    resolved_grp = group_col if (group_col and group_col in df_original.columns) else target_id_result.get("detected_group_col")

    target_config = configure_targets(
        df_original,
        target_cols=chosen_targets,
        unsupervised=explicit_unsupervised or (len(chosen_targets) == 0),
        timestamp_col=resolved_ts,
        group_col=resolved_grp,
        manual_override=is_manual,
    )

    # 4. Deterministic checks + LLM validation reasoning & explanations
    det_checks = run_deterministic_checks(
        df_original,
        target_cols=target_config["target_cols"],
        timestamp_col=resolved_ts,
        group_col=resolved_grp,
    )
    if llm_client.available:
        calls_attempted += 1
    val_reasoning, v_ok, _ = validate_with_llm(context, det_checks, target_config, llm_client)
    if v_ok:
        calls_succeeded += 1

    raw_findings = val_reasoning["findings"]
    findings: List[Dict[str, Any]] = []
    seen_finding_keys = set()
    for f in raw_findings:
        dedup_key = (
            str(f.get("severity", "")),
            str(f.get("category", "")),
            tuple(f.get("affected_columns") or []),
            str(f.get("what_was_detected", "")).strip(),
        )
        if dedup_key not in seen_finding_keys:
            seen_finding_keys.add(dedup_key)
            findings.append(f)

    raw_recs = val_reasoning["cleaning_recommendations"]
    cleaning_recs: List[Dict[str, Any]] = []
    seen_rec_keys = set()
    for r in raw_recs:
        rec_key = (
            str(r.get("action_type", "")),
            tuple(r.get("target_columns") or []),
            str(r.get("strategy", "")),
        )
        if rec_key not in seen_rec_keys:
            seen_rec_keys.add(rec_key)
            cleaning_recs.append(r)

    # 5. Approval-based cleaning (only approved actions modify working copy)
    cleaning_exec = apply_approved_cleaning(
        df_original,
        cleaning_recs,
        approved_action_ids=approved_cleaning_ids,
        rejected_action_ids=rejected_cleaning_ids,
    )

    errors = list(dict.fromkeys(f["what_was_detected"] for f in findings if f["severity"] == "error"))
    warnings = list(dict.fromkeys(f["what_was_detected"] for f in findings if f["severity"] == "warning"))
    observations = list(dict.fromkeys(f["what_was_detected"] for f in findings if f["severity"] == "observation"))

    is_valid = len(errors) == 0
    if not is_valid:
        validation_status = "FAIL"
    elif warnings or cleaning_recs:
        validation_status = "WARNING"
    else:
        validation_status = "PASS"

    llm_status = llm_client.get_status(
        llm_calls_succeeded=calls_succeeded,
        llm_calls_attempted=calls_attempted,
    )

    return {
        # Backward-compatible keys
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "observations": observations,
        "data_profile": {
            **data_profile,
            "duplicate_row_count": context["duplicate_row_count"],
            "duplicate_column_names": context["duplicate_column_names"],
        },
        "detected_target_type": target_config["detected_target_type"],
        "detected_timestamp_col": resolved_ts,
        "detected_group_col": resolved_grp,
        # Enhanced Layer 1 keys
        "validation_status": validation_status,
        "target_col": target_config["primary_target_col"],
        "target_cols": target_config["target_cols"],
        "llm_status": llm_status,
        "dataset_summary": context,
        "dataset_understanding": understanding,
        "suggested_targets": target_id_result,
        "target_configuration": target_config,
        "validation_findings": findings,
        "severity_summary": {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "observation_count": len(observations),
        },
        "deterministic_stats": det_checks["stats"],
        "overall_assessment": val_reasoning["overall_assessment"],
        "recommended_cleaning": cleaning_recs,
        "cleaning_execution": {
            "applied_actions": cleaning_exec["applied_actions"],
            "rejected_actions": cleaning_exec["rejected_actions"],
            "pending_actions": cleaning_exec["pending_actions"],
            "failed_actions": cleaning_exec["failed_actions"],
            "total_records_or_values_affected": cleaning_exec["total_records_or_values_affected"],
            "before_shape": cleaning_exec["before_shape"],
            "after_shape": cleaning_exec["after_shape"],
            "original_preserved": cleaning_exec["original_preserved"],
        },
        "df_original": df_original,
        "df_cleaned": cleaning_exec["df_cleaned"],
    }


def clean_data(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    approved_actions: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Clean a copy of the dataframe safely without mutating the input.

    If ``approved_actions`` is supplied, executes only those approved actions via
    ``apply_approved_cleaning``. Otherwise preserves legacy behavior on a copy.
    """
    if approved_actions is not None:
        ids = [str(a.get("action_id", "")) for a in approved_actions if a.get("action_id")]
        res = apply_approved_cleaning(df, approved_actions, approved_action_ids=ids)
        return res["df_cleaned"]

    work = df.copy(deep=True)
    numeric_cols = work.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        work[col] = work[col].replace([np.inf, -np.inf], np.nan)

    for col in work.columns:
        if col == target_col:
            if work[col].dtype == object:
                work[col] = work[col].fillna("unknown")
            else:
                mode_s = work[col].mode()
                work[col] = work[col].fillna(mode_s.iloc[0] if not mode_s.empty else 0)
        elif col == timestamp_col:
            try:
                work[col] = pd.to_datetime(work[col], errors="coerce")
            except Exception:
                work[col] = work[col].ffill()
        elif col == group_col:
            if work[col].dtype == object:
                work[col] = work[col].fillna("unknown")
            else:
                mode_s = work[col].mode()
                work[col] = work[col].fillna(mode_s.iloc[0] if not mode_s.empty else 0)
        else:
            if pd.api.types.is_numeric_dtype(work[col].dtype):
                med = work[col].median()
                work[col] = work[col].fillna(0.0 if pd.isna(med) else med)
            elif work[col].dtype == object:
                work[col] = work[col].fillna("unknown")

    return work


__all__ = [
    "validate_data_schema",
    "clean_data",
    "understand_dataset_with_llm",
    "identify_targets_with_llm",
    "validate_with_llm",
    "configure_targets",
    "apply_approved_cleaning",
]