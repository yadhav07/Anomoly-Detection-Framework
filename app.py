"""Streamlit Frontend for Anomaly Agentic AI Framework.

Features:
- Built-in synthetic anomaly demo dataset or upload .csv/.parquet
- DKB domain selection (general, finance_fraud, iot_streaming)
- Low-latency streaming mode toggle
- Anomaly probability threshold adjuster
- End-to-end pipeline with safe fallback checks for blank layers
- Robust data handling (NaN, inf, mixed types)
- 5-layer sidebar menu system for layer navigation
- Deprecated st.experimental_rerun() replaced with st.rerun()
- Fixed holdout_model -> model reference errors
- Fixed session state updates for column mapping
- Safe fallback checks when layers 1/2/4/5 are blank
- Results persist across layer switches
- Move to next layer buttons
- Layer 5 fully integrated with MLflow, checkpoints, drift detection, feature registry, logging, security
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys

# Ensure the app directory (where app.py lives) is first in Python path
app_dir = os.path.dirname(os.path.abspath(__file__))
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

import numpy as np
import pandas as pd
import streamlit as st

from layer1_validation import apply_approved_cleaning
from layer1_validation import get_module_info as get_layer1_info
from layer1_validation import validate_upload as layer1_validate
from layer2_analysis import get_module_info as get_layer2_info
from layer2_analysis import run_eda_analysis as layer2_run
from layer3_modelling.pipeline import run_pipeline
from layer4_reporting.blocks.html_report_builder import HTMLReportBuilder
from layer4_reporting.blocks.pipeline import ReportingPipeline, run_reporting_pipeline
from layer5_versioning import get_module_info as get_layer5_info
from layer5_versioning.ui import create_ui_pipeline, render_layer5_ui, record_pipeline_run
from agent_ui import (
    render_agent_layer_1,
    render_agent_layer_2,
    render_agent_layer_3,
    render_agent_layer_4,
    render_agent_layer_5,
    render_agent_orchestrator_ui,
    render_eda_copilot_panel,
    render_validation_report_details,
)

# Page configuration
st.set_page_config(
    page_title="Predictive Analysis Framework",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Daylight Alabaster SaaS CSS (Clean Light Mode)
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: #0F172A;
    }
    code, pre, .stCode, .paf-mono {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }

    /* Hide loud Streamlit chrome while preserving sidebar toggle */
    #MainMenu,
    footer,
    [data-testid="stDecoration"],
    [data-testid="stToolbarActions"],
    [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"],
    .stAppDeployButton,
    [data-testid="stHeaderActionElements"],
    [data-testid="stMainMenu"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
        overflow: visible !important;
    }

    /* Crisp light canvas & full-width container */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
    }
    section[data-testid="stMain"],
    .stMain {
        align-items: stretch !important;
        width: 100% !important;
        background-color: #F8FAFC !important;
    }
    section[data-testid="stMain"] > div,
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer,
    .block-container {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        padding: 1.0rem 2.2rem 2.5rem 2.2rem !important;
        margin: 0 !important;
    }

    /* Clean White Sidebar Rail */
    section[data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
        width: 294px !important;
        min-width: 280px !important;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.05rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #F8FAFC !important;
        border: 1.5px dashed #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 10px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #6366F1 !important;
        background: #EEF2FF !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #E2E8F0 !important;
        margin: 0.85rem 0 !important;
    }

    /* Convert sidebar radios into clean Light SaaS Nav Pills */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 4px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        width: 100% !important;
        margin: 0 !important;
        padding: 8px 11px !important;
        border-radius: 8px !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        transition: background 0.14s ease, border-color 0.14s ease !important;
        cursor: pointer !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #F1F5F9 !important;
        border-color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        color: #475569 !important;
        margin: 0 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: #EEF2FF !important;
        border: 1px solid #C7D2FE !important;
        box-shadow: inset 3px 0 0 #4F46E5 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #312E81 !important;
        font-weight: 700 !important;
    }

    /* Light Segmented Pill Tabs (No red underline) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px !important;
        flex-wrap: wrap !important;
        background: #F1F5F9 !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 4px !important;
        width: fit-content !important;
        max-width: 100% !important;
        border-bottom: none !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px !important;
        padding: 6px 14px !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #475569 !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        height: auto !important;
        transition: all 0.14s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0F172A !important;
        background: rgba(255, 255, 255, 0.7) !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
    }

    /* Light Surfaces, Inputs & Buttons */
    .stSelectbox [data-baseweb="select"] > div,
    .stTextInput input {
        min-height: 2.5rem !important;
        border-radius: 8px !important;
        background: #FFFFFF !important;
        border-color: #CBD5E1 !important;
        color: #0F172A !important;
    }
    .stButton > button {
        min-height: 2.35rem !important;
        height: auto !important;
        padding: 0.40rem 0.50rem !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.77rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        word-break: keep-all !important;
        overflow-wrap: normal !important;
        border: 1px solid #CBD5E1 !important;
        background: #FFFFFF !important;
        color: #0F172A !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        transition: transform 0.12s ease, background 0.15s ease, border-color 0.15s ease !important;
    }
    .stButton > button:hover {
        background: #F1F5F9 !important;
        border-color: #94A3B8 !important;
        transform: translateY(-1px);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
        border-color: #4338CA !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.24) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
        border-color: #E2E8F0 !important;
        background: #FFFFFF !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }
    [data-testid="stMetric"] {
        border: 1px solid #E2E8F0 !important;
        padding: 0.85rem 1rem !important;
        border-radius: 12px !important;
        background: #FFFFFF !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
    }
    div[data-testid="stExpander"] {
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        background: #FFFFFF !important;
    }
    [data-testid="stFileUploader"] section {
        background: #F8FAFC !important;
        border: 1px dashed #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 10px !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "df_input": None,
        "df_raw": None,
        "df_cleaned": None,
        "target_col": None,
        "target_cols": [],
        "unsupervised_mode": False,
        "timestamp_col": None,
        "group_col": None,
        "layer1_report": None,
        "approved_cleaning_ids": [],
        "rejected_cleaning_ids": [],
        "domain": "general",
        "use_streaming": False,
        "threshold": 0.5,
        "pipeline_result": None,
        "eda_report": None,
        "layer_complete": {},  # Track which layers user has completed
        # "selected_layer": "Layer 1: Validation",
        "selected_layer": "🤖 Autonomous Agent (All 5 Layers)",
        "agent_final_state": None,
        "layer5_summary": None,
        "layer5_drift_report": None,
        "layer5_crash_demo": None,
        "session_id": str(np.random.randint(10000, 99999)),
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


_PERSISTED_PREF_KEYS = ("domain", "use_streaming", "threshold", "selected_layer")


def save_session_state():
    """Persist lightweight user preferences (never stale dataset targets/columns) to file."""
    try:
        payload = {k: st.session_state[k] for k in _PERSISTED_PREF_KEYS if k in st.session_state}
        with open("session_state.json", "w") as f:
            json.dump(payload, f)
    except Exception:
        pass


def load_session_state():
    """Load lightweight user preferences from file on fresh sessions."""
    try:
        with open("session_state.json", "r") as f:
            data = json.load(f)
            for key, value in data.items():
                if key in _PERSISTED_PREF_KEYS and key not in st.session_state:
                    st.session_state[key] = value
    except (FileNotFoundError, json.JSONDecodeError):
        init_session_state()


# ─── Data Ingestion ────────────────────────────────────────────────────────────

def load_synthetic_dataset() -> pd.DataFrame:
    """Generate a built-in synthetic anomaly detection dataset."""
    np.random.seed(42)
    n = 500
    
    # Create synthetic data with anomalies
    df = pd.DataFrame({
        "id": range(n),
        "feature_1": np.random.normal(0, 1, n),
        "feature_2": np.random.exponential(1, n),
        "feature_3": np.random.uniform(-2, 2, n),
        "feature_4": np.random.chisquare(3, n),
        "feature_5": np.random.poisson(2, n),
        "anomaly_score": np.random.exponential(1, n),
    })
    
    # Inject anomalies (outliers)
    n_anomalies = 20
    anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
    df.loc[anomaly_indices, "feature_1"] += np.random.uniform(5, 10, n_anomalies)
    df.loc[anomaly_indices, "feature_2"] += np.random.uniform(5, 10, n_anomalies)
    
    # Add binary target column (anomaly flag)
    df["target"] = 0
    df.loc[anomaly_indices, "target"] = 1
    
    return df


def _read_delimited_bytes(raw: bytes) -> pd.DataFrame:
    """Parse CSV/TSV bytes robustly across delimiters and text encodings."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        for sep in (None, ",", ";", "\t", "|"):
            try:
                kwargs: dict = {"encoding": enc}
                if sep is None:
                    kwargs.update({"sep": None, "engine": "python"})
                else:
                    kwargs["sep"] = sep
                df = pd.read_csv(io.BytesIO(raw), **kwargs)
                # Reject bogus single-column parse when another common delimiter splits it cleanly
                if df.shape[1] == 1 and sep in (",", None):
                    first_cell = str(df.iloc[0, 0]) if not df.empty else ""
                    hdr = str(df.columns[0])
                    if ";" in hdr or ";" in first_cell or "\t" in hdr:
                        continue
                if df.shape[1] >= 1:
                    return df
            except Exception as exc:
                last_err = exc
    raise last_err or ValueError("Unable to parse delimited text file.")


def upload_csv_file(uploaded_file) -> pd.DataFrame:
    """Upload and parse a CSV/TSV file (with Excel binary fallback if misnamed)."""
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw = uploaded_file.read() if hasattr(uploaded_file, "read") else None
        if raw is None:
            df = pd.read_csv(uploaded_file)
        elif raw[:4] in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04"):
            df = pd.read_excel(io.BytesIO(raw))
        else:
            df = _read_delimited_bytes(raw)
        df.columns = [str(c) for c in df.columns]
        return df
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")
        return pd.DataFrame()


def upload_parquet_file(uploaded_file) -> pd.DataFrame:
    """Upload and parse a Parquet file."""
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        df = pd.read_parquet(uploaded_file)
        df.columns = [str(c) for c in df.columns]
        return df
    except Exception as e:
        st.error(f"Error reading Parquet file: {e}")
        return pd.DataFrame()


def upload_excel_file(uploaded_file, sheet_name: str | int = 0) -> pd.DataFrame:
    """Upload and parse an Excel (.xls / .xlsx) file."""
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw = uploaded_file.read()
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name)
        except Exception as exc:
            # Handle `.xls` files downloaded from UCI/web that are actually CSV/TSV text
            if raw[:4] not in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04"):
                df = _read_delimited_bytes(raw)
            else:
                raise exc
        df.columns = [str(c) for c in df.columns]
        return df
    except Exception as e:
        st.error(f"Error reading Excel file: {e}")
        return pd.DataFrame()


def upload_dataset_file(uploaded_file) -> pd.DataFrame | None:
    """Auto-dispatch uploaded CSV, TSV, Excel (.xls/.xlsx), or Parquet datasets."""
    name = str(getattr(uploaded_file, "name", "")).lower()
    if name.endswith(".parquet"):
        df = upload_parquet_file(uploaded_file)
    elif name.endswith((".xls", ".xlsx")):
        sheet: str | int = 0
        try:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            raw = uploaded_file.read()
            if raw[:4] in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04"):
                xl = pd.ExcelFile(io.BytesIO(raw))
                if len(xl.sheet_names) > 1:
                    sheet = st.sidebar.selectbox("Excel sheet", xl.sheet_names, key="excel_sheet_select")
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
        except Exception:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
        df = upload_excel_file(uploaded_file, sheet_name=sheet)
    else:
        df = upload_csv_file(uploaded_file)

    if df is None or df.empty or df.shape[1] == 0:
        return None
    return df


# ─── Layer Rendering ───────────────────────────────────────────────────────────

def render_layer_1(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 1: LLM-Driven Data Validation."""
    st.subheader("🛡️ Layer 1: Data Validation")
    st.caption("LLM-driven dataset understanding, intelligent multi-target configuration, quality validation, and approval-gated cleaning.")

    agent_state = session.get("agent_final_state")
    if agent_state and not session.get("l1_manual_override_active"):
        render_agent_layer_1(df, agent_state)

    with st.expander("⚙️ Run / Override Validation & Target Configuration", expanded=not bool(agent_state)):
        col_llm1, col_llm2 = st.columns([1.2, 1.8])
        with col_llm1:
            l1_brain = st.selectbox(
                "Validation Reasoning Engine",
                ["Auto (Ollama / Gemini -> Fallback)", "Local LLM (Ollama)", "Google Gemini LLM", "Deterministic Fallback Only"],
                key="l1_brain_select",
            )
        with col_llm2:
            l1_model = None
            l1_api_key = None
            if l1_brain == "Local LLM (Ollama)":
                l1_mode = "ollama"
                l1_model = st.text_input("Ollama Model", value="qwen2.5:3b", key="l1_ollama_model")
            elif l1_brain == "Google Gemini LLM":
                l1_mode = "gemini"
                l1_model = st.text_input("Gemini Model", value="gemini-2.5-flash", key="l1_gemini_model")
                l1_api_key = st.text_input("Gemini API Key", type="password", value=os.environ.get("GEMINI_API_KEY", ""), key="l1_gemini_key")
            elif l1_brain == "Deterministic Fallback Only":
                l1_mode = "rule_based"
            else:
                l1_mode = "auto"

        df_columns = [str(c) for c in df.columns] if df is not None else []
        target_mode = st.radio(
            "Target Selection Mode",
            ["Auto-Identify with LLM", "Manual Target Selection (Single / Multi-Target)", "Unsupervised (No Target)"],
            horizontal=True,
            key="l1_target_mode",
        )

        selected_target_cols: list[str] | None = None
        unsupervised_flag = target_mode == "Unsupervised (No Target)"
        manual_override_flag = target_mode != "Auto-Identify with LLM"

        if target_mode == "Manual Target Selection (Single / Multi-Target)":
            default_tcols = [c for c in (session.get("target_cols") or ([session["target_col"]] if session.get("target_col") else [])) if c in df_columns]
            selected_target_cols = st.multiselect(
                "Target Column(s) — select 1 (Univariate), 2 (Bivariate), or >2 (Multivariate)",
                options=df_columns,
                default=default_tcols,
                key="l1_target_multiselect",
            )

        timestamp_col = session.get("timestamp_col") or ""
        group_col = session.get("group_col") or ""
        c_ts, c_grp = st.columns(2)
        with c_ts:
            timestamp_col = st.selectbox(
                "Timestamp column (optional)",
                [""] + df_columns,
                0 if timestamp_col not in df_columns else (df_columns.index(timestamp_col) + 1 if timestamp_col else 0),
                key="l1_ts_select",
            )
        with c_grp:
            group_col = st.selectbox(
                "Group/Device ID column (optional)",
                [""] + df_columns,
                0 if group_col not in df_columns else (df_columns.index(group_col) + 1 if group_col else 0),
                key="l1_grp_select",
            )

        if st.button("Run Validation", type="primary", key="run_layer1_btn"):
            with st.spinner("Running Layer 1 LLM + Deterministic Validation..."):
                result = layer1_validate(
                    df,
                    target_cols=selected_target_cols,
                    unsupervised=unsupervised_flag,
                    manual_override=manual_override_flag,
                    timestamp_col=timestamp_col or None,
                    group_col=group_col or None,
                    agent_mode=l1_mode,  # type: ignore[arg-type]
                    llm_model=l1_model,
                    api_key=l1_api_key,
                )
            session["layer1_report"] = result
            session["l1_manual_override_active"] = True
            session["target_col"] = result.get("target_col")
            session["target_cols"] = result.get("target_cols", [])
            session["unsupervised_mode"] = bool((result.get("target_configuration") or {}).get("unsupervised", False))
            session["timestamp_col"] = result.get("detected_timestamp_col") or timestamp_col
            session["group_col"] = result.get("detected_group_col") or group_col
            session["layer_complete"]["layer1"] = True
            if "pipeline_result" not in session or session["pipeline_result"] is None:
                session["pipeline_result"] = {}
            session["pipeline_result"]["validation_report"] = result
            save_session_state()

    l1_rep = session.get("layer1_report")
    if l1_rep:
        if not agent_state or session.get("l1_manual_override_active"):
            st.success(
                f"Validation Status: **{l1_rep.get('validation_status', 'PASS')}** | "
                f"Config: **{(l1_rep.get('target_configuration') or {}).get('config_type', 'unsupervised')}** | "
                f"Target type: `{l1_rep.get('detected_target_type', 'unknown')}` | "
                f"Missing: `{l1_rep.get('data_profile', {}).get('missing_ratio', 0):.2%}`"
            )
            render_validation_report_details(df, l1_rep, key_prefix="standalone_l1")

        recs = l1_rep.get("recommended_cleaning") or []
        if recs:
            with st.expander("🧹 Review & Approve Recommended Cleaning Actions", expanded=True):
                st.caption("Original uploaded dataset is preserved untouched. Approved actions apply only to a separate working copy.")
                approved_ids: list[str] = []
                rejected_ids: list[str] = []
                for rec in recs:
                    aid = str(rec.get("action_id", ""))
                    c_a, c_b = st.columns([3.0, 1.3])
                    with c_a:
                        st.markdown(
                            f"**{rec.get('action_type')}** on `{', '.join(rec.get('target_columns') or ['dataset'])}` "
                            f"(strategy: `{rec.get('strategy')}`, ~{rec.get('estimated_affected_count', 0)} affected)\n\n"
                            f"- *Why recommended:* {rec.get('why_recommended', rec.get('reason', ''))}\n"
                            f"- *If ignored:* {rec.get('if_ignored', '-')}"
                        )
                    with c_b:
                        decision = st.radio(
                            "Decision",
                            ["Pending", "Approve", "Reject"],
                            horizontal=True,
                            key=f"clean_dec_{aid}",
                            label_visibility="collapsed",
                        )
                        if decision == "Approve":
                            approved_ids.append(aid)
                        elif decision == "Reject":
                            rejected_ids.append(aid)
                    st.divider()

                if st.button("Apply Approved Cleaning (Working Copy)", key="apply_l1_clean_btn"):
                    df_orig = l1_rep.get("df_original") if isinstance(l1_rep.get("df_original"), pd.DataFrame) else df
                    clean_res = apply_approved_cleaning(
                        df_orig,
                        recs,
                        approved_action_ids=approved_ids,
                        rejected_action_ids=rejected_ids,
                    )
                    session["df_cleaned"] = clean_res["df_cleaned"]
                    session["approved_cleaning_ids"] = approved_ids
                    session["rejected_cleaning_ids"] = rejected_ids
                    l1_rep["cleaning_execution"] = {
                        k: clean_res[k]
                        for k in (
                            "applied_actions", "rejected_actions", "pending_actions",
                            "failed_actions", "total_records_or_values_affected",
                            "before_shape", "after_shape", "original_preserved",
                        )
                    }
                    st.success(
                        f"Cleaning applied to working copy! {len(clean_res['applied_actions'])} approved, "
                        f"{len(clean_res['rejected_actions'])} rejected, "
                        f"{clean_res['total_records_or_values_affected']} record(s)/value(s) updated. Original dataset preserved."
                    )

        if isinstance(session.get("df_cleaned"), pd.DataFrame):
            st.download_button(
                "📥 Download Cleaned Working Copy (.csv)",
                data=session["df_cleaned"].to_csv(index=False).encode("utf-8"),
                file_name="validated_cleaned_dataset.csv",
                mime="text/csv",
                key="dl_l1_cleaned_csv",
            )

    return {"target_col": session.get("target_col"), "timestamp_col": session.get("timestamp_col"), "group_col": session.get("group_col")}


def render_layer_2(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 2: Analysis & PandasAI EDA Copilot."""
    st.subheader("🔬 Layer 2: Exploratory Data Analysis & Gate")
    st.caption("Column statistics, correlations, IQR outliers, feature verification gate, and PandasAI EDA Copilot.")

    agent_state = session.get("agent_final_state")
    if agent_state:
        render_agent_layer_2(df, agent_state)

    if not agent_state and session.get("eda_report"):
        # Render persisted manual EDA results so they survive reruns / layer switches.
        render_agent_layer_2(
            df,
            {
                "eda_report": session["eda_report"],
                "target_col": session.get("target_col"),
                "df_engineered": session.get("df_engineered"),
            },
            show_copilot=False,
        )
        st.divider()

    if not agent_state:
        with st.expander("⚙️ Run Manual Analysis", expanded=True):
            target_col = st.text_input("Target column", value=session.get("target_col") or "")
            if st.button("Run Analysis", key="run_layer2_btn"):
                with st.spinner("Running analysis..."):
                    result = layer2_run(df, target_col=target_col or None)
                session["eda_report"] = result
                session["layer_complete"]["layer2"] = True
                session["target_col"] = target_col
                save_session_state()
                st.success("Analysis complete!")
                st.rerun()

        st.divider()
        render_eda_copilot_panel(
            df=df,
            target_col=session.get("target_col") or None,
            key_prefix="standalone_l2_copilot",
        )

    return {"target_col": session.get("target_col")}


def render_layer_3(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 3: Modelling."""
    st.subheader("⚙️ Layer 3: Anomaly Detection Modelling")
    st.caption("Model routing, evaluation metrics, feature importance, anomaly score stream, and CSV export.")

    agent_state = session.get("agent_final_state")
    if agent_state:
        render_agent_layer_3(df, agent_state)

    with st.expander("⚙️ Run / Override Modelling Manually", expanded=not bool(agent_state)):
        target_col = st.text_input("Target column (anomaly flag)", value=session.get("target_col") or "target")
        timestamp_col = st.text_input("Timestamp column (optional)", value=session.get("timestamp_col") or "")
        dom_list = ["general", "finance_fraud", "iot_streaming"]
        cur_dom = session.get("domain", "general")
        domain = st.selectbox("DKB Domain", dom_list, index=dom_list.index(cur_dom) if cur_dom in dom_list else 0)
        use_streaming = st.checkbox("Low-latency streaming mode", value=bool(session.get("use_streaming", False)))
        threshold = st.slider("Anomaly probability threshold", 0.0, 1.0, float(session.get("threshold", 0.5)))

        if st.button("▶️ Run Anomaly Detection Pipeline", key="run_pipeline_btn"):
            with st.spinner("Running anomaly detection pipeline..."):
                result = run_pipeline(
                    df=df,
                    target_col=target_col or None,
                    timestamp_col=timestamp_col or None,
                    domain=domain,
                    use_streaming=use_streaming,
                    save_results=False,
                    threshold=threshold,
                )
            session["pipeline_result"] = result
            session["layer_complete"]["layer3"] = True
            session["domain"] = domain
            session["threshold"] = threshold
            session["target_col"] = target_col
            save_session_state()
            st.success(f"Completed! Champion: {result.get('champion_model', 'N/A')} | Anomalies: {result.get('anomaly_count', 0)}")

    pipeline_res = session.get("pipeline_result")
    has_modelling_output = bool(
        isinstance(pipeline_res, dict)
        and (
            pipeline_res.get("champion_model")
            or pipeline_res.get("leaderboard")
            or pipeline_res.get("evaluation_metrics")
            or pipeline_res.get("task_type")
        )
    )
    if not agent_state and has_modelling_output:
        st.divider()
        render_agent_layer_3(
            df,
            {
                "pipeline_result": pipeline_res,
                "target_col": session.get("target_col"),
                "threshold": session.get("threshold", 0.5),
            },
        )

    return {"target_col": session.get("target_col")}


def render_layer_4(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 4: Reporting."""
    st.subheader("📝 Layer 4: Executive HTML Report")
    st.caption("Feature attribution narrative and downloadable interactive HTML report.")

    agent_state = session.get("agent_final_state")
    if agent_state:
        render_agent_layer_4(agent_state)
        return {"report_generated": True}

    if not session.get("pipeline_result"):
        st.info("👉 Run **🤖 Autonomous Agent** or **Layer 3: Modelling** first to generate a report.")
        return {"report_generated": False}

    with st.spinner("Generating report..."):
        pipeline = ReportingPipeline()
        result = pipeline.run(
            session["pipeline_result"],
            feature_names=session.get("pipeline_result", {}).get("feature_names"),
        )
    session["layer_complete"]["layer4"] = True
    save_session_state()
    if result.get("summary") and isinstance(result["summary"], dict):
        st.info(f"**{result['summary'].get('headline', '')}**\n\n{result['summary'].get('narrative', '')}")
    if result.get("html"):
        st.download_button("💾 Download HTML Report", data=result["html"], file_name="anomaly_detection_report.html", mime="text/html")
    return {"report_generated": True}


def render_layer_5(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 5: Versioning, Security & Drift."""
    st.subheader("📦 Layer 5: Versioning, Security & Drift")
    st.caption("MLflow tracking, PII protection, read-only checkpoints, feature store, and drift monitoring.")

    agent_state = session.get("agent_final_state")
    try:
        pipe = create_ui_pipeline()
    except Exception as e:
        st.error(f"Failed to initialize Layer 5 pipeline: {e}")
        return {"layer5_accessible": False}

    if agent_state:
        tab_run_l5, tab_tools_l5 = st.tabs(["📊 Autonomous Run Lineage & Drift", "🛠️ Interactive MLOps Workbench"])
        with tab_run_l5:
            render_agent_layer_5(agent_state)
        with tab_tools_l5:
            render_layer5_ui(pipe, df, session)
        return {"layer5_accessible": True}

    if not session["layer_complete"].get("layer4", False):
        st.info("👉 Run **🤖 Autonomous Agent** first, or complete Layers 1–4 before running Layer 5 manually.")
        return {"layer5_accessible": False}

    render_layer5_ui(pipe, df, session)
    session["layer_complete"]["layer5"] = True
    save_session_state()
    return {"layer5_accessible": True}


def _render_sidebar_dataset_card(df: pd.DataFrame, label: str) -> None:
    """Render a crisp light-theme dataset summary badge inside the sidebar."""
    n_num = int(df.select_dtypes(include="number").shape[1])
    miss_pct = float(df.isna().sum().sum() / max(df.shape[0] * df.shape[1], 1) * 100.0)
    card_html = (
        '<div style="background:#F8FAFC;border:1px solid #E2E8F0;'
        'border-left:3px solid #10B981;border-radius:9px;padding:9px 11px;margin:8px 0 12px 0;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">'
        f'<span style="font-size:0.79rem;font-weight:700;color:#0F172A;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">📊 {label}</span>'
        '<span style="background:#ECFDF5;color:#047857;border:1px solid #A7F3D0;border-radius:999px;padding:1px 7px;font-size:0.62rem;font-weight:700;">READY</span>'
        '</div>'
        f'<div class="paf-mono" style="font-size:0.70rem;color:#475569;margin-top:4px;">'
        f'{df.shape[0]:,} rows &middot; {df.shape[1]} cols &middot; {miss_pct:.1f}% NaN ({n_num} num)'
        '</div></div>'
    )
    st.sidebar.markdown(card_html, unsafe_allow_html=True)


def _render_sidebar_layer_pills() -> None:
    """Render a compact 5-layer live completion indicator bar inside the sidebar."""
    agent_state = st.session_state.get("agent_final_state") or {}
    statuses = agent_state.get("node_statuses") or {}
    lc = st.session_state.get("layer_complete") or {}
    checks = [
        ("L1", "layer1_validation", "layer1"),
        ("L2", "layer2_analysis", "layer2"),
        ("L3", "layer3_modelling", "layer3"),
        ("L4", "layer4_reporting", "layer4"),
        ("L5", "layer5_versioning", "layer5"),
    ]
    pills = []
    for short_lbl, node_k, lc_k in checks:
        st_v = statuses.get(node_k)
        if st_v == "passed" or (not statuses and lc.get(lc_k)):
            bg, bd, fg, icon = "#ECFDF5", "#A7F3D0", "#047857", "✓"
        elif st_v == "warning":
            bg, bd, fg, icon = "#FFFBEB", "#FDE68A", "#B45309", "!"
        elif st_v == "failed":
            bg, bd, fg, icon = "#FEF2F2", "#FECACA", "#B91C1C", "✕"
        else:
            bg, bd, fg, icon = "#F1F5F9", "#E2E8F0", "#64748B", "•"
        pills.append(
            f'<span style="background:{bg};border:1px solid {bd};color:{fg};'
            f'border-radius:6px;padding:3px 8px;font-size:0.68rem;font-weight:700;">{icon} {short_lbl}</span>'
        )
    st.sidebar.markdown(
        '<div style="font-size:0.66rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#64748B;margin:10px 0 5px 0;">PIPELINE HEALTH</div>'
        '<div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:10px;">' + "".join(pills) + "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    """Render the light sidebar data & workspace rail."""
    st.sidebar.markdown(
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:2px 2px 12px 2px;border-bottom:1px solid #E2E8F0;margin-bottom:12px;">'
        '<div style="display:flex;align-items:center;gap:9px;min-width:0;">'
        '<div style="width:32px;height:32px;border-radius:9px;background:linear-gradient(135deg,#4F46E5 0%,#4338CA 100%);display:flex;align-items:center;justify-content:center;color:#FFFFFF;font-size:0.95rem;flex-shrink:0;box-shadow:0 2px 6px rgba(79,70,229,0.28);">📊</div>'
        '<div style="min-width:0;">'
        '<div style="font-size:0.90rem;font-weight:800;color:#0F172A;letter-spacing:-0.02em;line-height:1.18;">Predictive Analysis Framework</div>'
        '<div style="font-size:0.69rem;color:#64748B;margin-top:1px;">5-Layer Autonomous ML Studio</div>'
        '</div></div>'
        '<span style="background:#EEF2FF;border:1px solid #C7D2FE;color:#4338CA;border-radius:6px;padding:2px 6px;font-size:0.60rem;font-weight:700;flex-shrink:0;">5L</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Data input section
    st.sidebar.markdown(
        '<div style="font-size:0.66rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#64748B;margin-bottom:6px;">DATA SOURCE</div>',
        unsafe_allow_html=True,
    )
    data_source = st.sidebar.radio(
        "Select data source",
        ["Built-in Synthetic Anomaly Dataset", "Upload File (CSV / Excel / Parquet)"],
        label_visibility="collapsed",
    )

    df = None
    active_name = "Synthetic Benchmark"
    if data_source == "Built-in Synthetic Anomaly Dataset":
        df = load_synthetic_dataset()
        _render_sidebar_dataset_card(df, active_name)
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Choose CSV, Excel (.xls/.xlsx), or Parquet",
            type=["csv", "tsv", "txt", "xls", "xlsx", "parquet"],
        )
        if uploaded_file is not None:
            df = upload_dataset_file(uploaded_file)
            if df is not None:
                active_name = str(uploaded_file.name)
                _render_sidebar_dataset_card(df, active_name)
            else:
                st.sidebar.error("Could not parse any rows/columns from the uploaded file.")

    # Detect dataset changes here (before the health pills render) so switching
    # sources/uploads immediately clears stale results instead of showing old
    # per-layer output and a misleading "all layers complete" health bar.
    if df is not None:
        sig = f"{data_source}|{active_name}|{df.shape}|{'|'.join(map(str, df.columns))}"
        prev_sig = st.session_state.get("_dataset_sig")
        if prev_sig is not None and prev_sig != sig:
            _reset_dataset_session_state()
        st.session_state["_dataset_sig"] = sig

    layer_options = [
        "🤖 Autonomous Agent (All 5 Layers)",
        "Layer 1: Validation",
        "Layer 2: Analysis",
        "Layer 3: Modelling",
        "Layer 4: Reporting",
        "Layer 5: Versioning",
    ]
    if "sidebar_layer_radio" not in st.session_state or st.session_state["sidebar_layer_radio"] not in layer_options:
        st.session_state["sidebar_layer_radio"] = st.session_state.get("selected_layer", layer_options[0])
        if st.session_state["sidebar_layer_radio"] not in layer_options:
            st.session_state["sidebar_layer_radio"] = layer_options[0]

    pending_nav = st.session_state.pop("_pending_layer_nav", None)
    if pending_nav in layer_options:
        st.session_state["sidebar_layer_radio"] = pending_nav
        st.session_state["selected_layer"] = pending_nav

    # Layer selection
    st.sidebar.markdown(
        '<div style="font-size:0.66rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#64748B;margin:10px 0 6px 0;">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    selected_layer = st.sidebar.radio(
        "Select a layer",
        options=layer_options,
        key="sidebar_layer_radio",
        label_visibility="collapsed",
    )
    st.session_state["selected_layer"] = selected_layer
    st.session_state["_active_dataset_name"] = active_name if df is not None else "No Dataset"
    _render_sidebar_layer_pills()

    st.sidebar.divider()
    if st.sidebar.button("🔄 Reset Session / New Run", key="sidebar_reset_btn", width="stretch"):
        _reset_dataset_session_state()
        st.rerun()

    return {
        "data_source": data_source,
        "df": df,
        "selected_layer": selected_layer,
    }


def _render_top_navbar(selected_layer: str, df: pd.DataFrame | None, placeholder: Any = None) -> None:
    """Render a crisp white top breadcrumb & status header bar."""
    agent_state = st.session_state.get("agent_final_state") or {}
    ds_name = st.session_state.get("_active_dataset_name") or "No Dataset"
    shape_txt = f"{df.shape[0]:,} × {df.shape[1]}" if df is not None else "Awaiting Data"
    if agent_state:
        decs = agent_state.get("agent_decisions") or []
        ms = sum(float(d.get("duration_ms", 0.0)) for d in decs)
        status_pill = (
            f'<span style="background:#ECFDF5;border:1px solid #A7F3D0;color:#047857;'
            f'border-radius:999px;padding:3px 11px;font-size:0.72rem;font-weight:700;">● Pipeline Complete · {ms/1000:.1f}s</span>'
        )
    else:
        status_pill = (
            '<span style="background:#F1F5F9;border:1px solid #E2E8F0;color:#475569;'
            'border-radius:999px;padding:3px 11px;font-size:0.72rem;font-weight:600;">○ Ready to Run</span>'
        )

    nav_html = (
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;'
        f'padding:11px 18px;margin-bottom:12px;background:#FFFFFF;border:1px solid #E2E8F0;'
        f'border-radius:12px;box-shadow:0 1px 3px rgba(15,23,42,0.05);">'
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.86rem;">'
        f'<span style="color:#4F46E5;font-weight:700;">Predictive Analysis Framework</span>'
        f'<span style="color:#CBD5E1;">/</span>'
        f'<span style="color:#0F172A;font-weight:700;">{selected_layer}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<span class="paf-mono" style="background:#F8FAFC;border:1px solid #E2E8F0;color:#334155;'
        f'border-radius:999px;padding:3px 11px;font-size:0.72rem;">{ds_name} &middot; {shape_txt}</span>'
        f'{status_pill}'
        f'</div></div>'
    )
    target = placeholder if placeholder is not None else st
    target.markdown(nav_html, unsafe_allow_html=True)


def _set_pending_layer_nav(target_layer: str) -> None:
    """Callback to switch active workspace layer cleanly before the next Streamlit pass."""
    st.session_state["_pending_layer_nav"] = target_layer


def _render_top_stage_bar(selected_layer: str) -> None:
    """Render a horizontal 6-stage top navigation bar synced cleanly with the sidebar."""
    agent_state = st.session_state.get("agent_final_state") or {}
    statuses = agent_state.get("node_statuses") or {}
    lc = st.session_state.get("layer_complete") or {}

    def _badge(node_k: str | None, lc_k: str | None) -> str:
        if node_k is None:
            return "🚀"
        st_v = statuses.get(node_k)
        if st_v == "passed" or (not statuses and lc_k and lc.get(lc_k)):
            return "✓"
        if st_v == "warning":
            return "!"
        if st_v == "failed":
            return "✕"
        return "•"

    nav_specs = [
        ("🤖 Autonomous Agent (All 5 Layers)", "Overview", "top_nav_overview"),
        ("Layer 1: Validation", f"{_badge('layer1_validation', 'layer1')} L1 Data", "top_nav_l1"),
        ("Layer 2: Analysis", f"{_badge('layer2_analysis', 'layer2')} L2 EDA", "top_nav_l2"),
        ("Layer 3: Modelling", f"{_badge('layer3_modelling', 'layer3')} L3 Arena", "top_nav_l3"),
        ("Layer 4: Reporting", f"{_badge('layer4_reporting', 'layer4')} L4 Brief", "top_nav_l4"),
        ("Layer 5: Versioning", f"{_badge('layer5_versioning', 'layer5')} L5 Drift", "top_nav_l5"),
    ]
    cols = st.columns(len(nav_specs))
    for col, (opt_val, btn_label, btn_key) in zip(cols, nav_specs):
        is_active = selected_layer == opt_val
        col.button(
            btn_label,
            key=btn_key,
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=_set_pending_layer_nav if not is_active else None,
            args=(opt_val,) if not is_active else (),
        )


def _render_next_layer_button(next_label: str, key: str, ready: bool = True) -> None:
    """Render a sequential 'move to next layer' button for the manual 5-layer flow."""
    st.divider()
    col_a, col_b = st.columns([2.1, 1.9])
    with col_a:
        st.button(
            f"Next Stage → {next_label}",
            key=key,
            type="primary",
            width="stretch",
            on_click=_set_pending_layer_nav,
            args=(next_label,),
        )
    with col_b:
        if not ready:
            st.caption("Tip: run this layer first so the next layer has results to consume.")


def _reset_dataset_session_state() -> None:
    """Clear all dataset-specific pipeline results and column selections cleanly."""
    for k in (
        "agent_final_state",
        "agent_tab_l2_last_result",
        "agent_tab_l2_history",
        "standalone_l2_copilot_last_result",
        "standalone_l2_copilot_history",
        "pipeline_result",
        "eda_report",
        "layer5_summary",
        "layer5_drift_report",
        "layer1_report",
        "df_cleaned",
        "target_col",
        "timestamp_col",
        "group_col",
    ):
        st.session_state[k] = None
    st.session_state["target_cols"] = []
    st.session_state["unsupervised_mode"] = False
    st.session_state["approved_cleaning_ids"] = []
    st.session_state["rejected_cleaning_ids"] = []
    st.session_state["l1_manual_override_active"] = False
    st.session_state["layer_complete"] = {}


def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()
    load_session_state()
    
    # Render sidebar and get data
    sidebar_data = render_sidebar()
    df = sidebar_data["df"]
    selected_layer = sidebar_data["selected_layer"]
    
    # Store input data in session (dataset-change resets now happen in render_sidebar,
    # before the health pills / layer content render).
    if df is not None:
        st.session_state.df_input = df
        st.session_state.df_raw = df

        # Guard against stale column selections loaded from session_state.json
        valid_cols = set(map(str, df.columns))
        if st.session_state.get("target_col") not in valid_cols:
            st.session_state["target_col"] = None
        st.session_state["target_cols"] = [
            c for c in (st.session_state.get("target_cols") or []) if c in valid_cols
        ]
        if st.session_state.get("timestamp_col") not in valid_cols:
            st.session_state["timestamp_col"] = None
        if st.session_state.get("group_col") not in valid_cols:
            st.session_state["group_col"] = None
    
    # Ensure session state has necessary keys
    if "layer_complete" not in st.session_state:
        st.session_state["layer_complete"] = {}

    navbar_placeholder = st.empty()
    st.session_state["_navbar_placeholder"] = navbar_placeholder
    st.session_state["_render_top_navbar_fn"] = _render_top_navbar
    _render_top_navbar(selected_layer, df, navbar_placeholder)
    
    # Render the selected layer
    if df is None:
        st.markdown(
            '<div style="background:linear-gradient(135deg,#FFFFFF 0%,#EEF2FF 100%);'
            'border:1px solid #E2E8F0;border-radius:16px;padding:28px 30px;margin-bottom:16px;'
            'box-shadow:0 2px 6px rgba(15,23,42,0.04);">'
            '<div style="display:inline-block;background:#EEF2FF;border:1px solid #C7D2FE;'
            'color:#4338CA;border-radius:999px;padding:3px 11px;font-size:0.72rem;font-weight:700;margin-bottom:10px;">5-LAYER AUTONOMOUS ML STUDIO</div>'
            '<h2 style="margin:0 0 8px 0;color:#0F172A;font-weight:800;letter-spacing:-0.02em;">Upload a Dataset to Launch Predictive Analysis Framework</h2>'
            '<p style="color:#475569;margin:0;font-size:0.93rem;max-width:760px;line-height:1.55;">'
            'Select the <b>Built-in Synthetic Dataset</b> or drop any <b>CSV, Excel (.xls/.xlsx), or Parquet</b> file in the left sidebar. '
            'The autonomous agent validates schemas, engineers &amp; verifies features, compares models dynamically, and builds drift-ready reports.'
            '</p></div>'
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;">'
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:18px;box-shadow:0 1px 3px rgba(15,23,42,0.04);">'
            '<div style="font-size:0.72rem;font-weight:700;color:#4F46E5;margin-bottom:6px;">01 · VALIDATION &amp; TARGET AI</div>'
            '<div style="font-size:0.95rem;font-weight:700;color:#0F172A;margin-bottom:4px;">Smart Schema &amp; Cleaning</div>'
            '<div style="font-size:0.81rem;color:#64748B;line-height:1.45;">Detects univariate, multi-target or unsupervised problems and explains quality findings in plain language.</div>'
            '</div>'
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:18px;box-shadow:0 1px 3px rgba(15,23,42,0.04);">'
            '<div style="font-size:0.72rem;font-weight:700;color:#059669;margin-bottom:6px;">02 · EDA &amp; SELF-REPAIR GATE</div>'
            '<div style="font-size:0.95rem;font-weight:700;color:#0F172A;margin-bottom:4px;">PandasAI + Leak Verification</div>'
            '<div style="font-size:0.81rem;color:#64748B;line-height:1.45;">Interactive natural-language EDA chat alongside an automatic leakage, Inf, and duplicate feature repair gate.</div>'
            '</div>'
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:18px;box-shadow:0 1px 3px rgba(15,23,42,0.04);">'
            '<div style="font-size:0.72rem;font-weight:700;color:#0284C7;margin-bottom:6px;">03 · ARENA &amp; DRIFT MLOPS</div>'
            '<div style="font-size:0.95rem;font-weight:700;color:#0F172A;margin-bottom:4px;">Model Leaderboard &amp; PSI</div>'
            '<div style="font-size:0.81rem;color:#64748B;line-height:1.45;">Compares models dynamically via CV, exports scored anomalies &amp; HTML reports, and tracks MLflow &amp; KS/PSI drift.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        st.stop()

    _render_top_stage_bar(selected_layer)
    
    # Render the selected layer
    if selected_layer == "🤖 Autonomous Agent (All 5 Layers)":
        render_agent_orchestrator_ui(df, st.session_state)
    
    elif selected_layer == "Layer 1: Validation":
        render_layer_1(df, st.session_state)
        _render_next_layer_button(
            "Layer 2: Analysis",
            "next_layer_from_l1",
            ready=bool(st.session_state.get("layer1_report")),
        )
    
    elif selected_layer == "Layer 2: Analysis":
        render_layer_2(df, st.session_state)
        _render_next_layer_button(
            "Layer 3: Modelling",
            "next_layer_from_l2",
            ready=bool(st.session_state.get("eda_report")),
        )
    
    elif selected_layer == "Layer 3: Modelling":
        render_layer_3(df, st.session_state)
        _render_next_layer_button(
            "Layer 4: Reporting",
            "next_layer_from_l3",
            ready=bool(st.session_state.get("pipeline_result")),
        )
    
    elif selected_layer == "Layer 4: Reporting":
        render_layer_4(df, st.session_state)
        _render_next_layer_button(
            "Layer 5: Versioning",
            "next_layer_from_l4",
            ready=bool(st.session_state["layer_complete"].get("layer4")),
        )
    
    elif selected_layer == "Layer 5: Versioning":
        render_layer_5(df, st.session_state)
    
    # Save session state
    save_session_state()


if __name__ == "__main__":
    main()