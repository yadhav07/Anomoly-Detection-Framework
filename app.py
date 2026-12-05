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
    page_title="Anomaly Agentic AI Framework",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }
    .stSelectbox [data-baseweb="select"] > div {
        min-height: 2.85rem;
    }
    .stButton > button {
        min-height: 2.85rem;
        border-radius: 10px;
        font-weight: 600;
    }
    [data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.32);
        padding: 0.65rem 0.85rem;
        border-radius: 10px;
        background: rgba(248, 250, 252, 0.35);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        font-weight: 600;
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


def save_session_state():
    """Persist session state to file."""
    try:
        with open("session_state.json", "w") as f:
            json.dump(st.session_state, f)
    except Exception:
        pass


def load_session_state():
    """Load session state from file - only load keys not already in session state to preserve navigation."""
    try:
        with open("session_state.json", "r") as f:
            data = json.load(f)
            for key, value in data.items():
                if key not in st.session_state:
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
    if agent_state:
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
    else:
        if session["layer_complete"].get("layer2") and session.get("eda_report"):
            profile = session["eda_report"].get("profile", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", profile.get("row_count", 0))
            c2.metric("Columns", profile.get("column_count", 0))
            c3.metric("Memory (MB)", profile.get("memory_usage_mb", 0))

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


def render_sidebar() -> dict:
    """Render the sidebar with layer selection and data input."""
    st.sidebar.title("🛡️ Anomaly Agentic AI Framework")
    
    # Data input section
    st.sidebar.header("📁 Data Input")
    data_source = st.sidebar.radio(
        "Select data source",
        ["Built-in Synthetic Anomaly Dataset", "Upload File (CSV / Excel / Parquet)"],
    )

    df = None
    if data_source == "Built-in Synthetic Anomaly Dataset":
        df = load_synthetic_dataset()
        st.sidebar.success(f"Loaded synthetic dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Choose CSV, Excel (.xls/.xlsx), or Parquet",
            type=["csv", "tsv", "txt", "xls", "xlsx", "parquet"],
        )
        if uploaded_file is not None:
            df = upload_dataset_file(uploaded_file)
            if df is not None:
                st.sidebar.success(f"Loaded {uploaded_file.name}: {df.shape[0]} rows, {df.shape[1]} columns")
            else:
                st.sidebar.error("Could not parse any rows/columns from the uploaded file.")
    
    # Layer selection
    st.sidebar.header("🧭 Framework Layers")
    layer_options = [
        "🤖 Autonomous Agent (All 5 Layers)",
        "Layer 1: Validation",
        "Layer 2: Analysis",
        "Layer 3: Modelling",
        "Layer 4: Reporting",
        "Layer 5: Versioning",
    ]
    current_layer = st.session_state.get("selected_layer", "🤖 Autonomous Agent (All 5 Layers)")
    if current_layer not in layer_options:
        current_layer = "🤖 Autonomous Agent (All 5 Layers)"
    default_index = layer_options.index(current_layer)

    selected_layer = st.sidebar.radio(
        "Select a layer",
        options=layer_options,
        index=default_index,
        key="sidebar_layer_radio",
    )
    st.session_state["selected_layer"] = selected_layer
    if st.session_state.get("agent_final_state"):
        st.sidebar.caption("✅ Agent run ready — click any Layer above to inspect.")

    if st.sidebar.button("🔄 Reset Session / New Run", key="sidebar_reset_btn"):
        for k in (
            "agent_final_state",
            "agent_tab_l2_last_result",
            "standalone_l2_copilot_last_result",
            "pipeline_result",
            "eda_report",
            "layer5_summary",
            "layer5_drift_report",
            "layer1_report",
            "df_cleaned",
            "target_col",
            "target_cols",
            "unsupervised_mode",
            "approved_cleaning_ids",
            "rejected_cleaning_ids",
            "timestamp_col",
            "group_col",
        ):
            st.session_state[k] = None
        st.session_state["layer_complete"] = {}
        st.rerun()

    return {
        "data_source": data_source,
        "df": df,
        "selected_layer": selected_layer,
    }


def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()
    load_session_state()
    
    # Render sidebar and get data
    sidebar_data = render_sidebar()
    df = sidebar_data["df"]
    selected_layer = sidebar_data["selected_layer"]
    
    # Store input data in session and auto-reset stale results when dataset changes
    if df is not None:
        sig = f"{sidebar_data['data_source']}|{df.shape}|{'|'.join(map(str, df.columns))}"
        prev_sig = st.session_state.get("_dataset_sig")
        if prev_sig is not None and prev_sig != sig:
            for k in (
                "agent_final_state",
                "agent_tab_l2_last_result",
                "standalone_l2_copilot_last_result",
                "pipeline_result",
                "eda_report",
                "layer5_summary",
                "layer5_drift_report",
                "target_col",
                "timestamp_col",
                "group_col",
            ):
                st.session_state[k] = None
            st.session_state["layer_complete"] = {}
        st.session_state["_dataset_sig"] = sig
        st.session_state.df_input = df
        st.session_state.df_raw = df
    
    # Ensure session state has necessary keys
    if "layer_complete" not in st.session_state:
        st.session_state["layer_complete"] = {}
    
    # Render the selected layer
    if df is None:
        st.info("👈 Please select a data source from the sidebar to begin.")
        st.stop()
    
    # Render the selected layer
    if selected_layer == "🤖 Autonomous Agent (All 5 Layers)":
        render_agent_orchestrator_ui(df, st.session_state)
    
    elif selected_layer == "Layer 1: Validation":
        render_layer_1(df, st.session_state)
    
    elif selected_layer == "Layer 2: Analysis":
        render_layer_2(df, st.session_state)
    
    elif selected_layer == "Layer 3: Modelling":
        render_layer_3(df, st.session_state)
    
    elif selected_layer == "Layer 4: Reporting":
        render_layer_4(df, st.session_state)
    
    elif selected_layer == "Layer 5: Versioning":
        render_layer_5(df, st.session_state)
    
    # Save session state
    save_session_state()


if __name__ == "__main__":
    main()