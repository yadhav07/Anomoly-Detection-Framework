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

from layer1_validation import get_module_info as get_layer1_info
from layer1_validation import validate_upload as layer1_validate
from layer2_analysis import get_module_info as get_layer2_info
from layer2_analysis import run_eda_analysis as layer2_run
from layer3_modelling.pipeline import run_pipeline
from layer4_reporting.blocks.html_report_builder import HTMLReportBuilder
from layer4_reporting.blocks.pipeline import ReportingPipeline, run_reporting_pipeline
from layer5_versioning import get_module_info as get_layer5_info
from layer5_versioning.ui import create_ui_pipeline, render_layer5_ui, record_pipeline_run
from agent_ui import render_agent_orchestrator_ui, render_eda_copilot_panel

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
        "target_col": None,
        "timestamp_col": None,
        "group_col": None,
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


def upload_csv_file(uploaded_file) -> pd.DataFrame:
    """Upload and parse a CSV file."""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error reading CSV file: {e}")
        return pd.DataFrame()


def upload_parquet_file(uploaded_file) -> pd.DataFrame:
    """Upload and parse a Parquet file."""
    try:
        df = pd.read_parquet(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error reading Parquet file: {e}")
        return pd.DataFrame()


# ─── Layer Rendering ───────────────────────────────────────────────────────────

def render_layer_1(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 1: Data Validation."""
    st.sidebar.success("✅ Layer 1: Validation" if session["layer_complete"].get("layer1") else "📋 Layer 1: Validation")
    
    st.info("### Layer 1: Data Validation")
    st.caption("Validates data quality, schema compliance, and target consistency.")
    
    # Display previous validation results if user returns to Layer 1
    if session["layer_complete"].get("layer1"):
        if session.get("pipeline_result") and "validation_report" in session["pipeline_result"]:
            st.success("✅ Validation complete!")
            prev_result = session["pipeline_result"]["validation_report"]
            st.info(f"Target type detected: {prev_result.get('detected_target_type', 'unknown')}")
            st.info(f"Missing data ratio: {prev_result.get('data_profile', {}).get('missing_ratio', 0):.2%}")
            if prev_result.get("errors"):
                st.error(f"Errors: {', '.join(prev_result.get('errors', []))}")
            if prev_result.get("warnings"):
                st.warning(f"Warnings: {', '.join(prev_result.get('warnings', []))}")
    
    # Validation controls
    with st.expander("Validation Options", expanded=True):
        # Initialize from session state, fall back to empty
        target_col = session.get("target_col", "")
        timestamp_col = session.get("timestamp_col", "")
        group_col = session.get("group_col", "")
        
        # Dynamically suggest columns from dataframe
        df_columns = list(df.columns) if df is not None else []
        
        # Use selectbox with dynamic columns, preserving session state selection
        if df_columns:
            default_target_idx = (
                df_columns.index(target_col)
                if target_col in df_columns
                else (df_columns.index("target") if "target" in df_columns else 0)
            )
            # df_columns.index(target_col) if target_col in df_columns else 0,
            target_col = st.selectbox(
                "Target column (anomaly flag)", 
                df_columns, 
                default_target_idx,
                help="Select the binary anomaly flag column"
            )
            timestamp_col = st.selectbox(
                "Timestamp column (optional)", 
                [""] + df_columns, 
                0 if timestamp_col not in df_columns else (df_columns.index(timestamp_col) + 1 if timestamp_col else 0),
                help="Select timestamp column or leave empty"
            )
            group_col = st.selectbox(
                "Group/Device ID column (optional)", 
                [""] + df_columns, 
                0 if group_col not in df_columns else (df_columns.index(group_col) + 1 if group_col else 0),
                help="Select group/ID column or leave empty"
            )
        else:
            # No columns yet - use text inputs as fallback
            target_col = st.text_input("Target column (anomaly flag)", value=target_col)
            timestamp_col = st.text_input("Timestamp column (optional)", value=timestamp_col)
            group_col = st.text_input("Group/Device ID column (optional)", value=group_col)
    
    if st.button("Run Validation", key="run_layer1_btn"):
        # Run validation only if not already completed
        if not session["layer_complete"].get("layer1"):
            with st.spinner("Validating data..."):
                result = layer1_validate(
                    df,
                    target_col=target_col or None,
                    timestamp_col=timestamp_col or None,
                    group_col=group_col or None,
                )
            
            # Store results in session
            session["target_col"] = target_col
            session["timestamp_col"] = timestamp_col
            session["group_col"] = group_col
            session["layer_complete"]["layer1"] = True
            save_session_state()
            
            # Store validation result in pipeline_result for persistence across layer switches
            if "pipeline_result" not in session or session["pipeline_result"] is None:
                session["pipeline_result"] = {}
            session["pipeline_result"]["validation_report"] = result
            
            st.success("Validation complete!")
            st.info(f"Target type detected: {result.get('detected_target_type', 'unknown')}")
            st.info(f"Missing data ratio: {result.get('data_profile', {}).get('missing_ratio', 0):.2%}")
            
            if result.get("errors"):
                st.error(f"Errors: {', '.join(result.get('errors', []))}")
            
            if result.get("warnings"):
                st.warning(f"Warnings: {', '.join(result.get('warnings', []))}")
    
    # Move to next layer button - OUTSIDE the Run Validation button block
    # so it persists across reruns
    if session["layer_complete"].get("layer1") and not session["layer_complete"].get("layer2"):
        if st.button("→ Move to Layer 2: Analysis", key="move_to_layer2"):
            st.session_state["selected_layer"] = "Layer 2: Analysis"
            st.rerun()
    
    # Show dependency info
    if not session["layer_complete"].get("layer1", False):
        st.caption("Complete Layer 1 to proceed to Layer 2")
    
    return {"target_col": target_col, "timestamp_col": timestamp_col, "group_col": group_col}


def render_layer_2(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 2: Analysis."""
    st.sidebar.success("✅ Layer 2: Analysis" if session["layer_complete"].get("layer2") else "📊 Layer 2: Analysis")
    
    st.info("### Layer 2: Exploratory Data Analysis")
    st.caption("Performs EDA, feature distributions, correlation analysis, and drift detection.")
    
    # Display previous EDA results if user returns to Layer 2
    if session["layer_complete"].get("layer2"):
        if session.get("eda_report"):
            st.success("✅ Analysis complete!")
            profile = session["eda_report"].get("profile", {})
            if profile:
                st.info(f"**Row count:** {profile.get('row_count', 0)}")
                st.info(f"**Column count:** {profile.get('column_count', 0)}")
                st.info(f"**Memory usage:** {profile.get('memory_usage_mb', 0)} MB")
            corr = session["eda_report"].get("correlations", {})
            if corr.get("top_correlated"):
                st.write("**Top correlations with target:**")
                for feature, corr in corr["top_correlated"][:5]:
                    sign = "🔺" if corr > 0 else "🔻"
                    st.write(f"{feature}: {corr:.4f} {sign}")
    
    with st.expander("Analysis Options", expanded=True):
        target_col = st.text_input("Target column", value=session.get("target_col", ""))
        method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
    
    if st.button("Run Analysis", key="run_layer2_btn"):
        # Run analysis only if not already completed
        if not session["layer_complete"].get("layer2"):
            with st.spinner("Running analysis..."):
                result = layer2_run(df, target_col=target_col or None)
            
            # Store results in session
            session["eda_report"] = result
            session["layer_complete"]["layer2"] = True
            session["target_col"] = target_col
            save_session_state()
            
            st.success("Analysis complete!")
            
            # Display profile
            profile = result.get("profile", {})
            if profile:
                st.info(f"**Row count:** {profile.get('row_count', 0)}")
                st.info(f"**Column count:** {profile.get('column_count', 0)}")
                st.info(f"**Memory usage:** {profile.get('memory_usage_mb', 0)} MB")
            
            # Display correlations
            corr = result.get("correlations", {})
            if corr.get("top_correlated"):
                st.write("**Top correlations with target:**")
                for feature, corr in corr["top_correlated"][:5]:
                    sign = "🔺" if corr > 0 else "🔻"
                    st.write(f"{feature}: {corr:.4f} {sign}")
        else:
            st.info("Analysis already completed. Results preserved above.")
    
    # Move to next layer button - OUTSIDE the Run Analysis button block
    if session["layer_complete"].get("layer2") and not session["layer_complete"].get("layer3"):
        if st.button("→ Move to Layer 3: Modelling", key="move_to_layer3"):
            st.session_state["selected_layer"] = "Layer 3: Modelling"
            st.rerun()

    st.divider()
    render_eda_copilot_panel(
        df=df,
        target_col=target_col or None,
        key_prefix="standalone_l2_copilot",
    )
    
    # Dependency info
    l1_complete = session["layer_complete"].get("layer1", False)
    l2_complete = session["layer_complete"].get("layer2", False)
    if not l1_complete:
        st.caption("Complete Layer 1 before Layer 2")
    elif not l2_complete and l1_complete:
        st.caption("Complete Layer 2 before Layer 3")
    
    return {"target_col": target_col}


def render_layer_3(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 3: Modelling."""
    st.sidebar.success("✅ Layer 3: Modelling" if session["layer_complete"].get("layer3") else "📈 Layer 3: Modelling")
    
    st.info("### Layer 3: Modelling - Anomaly Detection Pipeline")
    st.caption("Runs the full 6-block modelling pipeline with CV selector, TabPFN, decision engine, adaptive baseline, AutoGluon ensemble, and unified summary.")
    
    with st.expander("Pipeline Options", expanded=True):
        target_col = st.text_input("Target column (anomaly flag)", value=session.get("target_col", "target"))
        timestamp_col = st.text_input("Timestamp column (optional)", value=session.get("timestamp_col", ""))
        domain = st.selectbox("DKB Domain", ["general", "finance_fraud", "iot_streaming"], index=["general", "finance_fraud", "iot_streaming"].index(session.get("domain", "general")))
        use_streaming = st.checkbox("Low-latency streaming mode", value=session.get("use_streaming", False))
        threshold = st.slider("Anomaly probability threshold", 0.0, 1.0, float(session.get("threshold", 0.5)))
    
    col1, col2 = st.columns([1, 1])
    with col1:
        run_pipeline_btn = st.button("▶️ Run Anomaly Detection Pipeline", key="run_pipeline_btn")
    with col2:
        clear_cache_btn = st.button("🗑️ Clear Cache", key="clear_cache_btn")
    
    if run_pipeline_btn:
        with st.spinner("Running anomaly detection pipeline..."):
            try:
                # Prepare data
                target_col_name = target_col if target_col else None
                timestamp_col_name = timestamp_col if timestamp_col else None
                
                result = run_pipeline(
                    df=df,
                    target_col=target_col_name,
                    timestamp_col=timestamp_col_name,
                    domain=domain,
                    use_streaming=use_streaming,
                    save_results=False,
                )
                
                # Store results in session
                session["pipeline_result"] = result
                session["layer_complete"]["layer3"] = True
                session["domain"] = domain
                session["threshold"] = threshold
                session["target_col"] = target_col
                save_session_state()
                
                st.success("✅ Pipeline completed successfully!")
                
                # Display results
                if result:
                    col_a, col_b, col_c, col_d = st.columns(4)
                    champion = result.get("champion_model", "N/A")
                    anomaly_count = result.get("anomaly_count", 0)
                    cv_strategy = result.get("cv_metadata", {}).get("strategy", "N/A")
                    primary_metric = result.get("evaluation_metrics", {}).get("f1", result.get("evaluation_metrics", {}).get("roc_auc", 0))
                    
                    with col_a:
                        st.metric("Champion Model", champion)
                    with col_b:
                        st.metric("Detected Anomalies", anomaly_count)
                    with col_c:
                        st.metric("CV Strategy", cv_strategy)
                    with col_d:
                        st.metric("Primary Metric", f"{primary_metric:.4f}")
                    
                    # Show routing decision
                    routing = result.get("routing_decision", {})
                    if routing:
                        st.info(f"**Routing Decision**: {routing.get('decision', 'unknown')}")
                    
                    # Show feature importance if available
                    importances = result.get("feature_importance")
                    if importances:
                        st.write("**Feature Importance (top 5):**")
                        for feat, imp in list(importances.items())[:5]:
                            st.write(f"• {feat}: {imp:.4f}")
            
            except Exception as e:
                st.error(f"❌ Pipeline error: {str(e)}")
                import traceback
                st.exception(traceback.format_exc())
    
    # Display previous pipeline results if user returns to Layer 3
    if session["layer_complete"].get("layer3") and session.get("pipeline_result"):
        st.success("✅ Pipeline previously completed!")
        prev_result = session["pipeline_result"]
        col_a, col_b, col_c, col_d = st.columns(4)
        champion = prev_result.get("champion_model", "N/A")
        anomaly_count = prev_result.get("anomaly_count", 0)
        cv_strategy = prev_result.get("cv_metadata", {}).get("strategy", "N/A")
        primary_metric = prev_result.get("evaluation_metrics", {}).get("f1", prev_result.get("evaluation_metrics", {}).get("roc_auc", 0))
        
        with col_a:
            st.metric("Champion Model", champion)
        with col_b:
            st.metric("Detected Anomalies", anomaly_count)
        with col_c:
            st.metric("CV Strategy", cv_strategy)
        with col_d:
            st.metric("Primary Metric", f"{primary_metric:.4f}")
        
        routing = prev_result.get("routing_decision", {})
        if routing:
            st.info(f"**Routing Decision**: {routing.get('decision', 'unknown')}")
    
    # Move to next layer button - OUTSIDE the Run Pipeline button block
    if session["layer_complete"].get("layer3") and not session["layer_complete"].get("layer4"):
        if st.button("→ Move to Layer 4: Reporting", key="move_to_layer4"):
            st.session_state["selected_layer"] = "Layer 4: Reporting"
            st.rerun()
    
    # Dependency info
    l1 = session["layer_complete"].get("layer1", False)
    l2 = session["layer_complete"].get("layer2", False)
    if not l1:
        st.caption("Complete Layer 1 first")
    elif not l2 and l1:
        st.caption("Complete Layer 2 before Layer 3")
    if session.get("pipeline_result"):
        st.caption("💡 Run Layer 4 to generate reports")
    
    return {"target_col": target_col, "timestamp_col": timestamp_col, "domain": domain, "use_streaming": use_streaming, "threshold": threshold}


def render_layer_4(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 4: Reporting."""
    st.sidebar.success("✅ Layer 4: Reporting" if session["layer_complete"].get("layer4") else "📝 Layer 4: Reporting")
    
    st.info("### Layer 4: Reporting")
    st.caption("Generates reports, dashboards, and export formats (PDF, HTML, Excel).")
    
    # Check if pipeline has been run
    if not session.get("pipeline_result"):
        st.warning("⚠️ Run Layer 3 pipeline first to generate reporting data.")
        if st.button("Run Layer 3 First", key="run_layer3_for_reporting"):
            st.info("Please run Layer 3 pipeline first.")
        return {"report_generated": False}
    
    # Check if Layer 4 module is implemented
    try:
        from layer4_reporting.blocks.html_report_builder import HTMLReportBuilder
        from layer4_reporting.blocks.pipeline import ReportingPipeline
        layer4_implemented = True
    except ImportError as e:
        st.warning(f"Layer 4 import failed: {str(e)}")
        layer4_implemented = False
    
    if not layer4_implemented:
        st.info("### Layer 4: Reporting")
        st.caption("Generates reports, dashboards, and export formats (PDF, HTML, Excel).")
        st.info("Layer 4 module files contain implementation for teammate.")
        if st.button("Generate Report", key="run_layer4_btn"):
            st.info("Layer 4 reporting module implementation needed.")
        return {"report_generated": False}
    
    # Run reporting
    with st.spinner("Generating report..."):
        try:
            pipeline = ReportingPipeline()
            result = pipeline.run(
                session["pipeline_result"],
                feature_names=session.get("pipeline_result", {}).get("feature_names"),
            )
        except Exception as e:
            st.error(f"❌ Report generation error: {str(e)}")
            raise
    
    st.success("Report generated successfully!")
    
    # Display download link
    if result.get("html"):
        st.download_button(
            label="Download HTML Report",
            data=result["html"],
            file_name="anomaly_detection_report.html",
            mime="text/html",
        )
    
    if result.get("summary"):
        st.write("**Report Summary:**")
        st.write(result["summary"])
    
    session["layer_complete"]["layer4"] = True
    save_session_state()
    
    # Move to next layer button - OUTSIDE the reporting block
    if session["layer_complete"].get("layer4") and not session["layer_complete"].get("layer5"):
        if st.button("→ Move to Layer 5: Versioning", key="move_to_layer5"):
            st.session_state["selected_layer"] = "Layer 5: Versioning"
            st.rerun()
    
    # Dependency info
    l3 = session["layer_complete"].get("layer3", False)
    l4 = session["layer_complete"].get("layer4", False)
    if not l3:
        st.caption("Complete Layer 3 first before Layer 4")
    elif not l4 and l3:
        st.caption("Complete Layer 4 before Layer 5")
    
    return {"report_generated": True}


def render_layer_5(df: pd.DataFrame, session: dict) -> dict:
    """Render Layer 5: Versioning and Concerns - Full implementation per PDF plan."""
    st.sidebar.success("✅ Layer 5: Versioning" if session["layer_complete"].get("layer5") else "📦 Layer 5: Versioning")
    
    st.info("### Layer 5: Versioning and Concerns")
    st.caption("AI Flow Tracking, Check Points, Drift Detection, Structured Logging, Feature Registry, and Local Security.")
    
    # Initialize Layer 5 pipeline
    try:
        pipe = create_ui_pipeline()
    except Exception as e:
        st.error(f"Failed to initialize Layer 5 pipeline: {e}")
        return {"layer5_accessible": False}
    
    # Check if layer 4 is complete
    if not session["layer_complete"].get("layer4", False):
        st.warning("⚠️ Complete Layer 4 first before proceeding to Layer 5.")
        if st.button("Complete Layer 4 first", key="complete_layer4"):
            st.info("Please complete Layer 4 first.")
        return {"layer5_accessible": False}
    
    # Render the full Layer 5 UI from ui.py
    render_layer5_ui(pipe, df, session)
    
    session["layer_complete"]["layer5"] = True
    save_session_state()
    
    st.info("🎉 Layer 5: Versioning complete! All layers finished.")
    
    return {"layer5_accessible": True}


def render_sidebar() -> dict:
    """Render the sidebar with layer selection and data input."""
    st.sidebar.title("🛡️ Anomaly Agentic AI Framework")
    
    # Data input section
    st.sidebar.header("📁 Data Input")
    data_source = st.sidebar.radio(
        "Select data source",
        ["Built-in Synthetic Anomaly Dataset", "Upload .csv file", "Upload .parquet file"]
    )
    
    df = None
    if data_source == "Built-in Synthetic Anomaly Dataset":
        df = load_synthetic_dataset()
        st.sidebar.success(f"Loaded synthetic dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    elif data_source == "Upload .csv file":
        uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            df = upload_csv_file(uploaded_file)
            st.sidebar.success(f"Loaded CSV: {df.shape[0]} rows, {df.shape[1]} columns")
    elif data_source == "Upload .parquet file":
        uploaded_file = st.sidebar.file_uploader("Choose a Parquet file", type=["parquet"])
        if uploaded_file is not None:
            df = upload_parquet_file(uploaded_file)
            st.sidebar.success(f"Loaded Parquet: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Layer selection
    st.sidebar.header("🧭 Framework Layers")
    layer_options = {
        "🤖 Autonomous Agent (All 5 Layers)": "🤖 Autonomous Agent (All 5 Layers)",
        "Layer 1: Validation": "Layer 1: Validation",
        "Layer 2: Analysis": "Layer 2: Analysis",
        "Layer 3: Modelling": "Layer 3: Modelling",
        "Layer 4: Reporting": "Layer 4: Reporting",
        "Layer 5: Versioning": "Layer 5: Versioning",
    }
    
    # Use session state selected_layer or default to Autonomous Agent
    # list(layer_options.keys()).index(st.session_state.get("selected_layer", "Layer 1: Validation")),
    current_layer = st.session_state.get("selected_layer", "🤖 Autonomous Agent (All 5 Layers)")
    if current_layer not in layer_options:
        current_layer = "🤖 Autonomous Agent (All 5 Layers)"
    default_index = list(layer_options.keys()).index(current_layer)
    
    selected_layer = st.sidebar.radio(
        "Select a layer",
        options=list(layer_options.keys()),
        index=default_index,
    )

    if st.sidebar.button("🔄 Reset Session / New Run", key="sidebar_reset_btn"):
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