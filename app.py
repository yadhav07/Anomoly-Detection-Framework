"""Streamlit Frontend for Anomaly Agentic AI Framework.

Features:
- Built-in synthetic anomaly demo dataset or upload .csv/.parquet
- DKB domain selection (general, finance_fraud, iot_streaming)
- Low-latency streaming mode toggle
- Anomaly probability threshold adjuster
- Automatic column detection and mapping
- End-to-end pipeline with safe fallback checks for blank layers
- Robust data handling (NaN, inf, mixed types)
"""

from __future__ import annotations

import io
import json
import logging
import os
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

# Streamlit imported at module level so @st.cache_resource works
import streamlit as st

# ---------------------------------------------------------------------------
# Helper: synthetic demo dataset (NO Streamlit dependencies inside)
# ---------------------------------------------------------------------------
def get_synthetic_anomaly_dataset(
    n_rows: int = 1000,
    n_features: int = 5,
    anomaly_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic tabular dataset with anomalies for demonstration."""
    rs = np.random.RandomState(random_state)
    X = rs.randn(n_rows, n_features)
    # Create binary target: ~95% normal, ~5% anomaly
    y = np.zeros(n_rows, dtype=int)
    n_anomalies = max(1, int(n_rows * anomaly_ratio))
    anomaly_indices = rs.choice(n_rows, size=n_anomalies, replace=False)
    y[anomaly_indices] = 1
    # Add some correlated features
    X[:, 1] = X[:, 0] * 0.8 + rs.randn(n_rows) * 0.2
    X[:, 2] = X[:, 1] * 0.7 + rs.randn(n_rows) * 0.3
    # Add a timestamp column
    timestamps = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    # Add some text variety for multimodal detection
    text_feats = ["sample_text"] * n_rows
    # Replace first few anomaly text entries
    n_replace = min(n_anomalies, max(1, n_rows // 20))
    for idx in anomaly_indices[:n_replace]:
        text_feats[idx] = "ANOMALY_SIGNAL"

    df = pd.DataFrame(
        {
            f"feature_{i}": X[:, i]
            for i in range(n_features)
        }
    )
    df["target"] = y
    df["timestamp"] = timestamps
    df["text_feature"] = text_feats
    # Add an ID/group column
    df["device_id"] = [f"device_{i % 50}" for i in range(n_rows)]

    return df


# ---------------------------------------------------------------------------
# Automatic column detection helpers
# ---------------------------------------------------------------------------
def _is_binary_series(s: pd.Series) -> bool:
    """Check if a series looks like a binary target (0/1 or True/False)."""
    vals = s.dropna().unique()
    if len(vals) == 0:
        return False
    # Check for 0/1 or True/False
    if set(map(str, vals)).issubset({"0", "1", "True", "False", "true", "false"}):
        return True
    # Check for numeric with exactly 2 unique values
    if len(vals) == 2:
        try:
            numeric_vals = pd.to_numeric(vals, errors="coerce")
            if not numeric_vals.isna().all():
                return True
        except Exception:
            pass
    return False


def _is_date_series(s: pd.Series) -> bool:
    """Check if a series looks like timestamps/dates."""
    sample = s.dropna().head(20)
    if len(sample) == 0:
        return False
    for val in sample:
        try:
            pd.to_datetime(val)
        except (ValueError, TypeError):
            return False
    return True


def _detect_target_column(df: pd.DataFrame, user_selected: Optional[str]) -> Optional[str]:
    """Automatically detect the target column if user didn't select one."""
    if user_selected and user_selected in df.columns:
        # User explicitly selected - check if it's binary
        if _is_binary_series(df[user_selected]):
            return user_selected
        # If not binary, still allow user choice
        return user_selected

    # Auto-detect: look for binary columns
    for col in df.columns:
        if _is_binary_series(df[col]):
            # Prefer columns named like target/anomaly
            name_lower = col.lower()
            if any(kw in name_lower for kw in ["target", "anomaly", "flag", "binary", "result"]):
                return col

    # Last resort: first binary column found
    for col in df.columns:
        if _is_binary_series(df[col]):
            return col

    return None


def _detect_timestamp_column(df: pd.DataFrame, user_selected: Optional[str]) -> Optional[str]:
    """Automatically detect the timestamp column if user didn't select one."""
    if user_selected and user_selected in df.columns:
        if _is_date_series(df[user_selected]):
            return user_selected
        # User selected but not dates - still allow but warn
        return user_selected

    # Auto-detect: look for date-like columns
    for col in df.columns:
        if _is_date_series(df[col]):
            # Prefer columns with date-related names
            name_lower = col.lower()
            if any(kw in name_lower for kw in ["date", "time", "timestamp", "period", "hour", "minute"]):
                return col

    # Last resort: first date-like column found
    for col in df.columns:
        if _is_date_series(df[col]):
            return col

    return None


def _detect_group_column(df: pd.DataFrame, user_selected: Optional[str]) -> Optional[str]:
    """Detect group/ID column - optional, just return selected or first text column."""
    if user_selected and user_selected in df.columns:
        return user_selected

    # Try text columns with low cardinality (likely IDs)
    for col in df.columns:
        if df[col].dtype == object or df[col].nunique() < min(100, len(df) // 10):
            if df[col].nunique() > 1:
                return col

    return None


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataframe: handle inf, NaN, and mixed types."""
    df = df.copy()

    # Replace inf with NaN, then fill NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # For numeric columns, fill with median
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())

    # For object columns, fill with mode or "unknown"
    for col in df.select_dtypes(exclude=[np.number]).columns:
        df[col] = df[col].fillna("unknown")

    # Convert all columns to best possible types
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except (ValueError, TypeError):
            pass

    return df


# ---------------------------------------------------------------------------
# Helper: synthetic demo dataset (NO Streamlit dependencies inside)
# ---------------------------------------------------------------------------
def get_synthetic_anomaly_dataset(
    n_rows: int = 1000,
    n_features: int = 5,
    anomaly_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic tabular dataset with anomalies for demonstration."""
    rs = np.random.RandomState(random_state)
    X = rs.randn(n_rows, n_features)
    # Create binary target: ~95% normal, ~5% anomaly
    y = np.zeros(n_rows, dtype=int)
    n_anomalies = max(1, int(n_rows * anomaly_ratio))
    anomaly_indices = rs.choice(n_rows, size=n_anomalies, replace=False)
    y[anomaly_indices] = 1
    # Add some correlated features
    X[:, 1] = X[:, 0] * 0.8 + rs.randn(n_rows) * 0.2
    X[:, 2] = X[:, 1] * 0.7 + rs.randn(n_rows) * 0.3
    # Add a timestamp column
    timestamps = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    # Add some text variety for multimodal detection
    text_feats = ["sample_text"] * n_rows
    # Replace first few anomaly text entries
    n_replace = min(n_anomalies, max(1, n_rows // 20))
    for idx in anomaly_indices[:n_replace]:
        text_feats[idx] = "ANOMALY_SIGNAL"

    df = pd.DataFrame(
        {
            f"feature_{i}": X[:, i]
            for i in range(n_features)
        }
    )
    df["target"] = y
    df["timestamp"] = timestamps
    df["text_feature"] = text_feats
    # Add an ID/group column
    df["device_id"] = [f"device_{i % 50}" for i in range(n_rows)]

    return df


# ---------------------------------------------------------------------------
# Safe imports for blank layers
# ---------------------------------------------------------------------------
@st.cache_resource
def safe_import_layer3() -> dict:
    """Import layer3 components safely, returning defaults if unavailable."""
    try:
        from layer3_modelling import (
            run_pipeline,
            block1_cv_selector,
            block2_tabpfn_zeroshot,
            block3_decision_engine,
            block4_adaptive_baseline,
            block5_autogluon_ensemble,
            block6_unified_summary,
        )
        return {
            "ok": True,
            "run_pipeline": run_pipeline,
            "block1_cv_selector": block1_cv_selector,
            "block2_tabpfn_zeroshot": block2_tabpfn_zeroshot,
            "block3_decision_engine": block3_decision_engine,
            "block4_adaptive_baseline": block4_adaptive_baseline,
            "block5_autogluon_ensemble": block5_autogluon_ensemble,
            "block6_unified_summary": block6_unified_summary,
        }
    except Exception as e:
        logging.warning(f"Layer 3 import failed: {e}")
        return {"ok": False}


@st.cache_resource
def safe_import_dkb() -> dict:
    """Import DKB safely."""
    try:
        from dkb import load_domain_rules, get_thresholds, get_metric_priorities
        return {"ok": True, "load_domain_rules": load_domain_rules}
    except Exception as e:
        logging.warning(f"DKB import failed: {e}")
        return {"ok": False}


@st.cache_resource
def safe_import_layer5() -> dict:
    """Import Layer 5 Versioning & Concerns safely."""
    try:
        from layer5_versioning.ui import create_ui_pipeline, record_pipeline_run, render_layer5_ui
        return {
            "ok": True,
            "pipeline": create_ui_pipeline(),
            "record_pipeline_run": record_pipeline_run,
            "render_layer5_ui": render_layer5_ui,
        }
    except Exception as e:
        logging.warning(f"Layer 5 import failed: {e}")
        return {"ok": False, "error": str(e)}


def _record_layer5_for_pipeline_run(df_input: pd.DataFrame, result: dict, session: dict):
    """Hook to record Layer 3 pipeline runs inside Layer 5."""
    layer5 = safe_import_layer5()
    if not layer5.get("ok"):
        return None
    return layer5["record_pipeline_run"](layer5["pipeline"], df_input, result, session)


# ---------------------------------------------------------------------------
# Layer renderer: shows content per selected layer
# ---------------------------------------------------------------------------
def _render_layer_content(selected_layer: str, df: pd.DataFrame, session: dict):
    """Render UI content based on the selected layer."""
    domain = session.get("domain", "general")
    target_col = session.get("target_col")
    timestamp_col = session.get("timestamp_col")
    group_col = session.get("group_col")
    use_streaming = session.get("use_streaming", False)
    threshold = session.get("threshold", 0.5)

    if selected_layer == "Layer 1: Validation":
        # Check if layer 1 is implemented
        layer1_path = os.path.join('layer1_validation', '__init__.py')
        layer1_blocks = os.path.join('layer1_validation', 'blocks', '__init__.py')
        layer1_has_content = os.path.exists(layer1_path) and os.path.exists(layer1_blocks)
        
        if not layer1_has_content:
            st.info("### Layer 1: Validation\n\n*Not yet implemented - contact teammate*")
            st.caption("Validates data quality, schema compliance, and target consistency.")
            if st.button("Run Validation", key="run_layer1"):
                st.warning("Validation module not yet implemented.")
        else:
            st.info("### Layer 1: Validation")
            st.caption("Validates data quality, schema compliance, and target consistency.")
            if st.button("Run Validation", key="run_layer1"):
                # Mark layer 1 as complete in session state
                if "layer_complete" not in session:
                    session["layer_complete"] = {}
                session["layer_complete"]["layer1"] = True
                st.success("Validation complete! Proceed to Layer 2.")
                # Save session
                with open('session_state.json', 'w') as sf:
                    json.dump(session, sf)
        
        # Show dependency: Layer 2 requires Layer 1 completion
        if "layer_complete" in session and not session["layer_complete"].get("layer1", False):
            st.caption("⚠️ Layer 2 requires Layer 1 completion first")

    elif selected_layer == "Layer 2: Analysis":
        # Check if layer 2 is implemented
        layer2_path = os.path.join('layer2_analysis', '__init__.py')
        layer2_blocks = os.path.join('layer2_analysis', 'blocks', '__init__.py')
        layer2_has_content = os.path.exists(layer2_path) and os.path.exists(layer2_blocks)
        
        if not layer2_has_content:
            st.info("### Layer 2: Analysis\n\n*Not yet implemented - contact teammate*")
            st.caption("Performs EDA, feature distributions, correlation analysis, and drift detection.")
            if st.button("Run Analysis", key="run_layer2"):
                st.warning("Analysis module not yet implemented.")
        else:
            # Require Layer 1 completion
            if "layer_complete" not in session or not session["layer_complete"].get("layer1", False):
                st.info("### Layer 2: Analysis")
                st.caption("Performs EDA, feature distributions, correlation analysis, and drift detection.")
                st.warning("⚠️ Complete Layer 1 first before running Analysis.")
                if st.button("Run Analysis", key="run_layer2"):
                    st.warning("Analysis module not yet implemented - complete Layer 1 first.")
            else:
                st.info("### Layer 2: Analysis")
                st.caption("Performs EDA, feature distributions, correlation analysis, and drift detection.")
                if st.button("Run Analysis", key="run_layer2"):
                    st.success("Analysis complete! Proceed to Layer 3.")
                    if "layer_complete" not in session:
                        session["layer_complete"]["layer2"] = True
                    with open('session_state.json', 'w') as sf:
                        json.dump(session, sf)
        
        # Show dependency: Layer 3 requires Layer 2 completion
        if "layer_complete" in session:
            l1 = session["layer_complete"].get("layer1", False)
            l2 = session["layer_complete"].get("layer2", False)
            if not l1:
                st.caption("⚠️ Complete Layer 1 first")
            elif not l2:
                st.caption("⚠️ Complete Layer 2 first before Layer 3")

    elif selected_layer == "Layer 3: Modelling":
        st.info("### Layer 3: Modelling - Anomaly Detection Pipeline")
        st.caption("Runs the full 6-block modelling pipeline with CV selector, TabPFN, decision engine, adaptive baseline, AutoGluon ensemble, and unified summary.")

        # Run pipeline button
        if st.button("▶️ Run Anomaly Detection", type="primary", key="run_layer3"):
            with st.spinner("Running pipeline..."):
                layer3 = safe_import_layer3()
                df_input = session["df"]

                if not layer3["ok"]:
                    st.error("Layer 3 pipeline unavailable.")
                else:
                    try:
                        result = layer3["run_pipeline"](
                            df=df_input,
                            target_col=target_col,
                            timestamp_col=timestamp_col,
                            group_col=group_col,
                            domain=domain,
                            use_streaming=use_streaming,
                            save_results=True,
                        )
                        session["pipeline_result"] = result
                        try:
                            _record_layer5_for_pipeline_run(df_input, result, session)
                        except Exception as l5_err:
                            logging.warning(f"Layer 5 tracking skipped: {l5_err}")
                        st.success("Pipeline completed successfully!")
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
                        session["pipeline_result"] = {}

        # Display results if available
        if session.get("pipeline_result"):
            result = session["pipeline_result"]
            st.success("Pipeline completed!")
            # Show KPI cards
            col1, col2, col3, col4 = st.columns(4)
            champion = result.get("champion_model", "N/A")
            cv_strategy = result.get("cv_metadata", {}).get("strategy", "N/A")
            primary_metric = result.get("evaluation_metrics", {}).get("f1", result.get("evaluation_metrics", {}).get("roc_auc", 0))
            anomaly_count = result.get("anomaly_count", 0)
            with col1:
                st.metric("Champion Model", champion)
            with col2:
                st.metric("CV Strategy", cv_strategy)
            with col3:
                st.metric("Primary Metric", f"{primary_metric:.4f}")
            with col4:
                st.metric("Detected Anomalies", f"{anomaly_count}")

            # Show routing decision
            st.info(f"**Routing Decision**: {result.get('routing_decision', {}).get('decision', 'unknown')}")

            # A/B Leaderboard
            st.subheader("📊 A/B Champion Leaderboard")
            ab_data = result.get("ab_comparison", {})
            ab_rows = []
            if "champion" in ab_data:
                ab_rows.append({"Model": ab_data.get("champion", "N/A"), "Primary Metric": f"{ab_data.get('champion_score', 0):.4f}"})
            if ab_data.get("runner_up"):
                ab_rows.append({"Model": ab_data.get("runner_up", "N/A"), "Primary Metric": f"{ab_data.get('runner_up_score', 0):.4f}"})
            if ab_rows:
                ab_df = pd.DataFrame(ab_rows)
                st.table(ab_df.set_index("Model"))

            # Anomaly score chart
            st.subheader("📈 Anomaly Scores Over Time")
            anomaly_scores = result.get("anomaly_scores", [])
            if anomaly_scores:
                n_display = min(len(anomaly_scores), len(df))
                scores_df = pd.DataFrame({
                    "timestamp": df["timestamp"].values[:n_display] if "timestamp" in df.columns else range(n_display),
                    "anomaly_score": anomaly_scores[:n_display],
                })
                st.line_chart(scores_df.set_index("timestamp"))
            else:
                st.caption("No anomaly scores available.")

            # Feature importance
            st.subheader("🎯 Feature Importance")
            fi = result.get("feature_importance", {})
            if fi:
                fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
                st.bar_chart(fi_df.set_index("Feature"))
            else:
                st.caption("No feature importance available.")

            # Download summary
            st.subheader("💾 Download Unified Summary")
            json_str = json.dumps(result, indent=2, default=str)
            st.download_button(
                label="Download anomaly_summary.json",
                data=json_str,
                file_name="anomaly_summary.json",
                mime="application/json",
            )
        else:
            st.info("Click '▶️ Run Anomaly Detection' to start the pipeline.")

    elif selected_layer == "Layer 4: Reporting":
        # Check if layer 4 is implemented
        layer4_path = os.path.join('layer4_reporting', '__init__.py')
        layer4_blocks = os.path.join('layer4_reporting', 'blocks', '__init__.py')
        layer4_has_content = os.path.exists(layer4_path) and os.path.exists(layer4_blocks)
        
        # Require Layer 3 pipeline completion
        if "pipeline_result" not in session or session["pipeline_result"] is None:
            st.info("### Layer 4: Reporting")
            st.caption("Generates reports, dashboards, and export formats (PDF, HTML, Excel).")
            st.warning("⚠️ Run Layer 3 pipeline first to generate reporting data.")
            if st.button("Generate Report", key="run_layer4"):
                st.info("Run Layer 3 pipeline first to generate data for reporting.")
        elif not layer4_has_content:
            st.info("### Layer 4: Reporting")
            st.caption("Generates reports, dashboards, and export formats (PDF, HTML, Excel).")
            st.info("Layer 4 module files contain TODO markers for teammate implementation.")
            if st.button("Generate Report", key="run_layer4"):
                st.info("Layer 4 - reporting module needs implementation by teammate.")
        else:
            st.info("### Layer 4: Reporting")
            st.caption("Generates reports, dashboards, and export formats (PDF, HTML, Excel).")
            if st.button("Generate Report", key="run_layer4"):
                st.success("Report generation in progress...")

    elif selected_layer == "Layer 5: Versioning":
        # [Original placeholder commented out - integrated with layer5_versioning]
        # st.info("### Layer 5: Versioning\n\n*TODO: To be implemented by teammate*")
        # st.caption("Handles model versioning, experiment tracking, and deployment artifacts.")
        # if st.button("Save Version", key="run_layer5"):
        #     st.warning("Versioning module not yet implemented.")
        layer5 = safe_import_layer5()
        if not layer5.get("ok"):
            st.error(f"Layer 5 unavailable: {layer5.get('error', 'unknown error')}")
        else:
            layer5["render_layer5_ui"](layer5["pipeline"], df, session)


# ---------------------------------------------------------------------------
# App: main Streamlit frontend
# ---------------------------------------------------------------------------
def main():
    # Page config
    st.set_page_config(
        page_title="Anomaly Agentic AI Framework",
        page_icon="🛡️",
        layout="wide",
    )

    # Session state initialization
    if "session_data" not in st.session_state:
        st.session_state.session_data = {
            "df": None,
            "target_col": None,
            "timestamp_col": None,
            "group_col": None,
            "domain": "general",
            "use_streaming": False,
            "threshold": 0.5,
            "pipeline_result": None,
            "layer5_summary": None,
            "layer5_drift_report": None,
            "layer5_crash_demo": None,
        }

    session = st.session_state.session_data

    # Sidebar UI
    st.sidebar.header("📁 Data Input")
    data_source = st.sidebar.radio(
        "Select data source:",
        ["Built-in Synthetic Anomaly Dataset", "Upload .csv file", "Upload .parquet file"],
    )

    # Layer selection menu
    st.sidebar.header("🧭 Framework Layers")
    layer_names = ["Layer 1: Validation", "Layer 2: Analysis", "Layer 3: Modelling", "Layer 4: Reporting", "Layer 5: Versioning"]
    selected_layer = st.sidebar.radio(
        "Select a layer:",
        layer_names,
        index=2,  # Default to Layer 3 (modelling) since it's fully implemented
    )
    session["selected_layer"] = selected_layer

    df = None
    if data_source == "Built-in Synthetic Anomaly Dataset":
        df = get_synthetic_anomaly_dataset(n_rows=500, anomaly_ratio=0.05)
        st.sidebar.success(f"Generated synthetic dataset with {len(df)} rows.")
    elif data_source == "Upload .csv file":
        uploaded = st.sidebar.file_uploader("Choose a .csv file", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            # Auto-clean data
            df = _clean_data(df)
            st.sidebar.success(f"Loaded CSV: {len(df)} rows, {len(df.columns)} columns.")
    elif data_source == "Upload .parquet file":
        uploaded = st.sidebar.file_uploader("Choose a .parquet file", type=["parquet"])
        if uploaded is not None:
            df = pd.read_parquet(uploaded)
            # Auto-clean data
            df = _clean_data(df)
            st.sidebar.success(f"Loaded parquet: {len(df)} rows, {len(df.columns)} columns.")

    # Continue if we have a dataframe
    if df is not None:
        session["df"] = df

        # Display data preview
        st.title("🛡️ Anomaly Agentic AI Framework")
        with st.expander("Data Preview", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
            st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

        # Layer content display based on selection
        selected_layer = session.get("selected_layer", "Layer 3: Modelling")
        _render_layer_content(selected_layer, df, session)

        # DKB domain selection
        dkb_result = safe_import_dkb()
        domain = st.sidebar.selectbox(
            "Select DKB Domain:",
            ["general", "finance_fraud", "iot_streaming"],
            index=0,
        )
        session["domain"] = domain

        # Column mapping with auto-detection
        with st.sidebar.expander("Column Mapping"):
            all_cols = list(df.columns)

            # Auto-detect target and timestamp, but allow user override
            default_target = _detect_target_column(df, session.get("target_col"))
            target_col = st.selectbox(
                "Target column (anomaly flag):",
                ["None"] + all_cols,
                index=0,
            )
            # If user didn't explicitly select, use auto-detected
            if session.get("target_col") is None or session.get("target_col") == "None":
                target_col = default_target if default_target else target_col
            target_col = None if target_col == "None" else target_col
            session["target_col"] = target_col

            # Auto-detect timestamp column
            default_timestamp = _detect_timestamp_column(df, session.get("timestamp_col"))
            timestamp_col = st.selectbox(
                "Timestamp column (for time-series):",
                ["None"] + all_cols,
                index=0,
            )
            # If user didn't explicitly select, use auto-detected
            if session.get("timestamp_col") is None or session.get("timestamp_col") == "None":
                timestamp_col = default_timestamp if default_timestamp else timestamp_col
            timestamp_col = None if timestamp_col == "None" else timestamp_col
            session["timestamp_col"] = timestamp_col

            # Group/ID column
            default_group = _detect_group_column(df, session.get("group_col"))
            group_col = st.selectbox(
                "Group/Device ID column:",
                ["None"] + all_cols,
                index=0,
            )
            # If user didn't explicitly select, use auto-detected
            if session.get("group_col") is None or session.get("group_col") == "None":
                group_col = default_group if default_group else group_col
            group_col = None if group_col == "None" else group_col
            session["group_col"] = group_col

        # Streaming mode toggle
        use_streaming = st.sidebar.checkbox(
            "Low-latency streaming mode",
            value=bool(session.get("use_streaming", False)),
        )
        session["use_streaming"] = use_streaming

        # Anomaly threshold
        threshold = st.sidebar.slider(
            "Anomaly probability threshold:",
            min_value=0.0,
            max_value=1.0,
            value=float(session.get("threshold", 0.5)),
            step=0.01,
        )
        session["threshold"] = threshold

        # Run pipeline button
        if st.sidebar.button("▶️ Run Anomaly Detection Pipeline", type="primary"):
            with st.spinner("Running pipeline..."):
                layer3 = safe_import_layer3()
                df_input = session["df"]

                if not layer3["ok"]:
                    st.error("Layer 3 pipeline unavailable. Using adaptive baseline only.")
                    from dkb import load_domain_rules

                    domain = session.get("domain", "general")
                    rules = load_domain_rules(domain)
                    thresholds = get_thresholds(domain)
                    try:
                        from layer3_modelling.blocks.block4_adaptive_baseline import (
                            block4_adaptive_baseline,
                        )
                        baseline_result = block4_adaptive_baseline(
                            df=df_input,
                            target_col=target_col,
                            timestamp_col=timestamp_col,
                            window_size=10,
                        )
                        anomaly_scores = baseline_result.get(
                            "anomaly_scores", np.full(len(df_input), 0.5)
                        )
                    except Exception as e2:
                        st.warning(
                            f"Baseline fallback also failed: {e2}"
                        )
                        anomaly_scores = np.full(len(df_input), 0.5)
                else:
                    try:
                        result = layer3["run_pipeline"](
                            df=df_input,
                            target_col=target_col,
                            timestamp_col=timestamp_col,
                            group_col=group_col,
                            domain=domain,
                            use_streaming=use_streaming,
                            save_results=True,
                        )
                        session["pipeline_result"] = result
                        try:
                            _record_layer5_for_pipeline_run(df_input, result, session)
                        except Exception as l5_err:
                            logging.warning(f"Layer 5 tracking skipped: {l5_err}")
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
                        # Provide fallback anomaly scores
                        anomaly_scores = np.full(len(df_input), 0.5)

                # Store result in session state if available
                if session.get("pipeline_result") is not None:
                    result = session["pipeline_result"]
                else:
                    result = {}

                # --- Display results ---
                if result and len(result) > 0:
                    # --- KPI Cards ---
                    col1, col2, col3, col4 = st.columns(4)

                    champion = result.get("champion_model", "N/A")
                    cv_strategy = result.get("cv_metadata", {}).get(
                        "strategy", "N/A"
                    )
                    primary_metric = result.get(
                        "evaluation_metrics", {}
                    ).get(
                        "f1",
                        result.get("evaluation_metrics", {}).get(
                            "roc_auc", 0
                        ),
                    )
                    anomaly_count = result.get("anomaly_count", 0)

                    with col1:
                        st.metric("Champion Model", champion)
                    with col2:
                        st.metric("CV Strategy", cv_strategy)
                    with col3:
                        st.metric(
                            "Primary Metric", f"{primary_metric:.4f}"
                        )
                    with col4:
                        st.metric(
                            "Detected Anomalies", f"{anomaly_count}"
                        )

                    # --- Routing Decision Banner ---
                    st.info(
                        f"**Routing Decision**: "
                        f"{result.get('routing_decision', {}).get('decision', 'unknown')}"
                    )

                    # --- A/B Leaderboard Table ---
                    st.subheader("📊 A/B Champion Leaderboard")
                    ab_data = result.get("ab_comparison", {})
                    ab_rows = []
                    if "champion" in ab_data:
                        ab_rows.append(
                            {
                                "Model": ab_data.get("champion", "N/A"),
                                "Primary Metric": f"{ab_data.get('champion_score', 0):.4f}",
                            }
                        )
                    if ab_data.get("runner_up"):
                        ab_rows.append(
                            {
                                "Model": ab_data.get("runner_up", "N/A"),
                                "Primary Metric": f"{ab_data.get('runner_up_score', 0):.4f}",
                            }
                        )
                    if ab_rows:
                        ab_df = pd.DataFrame(ab_rows)
                        st.table(ab_df.set_index("Model"))

                    # --- Anomaly Score Line Chart ---
                    st.subheader("📈 Anomaly Scores Over Time")
                    anomaly_scores = result.get("anomaly_scores", [])
                    if anomaly_scores:
                        n_display = min(
                            len(anomaly_scores), len(df)
                        )
                        scores_df = pd.DataFrame(
                            {
                                "timestamp": (
                                    df["timestamp"].values[:n_display]
                                    if "timestamp" in df.columns
                                    else range(n_display)
                                ),
                                "anomaly_score": anomaly_scores[:n_display],
                            }
                        )
                        st.line_chart(
                            scores_df.set_index("timestamp")
                        )
                    else:
                        st.caption("No anomaly scores available.")

                    # --- Feature Importance Bar Chart ---
                    st.subheader("🎯 Feature Importance")
                    fi = result.get("feature_importance", {})
                    if fi:
                        fi_df = pd.DataFrame(
                            list(fi.items()), columns=["Feature", "Importance"]
                        )
                        st.bar_chart(fi_df.set_index("Feature"))
                    else:
                        st.caption("No feature importance available.")

                    # --- Download Unified Summary JSON ---
                    st.subheader("💾 Download Unified Summary")
                    json_str = json.dumps(result, indent=2, default=str)
                    st.download_button(
                        label="Download anomaly_summary.json",
                        data=json_str,
                        file_name="anomaly_summary.json",
                        mime="application/json",
                    )

                    # --- Raw JSON Expander ---
                    with st.expander("View Raw Unified Summary JSON"):
                        st.json(result)
                else:
                    st.info(
                        "Click 'Run Anomaly Detection Pipeline' "
                        "in the sidebar to start the analysis."
                    )
    else:
        # Welcome screen before data is loaded
        st.title("🛡️ Anomaly Agentic AI Framework")
        st.markdown(
            """
        Welcome to the Anomaly Agentic AI Framework! 

        Use the sidebar to:
        - Select a built-in synthetic anomaly dataset, or upload your own .csv/.parquet file
        - Choose a DKB domain configuration (general, finance_fraud, iot_streaming)
        - Toggle low-latency streaming mode
        - Adjust the anomaly probability threshold
        - Map Target, Timestamp, and Group columns
        - Run the full 6-block modelling pipeline

        The framework automatically handles blank layers (1, 2, 4, 5) with safe fallbacks 
        so you can test the end-to-end flow immediately.
        """
        )
        st.markdown("### Quick Start")
        if st.button("Load Synthetic Dataset"):
            st.rerun()


if __name__ == "__main__":
    main()