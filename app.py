"""Streamlit Frontend for Anomaly Agentic AI Framework.

Features:
- Built-in synthetic anomaly demo dataset or upload .csv/.parquet
- DKB domain selection (general, finance_fraud, iot_streaming)
- Low-latency streaming mode toggle
- Anomaly probability threshold adjuster
- Column mapping for Target, Timestamp, Group
- End-to-end pipeline with safe fallback checks for blank layers
"""

from __future__ import annotations

import io
import json
import logging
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
        }

    session = st.session_state.session_data

    # Sidebar UI
    st.sidebar.header("📁 Data Input")
    data_source = st.sidebar.radio(
        "Select data source:",
        ["Built-in Synthetic Anomaly Dataset", "Upload .csv file", "Upload .parquet file"],
    )

    df = None
    if data_source == "Built-in Synthetic Anomaly Dataset":
        df = get_synthetic_anomaly_dataset(n_rows=500, anomaly_ratio=0.05)
        st.sidebar.success(f"Generated synthetic dataset with {len(df)} rows.")
    elif data_source == "Upload .csv file":
        uploaded = st.sidebar.file_uploader("Choose a .csv file", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.sidebar.success(f"Loaded CSV: {len(df)} rows, {len(df.columns)} columns.")
    elif data_source == "Upload .parquet file":
        uploaded = st.sidebar.file_uploader("Choose a .parquet file", type=["parquet"])
        if uploaded is not None:
            df = pd.read_parquet(uploaded)
            st.sidebar.success(f"Loaded parquet: {len(df)} rows, {len(df.columns)} columns.")

    # Continue if we have a dataframe
    if df is not None:
        session["df"] = df

        # Display data preview
        st.title("🛡️ Anomaly Agentic AI Framework")
        with st.expander("Data Preview", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
            st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

        # DKB domain selection
        dkb_result = safe_import_dkb()
        domain = st.sidebar.selectbox(
            "Select DKB Domain:",
            ["general", "finance_fraud", "iot_streaming"],
            index=[
                "general", "finance_fraud", "iot_streaming"
            ].index(session.get("domain", "general")),
        )
        session["domain"] = domain

        # Column mapping
        with st.sidebar.expander("Column Mapping"):
            all_cols = list(df.columns)
            target_col = st.selectbox(
                "Target column (anomaly flag):",
                ["None"] + all_cols,
                index=[
                    0
                    if session.get("target_col", "None") not in ["None"] + all_cols
                    else ["None"] + all_cols
                    .index(session["target_col"])
                    if session.get("target_col", "None") in ["None"] + all_cols
                    else 0
                ],
            )
            target_col = None if target_col == "None" else target_col

            timestamp_col = st.selectbox(
                "Timestamp column (for time-series):",
                ["None"] + all_cols,
                index=[
                    0
                    if session.get("timestamp_col", "None") not in ["None"] + all_cols
                    else ["None"] + all_cols
                    .index(session["timestamp_col"])
                    if session.get("timestamp_col", "None") in ["None"] + all_cols
                    else 0
                ],
            )
            timestamp_col = None if timestamp_col == "None" else timestamp_col

            group_col = st.selectbox(
                "Group/Device ID column:",
                ["None"] + all_cols,
                index=[
                    0
                    if session.get("group_col", "None") not in ["None"] + all_cols
                    else ["None"] + all_cols
                    .index(session["group_col"])
                    if session.get("group_col", "None") in ["None"] + all_cols
                    else 0
                ],
            )
            group_col = None if group_col == "None" else group_col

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
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")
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
            st.experimental_rerun()


if __name__ == "__main__":
    main()