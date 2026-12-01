"""Streamlit UI integration helpers for Layer 5 (Versioning & Concerns)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from .blocks.feature_registry import _safe_eval_expression
from .blocks.security import is_readonly
from .pipeline import Layer5Pipeline


def create_ui_pipeline() -> Layer5Pipeline:
    """Create the Layer 5 pipeline bound to layer5_versioning/ui_artifacts."""
    workspace = Path(__file__).resolve().parent / "ui_artifacts"
    return Layer5Pipeline(
        workspace_dir=workspace,
        experiment_name="Anomaly_Framework_UI",
        lock_readonly=True,
        console_logging=False,
    )


def record_pipeline_run(
    pipe: Layer5Pipeline,
    df_input: pd.DataFrame,
    result: dict[str, Any],
    session: dict[str, Any],
) -> dict[str, Any]:
    """Track a Layer 3 pipeline run automatically in Layer 5 (MLflow, checkpoints, drift baseline)."""
    numeric_cols = [
        c
        for c in df_input.select_dtypes(include=[np.number]).columns
        if c != session.get("target_col")
    ]
    run_tag = f"l3_{session.get('domain', 'general')}"

    with pipe.tracker.run(run_name=run_tag) as ml_run_id:
        ingested = pipe.ingest_dataset(
            df=df_input,
            dataset_name=f"ui_dataset_{session.get('domain', 'general')}",
            mlflow_run_id=ml_run_id,
        )
        pipe.tracker.log_params(
            {
                "domain": session.get("domain", "general"),
                "target_col": session.get("target_col"),
                "timestamp_col": session.get("timestamp_col"),
                "group_col": session.get("group_col"),
                "use_streaming": session.get("use_streaming", False),
                "threshold": session.get("threshold", 0.5),
                "champion_model": result.get("champion_model", "N/A"),
                "cv_strategy": result.get("cv_metadata", {}).get("strategy", "N/A"),
            },
            run_id=ml_run_id,
        )
        eval_metrics = result.get("evaluation_metrics", {})
        numeric_metrics = {
            f"eval.{k}": float(v)
            for k, v in eval_metrics.items()
            if isinstance(v, (int, float))
        }
        if "anomaly_count" in result:
            numeric_metrics["anomaly_count"] = float(result["anomaly_count"])
        if numeric_metrics:
            pipe.tracker.log_metrics(numeric_metrics, run_id=ml_run_id)

        pipe.tracker.log_dict(
            result,
            "anomaly_summary.json",
            artifact_path="reports",
            run_id=ml_run_id,
        )

        ckpt_entry = pipe.checkpoints.save_checkpoint(
            run_id="ui_latest_run",
            stage_name="layer3_modelling",
            dataframe=df_input,
            state={
                "champion_model": result.get("champion_model"),
                "evaluation_metrics": eval_metrics,
                "mlflow_run_id": ml_run_id,
            },
        )

        baseline_cols = numeric_cols[:6] if numeric_cols else list(df_input.columns[:4])
        if baseline_cols:
            pipe.fit_and_log_drift_baseline(
                reference_df=df_input[baseline_cols],
                mlflow_run_id=ml_run_id,
            )

    summary = {
        "mlflow_run_id": ml_run_id,
        "dataset_md5": ingested["md5"],
        "masked_columns": ingested["masked_columns"],
        "masked_preview_df": ingested["masked_preview_df"],
        "checkpoint_entry": ckpt_entry,
        "baseline_cols": baseline_cols,
        "tracking_uri": pipe.tracker.tracking_uri,
    }
    session["layer5_summary"] = summary
    return summary


def render_layer5_ui(
    pipe: Layer5Pipeline,
    df: pd.DataFrame,
    session: dict[str, Any],
) -> None:
    """Render interactive Layer 5: Versioning & Concerns UI inside Streamlit."""
    st.info("### Layer 5: Versioning & Concerns (MLOps, Checkpoints, Drift, Logging, Feature Registry)")
    st.caption(
        "Tracks experiments with MLflow (SQLite), saves atomic Parquet/joblib checkpoints, "
        "monitors data drift (Evidently AI + KS/Chi2/PSI), emits structured JSON logs, "
        "manages engineered features, and enforces PII masking, MD5 hashing & read-only locks."
    )

    l5_summary = session.get("layer5_summary") or {}
    drift_res = session.get("layer5_drift_report") or {}
    registered_feats = pipe.registry.list_features()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        rid = l5_summary.get("mlflow_run_id")
        st.metric("MLflow Run ID", (rid[:10] + "...") if rid else "Not run yet")
    with k2:
        md5_val = l5_summary.get("dataset_md5")
        st.metric("Dataset MD5", (md5_val[:12] + "...") if md5_val else "Pending")
    with k3:
        st.metric("Registered Features", str(len(registered_feats)))
    with k4:
        if drift_res:
            st.metric("Drift Status", "DRIFT DETECTED" if drift_res.get("overall_drift_detected") else "No Drift")
        else:
            st.metric("Drift Status", "Not checked")

    tab_run, tab_ckpt, tab_drift, tab_feat, tab_logs = st.tabs(
        [
            "🚀 Run & Security",
            "💾 Checkpoints (Resume)",
            "📈 Drift Detection",
            "🧬 Feature Registry",
            "📜 JSON Logs & MLflow",
        ]
    )

    with tab_run:
        st.subheader("End-to-End Layer 5 Versioning & Local Security")
        if st.button("▶️ Run Layer 5 Versioning & Concerns", type="primary", key="run_layer5_full"):
            with st.spinner("Running Layer 5 (MD5, PII Masking, Checkpoints, Feature Registry, MLflow, Baseline)..."):
                numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
                feature_cols = [c for c in numeric_cols if c != session.get("target_col")]

                with pipe.tracker.run(run_name=f"layer5_ui_{session.get('domain', 'general')}") as ml_run_id:
                    ingested = pipe.ingest_dataset(
                        df=df,
                        dataset_name=f"ui_dataset_{session.get('domain', 'general')}",
                        mlflow_run_id=ml_run_id,
                    )

                    def _stage_validate(cur_df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
                        out = cur_df.copy()
                        state["rows"] = int(len(out))
                        state["validated"] = True
                        return out, state

                    def _stage_features(cur_df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
                        out = cur_df.copy()
                        if len(feature_cols) >= 2:
                            c0, c1 = feature_cols[0], feature_cols[1]
                            out["l5_interaction_ratio"] = out[c0] / (out[c1].abs() + 1.0)
                            state["engineered_feature"] = "l5_interaction_ratio"
                        return out, state

                    ckpt_res = pipe.run_resumable_pipeline(
                        run_id="ui_latest_run",
                        stages=[
                            ("data_validation", _stage_validate),
                            ("feature_engineering", _stage_features),
                        ],
                        initial_df=ingested["dataframe"],
                        resume=False,
                    )

                    feat_df = ckpt_res["dataframe"]
                    if len(feature_cols) >= 2 and "l5_interaction_ratio" in feat_df.columns:
                        c0, c1 = feature_cols[0], feature_cols[1]
                        q0 = f"`{c0}`" if not str(c0).isidentifier() else str(c0)
                        q1 = f"`{c1}`" if not str(c1).isidentifier() else str(c1)
                        pipe.register_engineered_features(
                            df=feat_df,
                            definitions={"l5_interaction_ratio": f"{q0} / (abs({q1}) + 1.0)"},
                            dependencies_map={"l5_interaction_ratio": [c0, c1]},
                            nan_strategy="mean",
                            scaling="standard",
                            mlflow_run_id=ml_run_id,
                        )

                    baseline_cols = feature_cols[:6] if feature_cols else list(df.columns[:4])
                    pipe.fit_and_log_drift_baseline(
                        reference_df=df[baseline_cols],
                        mlflow_run_id=ml_run_id,
                    )

                    pipe.tracker.log_params(
                        {
                            "domain": session.get("domain", "general"),
                            "rows": len(df),
                            "cols": len(df.columns),
                        },
                        run_id=ml_run_id,
                    )
                    if session.get("pipeline_result"):
                        l3_res = session["pipeline_result"]
                        pipe.tracker.log_metrics(
                            {
                                k: float(v)
                                for k, v in l3_res.get("evaluation_metrics", {}).items()
                                if isinstance(v, (int, float))
                            },
                            run_id=ml_run_id,
                        )
                        pipe.tracker.log_dict(
                            l3_res,
                            "layer3_summary.json",
                            artifact_path="reports",
                            run_id=ml_run_id,
                        )

                    manifest = pipe.checkpoints.get_manifest("ui_latest_run")
                    session["layer5_summary"] = {
                        "mlflow_run_id": ml_run_id,
                        "dataset_md5": ingested["md5"],
                        "masked_columns": ingested["masked_columns"],
                        "masked_preview_df": ingested["masked_preview_df"],
                        "checkpoint_entry": manifest["stages"].get("feature_engineering"),
                        "baseline_cols": baseline_cols,
                        "tracking_uri": pipe.tracker.tracking_uri,
                    }
                st.success(f"Layer 5 completed! MLflow Run ID: `{ml_run_id}`")
                st.rerun()

        if l5_summary:
            st.markdown(f"**Dataset MD5 Integrity Hash:** `{l5_summary.get('dataset_md5')}`")
            masked_cols = l5_summary.get("masked_columns", [])
            st.markdown(
                f"**Detected & Masked PII Columns:** "
                f"`{masked_cols if masked_cols else 'None detected in current dataset'}`"
            )
            if l5_summary.get("masked_preview_df") is not None:
                st.dataframe(l5_summary["masked_preview_df"].head(5), width="stretch")

    with tab_ckpt:
        st.subheader("Atomic Checkpoints & Crash-Resume Recovery")
        if st.button("⚡ Simulate Stage Crash & Resume Recovery", key="btn_l5_crash_resume"):
            pipe.checkpoints.clear_checkpoints("ui_crash_demo")
            call_log = {"stage1": 0, "stage2": 0}
            should_fail = {"flag": True}

            def _s1(cur_df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
                call_log["stage1"] += 1
                state["stage1_done"] = True
                return cur_df.copy(), state

            def _s2(cur_df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
                call_log["stage2"] += 1
                if should_fail["flag"]:
                    should_fail["flag"] = False
                    raise RuntimeError("Simulated OOM crash during Stage 2!")
                state["stage2_done"] = True
                return cur_df.copy(), state

            steps = [("validation_node", _s1), ("eda_node", _s2)]
            crash_msg = ""
            try:
                pipe.run_resumable_pipeline("ui_crash_demo", steps, initial_df=df.head(50), resume=False)
            except RuntimeError as exc:
                crash_msg = str(exc)

            resumed = pipe.run_resumable_pipeline("ui_crash_demo", steps, resume=True)
            session["layer5_crash_demo"] = {
                "crash_msg": crash_msg,
                "call_log": call_log,
                "skipped_stages": resumed["skipped_stages"],
                "executed_stages": resumed["executed_stages"],
                "manifest": pipe.checkpoints.get_manifest("ui_crash_demo"),
            }

        if session.get("layer5_crash_demo"):
            cd = session["layer5_crash_demo"]
            st.warning(f"Simulated Failure Caught: `{cd['crash_msg']}`")
            st.success(
                f"Resumed cleanly! Skipped already-checkpointed stages: `{cd['skipped_stages']}` | "
                f"Executed on resume: `{cd['executed_stages']}` | Function call counts: `{cd['call_log']}`"
            )
            st.json(cd["manifest"])

        manifest_latest = pipe.checkpoints.get_manifest("ui_latest_run")
        if manifest_latest.get("completed_stages"):
            st.markdown("**Latest Pipeline Checkpoint Manifest (`ui_latest_run`):**")
            latest_stage = manifest_latest.get("latest_stage")
            pq_path = manifest_latest["stages"].get(latest_stage, {}).get("dataframe_path")
            if pq_path and Path(pq_path).exists():
                st.caption(f"Checkpoint Parquet `{pq_path}` — OS Read-Only Locked: `{is_readonly(pq_path)}`")
            st.json(manifest_latest)
        else:
            st.info("Run Layer 3 or Layer 5 to populate pipeline checkpoints.")

    with tab_drift:
        st.subheader("Data Drift Detection (Evidently AI + KS / Chi-Square / PSI)")
        drift_mode = st.radio(
            "Comparison Mode:",
            ["Simulate Shifted Inference Batch", "Compare Split (First 70% vs Last 30%)"],
            horizontal=True,
            key="l5_drift_mode",
        )
        shift_factor = st.slider(
            "Numerical Shift Offset (std multiples for simulation):",
            min_value=0.0,
            max_value=5.0,
            value=2.5,
            step=0.5,
            key="l5_drift_shift",
        )
        if st.button("🔍 Run Drift Detection", key="btn_l5_drift"):
            with st.spinner("Running Evidently AI & statistical tests (KS, Chi-Square, PSI)..."):
                # Clean data: replace inf with NaN, then fill NaN with column median
                clean_df = df.copy()
                for col in clean_df.select_dtypes(include=[np.number]).columns:
                    clean_df[col] = clean_df[col].replace([np.inf, -np.inf], np.nan)
                    if clean_df[col].isna().any():
                        clean_df[col] = clean_df[col].fillna(clean_df[col].median())

                eval_cols = [
                    c
                    for c in clean_df.select_dtypes(include=[np.number]).columns
                    if c != session.get("target_col")
                    and clean_df[c].notna().all()
                    and np.isfinite(clean_df[c]).all()
                ][:6]

                if not eval_cols:
                    st.warning("No valid numeric columns found for drift detection after cleaning.")
                    return

                if drift_mode == "Simulate Shifted Inference Batch":
                    ref_df = clean_df[eval_cols].copy()
                    cur_df = clean_df[eval_cols].copy()
                    for col in cur_df.select_dtypes(include=[np.number]).columns:
                        std_val = float(cur_df[col].std() or 1.0)
                        if std_val > 0:
                            cur_df[col] = cur_df[col] + shift_factor * std_val
                else:
                    split_idx = max(1, int(len(clean_df) * 0.7))
                    ref_df = clean_df[eval_cols].iloc[:split_idx].copy()
                    cur_df = clean_df[eval_cols].iloc[split_idx:].copy()

                html_path = pipe.workspace_dir / "drift_reports" / "evidently_ui_report.html"
                report = pipe.drift_detector.detect_drift(
                    current_df=cur_df,
                    reference_df=ref_df,
                    html_report_path=html_path,
                )
                session["layer5_drift_report"] = report
                st.rerun()

        if session.get("layer5_drift_report"):
            rep = session["layer5_drift_report"]
            if rep["overall_drift_detected"]:
                st.error(f"Drift detected in {rep['drifted_feature_count']} feature(s): {rep['drifted_features']}")
            else:
                st.success("No statistically significant drift detected.")

            rows = []
            for feat, info in rep.get("feature_results", {}).items():
                rows.append(
                    {
                        "Feature": feat,
                        "Type": info.get("type"),
                        "Test": info.get("test"),
                        "Statistic": round(info["statistic"], 4) if info.get("statistic") is not None else None,
                        "p-value": round(info["p_value"], 6) if info.get("p_value") is not None else None,
                        "PSI": round(info["psi"], 4),
                        "Drifted": info.get("drifted"),
                    }
                )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch")

            html_path = rep.get("html_report_path")
            if html_path and Path(html_path).exists():
                html_str = Path(html_path).read_text(encoding="utf-8")
                st.download_button(
                    "💾 Download Evidently HTML Report",
                    data=html_str,
                    file_name="evidently_drift_report.html",
                    mime="text/html",
                )
                with st.expander("Interactive Evidently AI Drift Report", expanded=False):
                    components.html(html_str, height=650, scrolling=True)

    with tab_feat:
        st.subheader("Feature Registry (Parquet + YAML Catalog)")
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != session.get("target_col")]
        default_expr = f"{numeric_cols[0]} * 2 + 1" if numeric_cols else "1"
        c_name, c_expr = st.columns(2)
        with c_name:
            feat_name_input = st.text_input("Feature Name:", value="custom_scaled_feature", key="l5_feat_name")
        with c_expr:
            feat_expr_input = st.text_input("Formula Expression:", value=default_expr, key="l5_feat_expr")

        if st.button("➕ Register Feature & Test Serving Replay", key="btn_l5_register_feat"):
            try:
                computed_series = _safe_eval_expression(df, feat_expr_input)
                computed_series.name = feat_name_input
                meta = pipe.registry.register_feature(
                    name=feat_name_input,
                    data=computed_series,
                    definition=feat_expr_input,
                    nan_strategy="mean",
                    scaling="standard",
                )
                st.success(f"Registered `{feat_name_input}` ({meta['version']})!")
            except Exception as exc:
                st.error(f"Feature registration failed: {exc}")

        current_feats = pipe.registry.list_features()
        if current_feats:
            st.dataframe(pd.DataFrame(current_feats), width="stretch")
            feat_names = [f["name"] for f in current_feats]
            try:
                served_sample = pipe.registry.apply_transformations(df.head(5), feat_names)
                st.markdown("**Serving-Time Transformation Replay (`apply_transformations` on first 5 rows):**")
                st.dataframe(served_sample, width="stretch")
            except Exception as exc:
                st.caption(f"Serving replay preview skipped for incompatible columns: {exc}")
        else:
            st.info("No features registered yet. Run Layer 5 or register a custom formula above.")

    with tab_logs:
        st.subheader("MLflow Experiment Runs & Structured JSON Logs")
        st.code(f"mlflow ui --backend-store-uri {pipe.tracker.tracking_uri}", language="powershell")

        runs = pipe.tracker.search_runs(max_results=10)
        if runs:
            run_rows = []
            for r in runs:
                run_rows.append(
                    {
                        "Run ID": r.info.run_id,
                        "Run Name": r.info.run_name,
                        "Status": r.info.status,
                        "Dataset MD5": r.data.params.get("dataset.md5", "-"),
                        "Metrics": json.dumps(r.data.metrics),
                    }
                )
            st.dataframe(pd.DataFrame(run_rows), width="stretch")
        else:
            st.info("No MLflow runs logged yet.")

        log_file = pipe.workspace_dir / "logs" / "layer5.jsonl"
        if log_file.exists():
            lines = log_file.read_text(encoding="utf-8").splitlines()[-15:]
            parsed_logs = [json.loads(line) for line in reversed(lines) if line.strip()]
            st.markdown("**Latest Structured JSON Logs (`layer5.jsonl`):**")
            st.dataframe(pd.DataFrame(parsed_logs), width="stretch")