"""Layer 5: Versioning and Concerns Pipeline Orchestrator.

Integrates:
1. AI Flow Tracking (ExperimentTracker / MLflow)
2. Check Points (CheckpointManager / Parquet + joblib + JSON manifest)
3. Drift Detection (DriftDetector / Evidently AI + KS, Chi-Square, PSI)
4. Structured Logging (JSON logs, context injection, @timer, error capture)
5. Feature Registry (FeatureRegistryClient / Parquet + YAML/JSON catalog)
6. Local Security (PII masking, read-only permissions, MD5 integrity checks)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from .blocks.checkpoint_manager import CheckpointManager
from .blocks.drift_detector import DriftDetector
from .blocks.feature_registry import FeatureRegistryClient
from .blocks.mlflow_tracker import ExperimentTracker
from .blocks.security import (
    compute_md5_dataframe,
    compute_md5_file,
    mask_dataframe_pii,
    verify_dataframe_integrity,
    verify_file_integrity,
)
from .blocks.structured_logger import (
    agent_context,
    configure_logger,
    timed_block,
)


class Layer5Pipeline:
    """Unified operational & versioning orchestrator for Layer 5."""

    def __init__(
        self,
        workspace_dir: str | os.PathLike[str] = "layer5_artifacts",
        experiment_name: str = "PredictiveAnalysisFramework",
        tracking_uri: str | os.PathLike[str] | None = None,
        catalog_format: str = "yaml",
        lock_readonly: bool = True,
        console_logging: bool = False,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.lock_readonly = lock_readonly

        self.logger: logging.Logger = configure_logger(
            name=f"layer5.{experiment_name}",
            log_file=self.workspace_dir / "logs" / "layer5.jsonl",
            console=console_logging,
        )
        self.tracker = ExperimentTracker(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            storage_dir=self.workspace_dir / "mlflow_store",
        )
        self.checkpoints = CheckpointManager(
            checkpoint_dir=self.workspace_dir / "checkpoints",
            lock_readonly=lock_readonly,
        )
        self.registry = FeatureRegistryClient(
            registry_dir=self.workspace_dir / "feature_registry",
            catalog_format=catalog_format,
            lock_readonly=lock_readonly,
        )
        self.drift_detector = DriftDetector(logger=self.logger)

    def ingest_dataset(
        self,
        df: pd.DataFrame | None = None,
        file_path: str | os.PathLike[str] | None = None,
        dataset_name: str = "uploaded_dataset",
        expected_md5: str | None = None,
        pii_columns: Iterable[str] | None = None,
        mlflow_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify MD5 integrity, mask PII for safe logging, and record lineage."""
        with agent_context(agent_id="layer5_security", stage="dataset_ingestion"):
            with timed_block("ingest_dataset", logger=self.logger):
                if df is None and file_path is None:
                    raise ValueError("Provide either df or file_path.")

                file_md5: str | None = None
                if file_path is not None:
                    path = Path(file_path)
                    if expected_md5 is not None:
                        verify_file_integrity(path, expected_md5, raise_on_mismatch=True)
                    file_md5 = compute_md5_file(path)
                    if df is None:
                        if path.suffix.lower() == ".parquet":
                            df = pd.read_parquet(path)
                        else:
                            df = pd.read_csv(path)

                assert df is not None
                df_md5 = compute_md5_dataframe(df)
                if file_path is None and expected_md5 is not None:
                    verify_dataframe_integrity(df, expected_md5, raise_on_mismatch=True)

                masked_df, masked_cols = mask_dataframe_pii(df, pii_columns=pii_columns)
                effective_md5 = file_md5 or df_md5

                self.logger.info(
                    "Dataset '%s' ingested (shape=%s, md5=%s, masked_cols=%s)",
                    dataset_name,
                    df.shape,
                    effective_md5,
                    masked_cols,
                )

                target_run_id = mlflow_run_id or self.tracker.active_run_id
                if target_run_id:
                    self.tracker.log_dataset_metadata(
                        dataset_name=dataset_name,
                        md5_hash=effective_md5,
                        shape=df.shape,
                        extra={"masked_pii_columns": masked_cols},
                        run_id=target_run_id,
                    )

                return {
                    "dataset_name": dataset_name,
                    "dataframe": df,
                    "masked_preview_df": masked_df,
                    "masked_columns": masked_cols,
                    "md5": effective_md5,
                    "dataframe_md5": df_md5,
                    "file_md5": file_md5,
                }

    def run_resumable_pipeline(
        self,
        run_id: str,
        stages: Iterable[
            tuple[
                str,
                Callable[
                    [pd.DataFrame | None, dict[str, Any]],
                    tuple[pd.DataFrame | None, dict[str, Any]],
                ],
            ]
        ],
        initial_df: pd.DataFrame | None = None,
        initial_state: dict[str, Any] | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run pipeline stages with checkpoint recovery, structured logging, and timing."""
        wrapped_stages = []
        for stage_name, fn in stages:

            def _make_wrapped(name: str, inner_fn: Any) -> Any:
                def _wrapped(df: pd.DataFrame | None, state: dict[str, Any]) -> Any:
                    with agent_context(agent_id=f"stage_{name}", run_id=run_id, stage=name):
                        with timed_block(f"stage:{name}", logger=self.logger):
                            return inner_fn(df, state)

                return _wrapped

            wrapped_stages.append((stage_name, _make_wrapped(stage_name, fn)))

        with agent_context(agent_id="layer5_orchestrator", run_id=run_id):
            return self.checkpoints.run_resumable(
                run_id=run_id,
                steps=wrapped_stages,
                initial_df=initial_df,
                initial_state=initial_state,
                resume=resume,
            )

    def register_engineered_features(
        self,
        df: pd.DataFrame,
        definitions: dict[str, str],
        dependencies_map: dict[str, list[str]] | None = None,
        id_column: str | None = None,
        nan_strategy: str | dict[str, Any] | None = None,
        scaling: str | dict[str, Any] | None = None,
        mlflow_run_id: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Register engineered features to the Feature Registry and log catalog metadata."""
        with agent_context(agent_id="feature_registry", stage="feature_registration"):
            with timed_block("register_engineered_features", logger=self.logger):
                metas = self.registry.register_dataframe_features(
                    df=df,
                    definitions=definitions,
                    dependencies_map=dependencies_map,
                    id_column=id_column,
                    nan_strategy=nan_strategy,
                    scaling=scaling,
                )
                target_run_id = mlflow_run_id or self.tracker.active_run_id
                if target_run_id:
                    self.tracker.log_dict(
                        metas,
                        "registered_features.json",
                        artifact_path="feature_registry",
                        run_id=target_run_id,
                    )
                return metas

    def fit_and_log_drift_baseline(
        self,
        reference_df: pd.DataFrame,
        features: list[str] | None = None,
        domain_thresholds: dict[str, dict[str, float]] | None = None,
        mlflow_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate drift baseline, lock locally, and store as MLflow artifact."""
        with agent_context(agent_id="drift_detector", stage="baseline_fit"):
            with timed_block("fit_drift_baseline", logger=self.logger):
                baseline_path = self.workspace_dir / "baselines" / "baseline.json"
                target_run_id = mlflow_run_id or self.tracker.active_run_id
                baseline = self.drift_detector.fit_baseline(
                    reference_df=reference_df,
                    features=features,
                    domain_thresholds=domain_thresholds,
                    save_path=baseline_path,
                    tracker=self.tracker if target_run_id else None,
                    lock_readonly=self.lock_readonly,
                )
                return baseline

    def monitor_drift(
        self,
        current_df: pd.DataFrame,
        reference_df: pd.DataFrame | None = None,
        baseline: dict[str, Any] | None = None,
        mlflow_run_id: str | None = None,
        html_report_path: str | os.PathLike[str] | None = None,
        thresholds: dict[str, dict[str, float]] | None = None,
        webhook_url: str | None = None,
        alert_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Evaluate inference data drift against reference data or MLflow baseline."""
        with agent_context(agent_id="drift_detector", stage="inference_monitoring"):
            with timed_block("monitor_drift", logger=self.logger):
                target_run_id = mlflow_run_id or self.tracker.active_run_id
                if baseline is None and reference_df is None and target_run_id:
                    baseline = self.drift_detector.load_baseline(
                        run_id=target_run_id,
                        tracker=self.tracker,
                    )

                report = self.drift_detector.detect_drift(
                    current_df=current_df,
                    reference_df=reference_df,
                    baseline=baseline,
                    thresholds=thresholds,
                    html_report_path=html_report_path,
                    webhook_url=webhook_url,
                    alert_callback=alert_callback,
                )
                if target_run_id:
                    self.tracker.log_metrics(
                        {
                            "drift.detected": float(report["overall_drift_detected"]),
                            "drift.drifted_feature_count": float(report["drifted_feature_count"]),
                        },
                        run_id=target_run_id,
                    )
                    self.tracker.log_dict(
                        report,
                        "drift_report.json",
                        artifact_path="drift_reports",
                        run_id=target_run_id,
                    )
                return report


VersioningAndConcernsPipeline = Layer5Pipeline
