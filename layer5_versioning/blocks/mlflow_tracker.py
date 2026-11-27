"""Layer 5: AI Flow Tracking (Experiment Versioning).

Provides an ``ExperimentTracker`` wrapper around MLflow backed by SQLite
(or PostgreSQL/remote URI) for metadata storage and the local filesystem for
artifacts. Tracks dataset MD5 hashes, YAML/agentic configs, CV fold metrics
and variance, resource utilization, models, reports, and SHAP plots.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import yaml

from .security import lock_file_readonly, mask_pii_value


def _to_tracking_uri(tracking_uri: str | os.PathLike[str] | None, base_dir: Path) -> str:
    if tracking_uri is None:
        db_path = (base_dir / "mlflow.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"
    uri_str = str(tracking_uri)
    if "://" in uri_str:
        return uri_str
    return f"sqlite:///{Path(uri_str).resolve().as_posix()}"


def _to_artifact_uri(artifact_location: str | os.PathLike[str] | None, base_dir: Path) -> str:
    if artifact_location is None:
        art_path = (base_dir / "mlruns_artifacts").resolve()
        art_path.mkdir(parents=True, exist_ok=True)
        return art_path.as_uri()
    art_str = str(artifact_location)
    if "://" in art_str:
        return art_str
    art_path = Path(art_str).resolve()
    art_path.mkdir(parents=True, exist_ok=True)
    return art_path.as_uri()


def _flatten_dict(data: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested configuration dicts for MLflow parameter logging."""
    items: dict[str, Any] = {}
    for k, v in data.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


class ExperimentTracker:
    """Wrapper around MLflow Tracking API for immutable experiment versioning."""

    def __init__(
        self,
        experiment_name: str = "PredictiveAnalysisFramework",
        tracking_uri: str | os.PathLike[str] | None = None,
        artifact_location: str | os.PathLike[str] | None = None,
        storage_dir: str | os.PathLike[str] = "mlflow_store",
        mask_pii: bool = True,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = _to_tracking_uri(tracking_uri, self.storage_dir)
        self.artifact_location = _to_artifact_uri(artifact_location, self.storage_dir)
        self.experiment_name = experiment_name
        self.mask_pii = mask_pii

        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        self.experiment_id = self._ensure_experiment()
        self.active_run_id: str | None = None
        self.last_run_id: str | None = None

    def _ensure_experiment(self) -> str:
        exp = self.client.get_experiment_by_name(self.experiment_name)
        if exp is None:
            return self.client.create_experiment(
                name=self.experiment_name,
                artifact_location=self.artifact_location,
            )
        if exp.lifecycle_stage == "deleted":
            self.client.restore_experiment(exp.experiment_id)
        return exp.experiment_id

    def start_run(
        self,
        run_name: str | None = None,
        tags: dict[str, Any] | None = None,
        nested: bool = False,
    ) -> str:
        """Instantiate an MLflow run via MlflowClient and return its run_id."""
        if self.active_run_id is not None and not nested:
            self.end_run(status="FINISHED")

        clean_tags = mask_pii_value(tags) if (tags and self.mask_pii) else dict(tags or {})
        formatted_tags = {str(k): str(v) for k, v in clean_tags.items()}
        if nested and self.active_run_id is not None:
            formatted_tags["mlflow.parentRunId"] = self.active_run_id
        if run_name:
            formatted_tags["mlflow.runName"] = run_name

        run = self.client.create_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=formatted_tags,
        )
        self.active_run_id = run.info.run_id
        self.last_run_id = self.active_run_id
        return self.active_run_id

    def end_run(self, status: str = "FINISHED") -> None:
        """Close the currently active MLflow run."""
        if self.active_run_id is not None:
            self.client.set_terminated(self.active_run_id, status=status)
            self.active_run_id = None

    @contextlib.contextmanager
    def run(
        self,
        run_name: str | None = None,
        tags: dict[str, Any] | None = None,
        nested: bool = False,
    ) -> Iterator[str]:
        """Context manager that starts an MLflow run and closes it cleanly on exit."""
        run_id = self.start_run(run_name=run_name, tags=tags, nested=nested)
        try:
            yield run_id
        except Exception:
            self.end_run(status="FAILED")
            raise
        else:
            self.end_run(status="FINISHED")

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.active_run_id is not None:
            status = "FAILED" if exc_type is not None else "FINISHED"
            self.end_run(status=status)

    def _require_run_id(self, run_id: str | None = None) -> str:
        rid = run_id or self.active_run_id or self.last_run_id
        if not rid:
            raise RuntimeError("No active MLflow run. Call start_run() first or pass run_id.")
        return rid

    def log_param(self, key: str, value: Any, run_id: str | None = None) -> None:
        """Log a single parameter (with optional PII masking)."""
        rid = self._require_run_id(run_id)
        val = mask_pii_value(value, key_hint=key) if self.mask_pii else value
        if isinstance(val, (dict, list, tuple)):
            val_str = json.dumps(val, default=str)
        else:
            val_str = str(val)
        self.client.log_param(rid, key, val_str[:500])

    def log_params(self, params: dict[str, Any], run_id: str | None = None) -> None:
        """Log nested or flat parameter dictionaries."""
        flat = _flatten_dict(params)
        for k, v in flat.items():
            self.log_param(k, v, run_id=run_id)

    def log_yaml_config(
        self,
        yaml_path: str | os.PathLike[str],
        prefix: str = "config",
        run_id: str | None = None,
    ) -> None:
        """Load a YAML configuration file, log its flattened params, and attach it."""
        path = Path(yaml_path)
        with path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if isinstance(cfg, dict):
            self.log_params({prefix: cfg}, run_id=run_id)
        self.log_artifact(path, artifact_path="configs", run_id=run_id)

    def log_dataset_metadata(
        self,
        dataset_name: str,
        md5_hash: str,
        shape: tuple[int, int] | list[int] | None = None,
        extra: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> None:
        """Log dataset hash and shape parameters for lineage reproducibility."""
        params: dict[str, Any] = {
            "dataset.name": dataset_name,
            "dataset.md5": md5_hash,
        }
        if shape is not None:
            params["dataset.rows"] = int(shape[0])
            params["dataset.cols"] = int(shape[1])
        if extra:
            params["dataset.extra"] = extra
        self.log_params(params, run_id=run_id)

    def log_metric(
        self,
        key: str,
        value: float,
        step: int | None = None,
        run_id: str | None = None,
    ) -> None:
        """Log a single scalar metric."""
        rid = self._require_run_id(run_id)
        self.client.log_metric(rid, key, float(value), step=step)

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
        run_id: str | None = None,
    ) -> None:
        """Log multiple scalar metrics."""
        for k, v in metrics.items():
            self.log_metric(k, float(v), step=step, run_id=run_id)

    def log_cv_metrics(
        self,
        fold_metrics: Iterable[dict[str, float]],
        model_name: str = "model",
        run_id: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Log every cross-validation fold's metrics plus mean/std variance summary."""
        folds = list(fold_metrics)
        aggregated: dict[str, list[float]] = {}
        for fold_idx, metrics in enumerate(folds):
            for metric_name, val in metrics.items():
                f_val = float(val)
                self.log_metric(
                    f"{model_name}.cv.{metric_name}",
                    f_val,
                    step=fold_idx,
                    run_id=run_id,
                )
                aggregated.setdefault(metric_name, []).append(f_val)

        summary: dict[str, dict[str, float]] = {}
        for metric_name, values in aggregated.items():
            arr = np.asarray(values, dtype=float)
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=0))
            self.log_metric(f"{model_name}.{metric_name}_mean", mean_v, run_id=run_id)
            self.log_metric(f"{model_name}.{metric_name}_std", std_v, run_id=run_id)
            summary[metric_name] = {"mean": mean_v, "std": std_v}
        return summary

    def log_artifact(
        self,
        local_path: str | os.PathLike[str],
        artifact_path: str | None = None,
        run_id: str | None = None,
        lock_source_readonly: bool = False,
    ) -> None:
        """Log a local file (model, report, SHAP plot, baseline) as an MLflow artifact."""
        rid = self._require_run_id(run_id)
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Artifact file not found: {src}")
        self.client.log_artifact(rid, str(src), artifact_path=artifact_path)
        if lock_source_readonly and src.is_file():
            lock_file_readonly(src)

    def log_dict(
        self,
        payload: dict[str, Any],
        artifact_file: str,
        artifact_path: str | None = None,
        run_id: str | None = None,
    ) -> None:
        """Serialize a dictionary as JSON and store it as an MLflow artifact."""
        clean_payload = mask_pii_value(payload) if self.mask_pii else payload
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / Path(artifact_file).name
            with target.open("w", encoding="utf-8") as fh:
                json.dump(clean_payload, fh, indent=2, default=str)
            self.log_artifact(target, artifact_path=artifact_path, run_id=run_id)

    def get_run(self, run_id: str | None = None) -> mlflow.entities.Run:
        """Retrieve run details from MLflow metadata storage."""
        rid = self._require_run_id(run_id)
        return self.client.get_run(rid)

    def search_runs(
        self,
        filter_string: str = "",
        max_results: int = 50,
    ) -> list[mlflow.entities.Run]:
        """Search runs within the configured experiment."""
        return list(
            self.client.search_runs(
                experiment_ids=[self.experiment_id],
                filter_string=filter_string,
                max_results=max_results,
            )
        )

    def download_artifact(
        self,
        artifact_path: str,
        dst_path: str | os.PathLike[str] | None = None,
        run_id: str | None = None,
    ) -> Path:
        """Download an artifact from an MLflow run to local disk."""
        rid = self._require_run_id(run_id)
        dst = str(dst_path) if dst_path is not None else None
        local = self.client.download_artifacts(rid, artifact_path, dst_path=dst)
        return Path(local)
