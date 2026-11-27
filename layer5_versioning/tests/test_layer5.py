"""Comprehensive unit and integration tests for Layer 5 (Versioning & Concerns)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer5_versioning import (  # noqa: E402
    CheckpointManager,
    DataIntegrityError,
    DriftDetector,
    ExperimentTracker,
    FeatureRegistryClient,
    Layer5Pipeline,
    agent_context,
    compute_md5_dataframe,
    compute_md5_file,
    configure_logger,
    is_readonly,
    lock_file_readonly,
    log_unhandled_exception,
    mask_dataframe_pii,
    mask_pii_text,
    timer,
    unlock_file_writable,
    verify_dataframe_integrity,
    verify_file_integrity,
)


def _close_logger_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_local_security_masking_permissions_and_md5(tmp_path: Path) -> None:
    # 1. Data masking
    df = pd.DataFrame(
        {
            "customer_name": ["Alice Smith", "Bob Jones"],
            "email": ["alice@example.com", "bob.jones@corp.org"],
            "income": [85000.0, 92000.0],
        }
    )
    masked_df, masked_cols = mask_dataframe_pii(df)
    assert set(masked_cols) == {"customer_name", "email"}
    assert (masked_df["email"] == "[MASKED_EMAIL]").all()
    assert (masked_df["customer_name"] == "[MASKED_NAME]").all()
    assert masked_df["income"].tolist() == [85000.0, 92000.0]
    assert "[MASKED_EMAIL]" in mask_pii_text("Contact user@domain.com or 555-123-4567")
    assert "[MASKED_PHONE]" in mask_pii_text("Call 555-123-4567 now")

    # 2. Read-only permissions
    secret_file = tmp_path / "model.bin"
    secret_file.write_bytes(b"weights")
    lock_file_readonly(secret_file)
    assert is_readonly(secret_file) is True
    with pytest.raises(PermissionError):
        secret_file.write_bytes(b"tampered")
    unlock_file_writable(secret_file)
    assert is_readonly(secret_file) is False

    # 3. MD5 integrity verification
    csv_file = tmp_path / "dataset.csv"
    df.to_csv(csv_file, index=False)
    expected_file_md5 = compute_md5_file(csv_file)
    assert verify_file_integrity(csv_file, expected_file_md5) is True

    csv_file.write_text("tampered,data\n1,2\n", encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        verify_file_integrity(csv_file, expected_file_md5)

    expected_df_md5 = compute_md5_dataframe(df)
    assert verify_dataframe_integrity(df, expected_df_md5) is True
    tampered_df = df.copy()
    tampered_df.loc[0, "income"] = 1.0
    with pytest.raises(DataIntegrityError):
        verify_dataframe_integrity(tampered_df, expected_df_md5)


def test_experiment_tracker_sqlite_cv_and_artifacts(tmp_path: Path) -> None:
    cfg_path = tmp_path / "agent_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"model": "TabPFN", "cv_folds": 3, "seed": 42}),
        encoding="utf-8",
    )
    report_path = tmp_path / "shap_summary.txt"
    report_path.write_text("feature_a: 0.42", encoding="utf-8")

    tracker = ExperimentTracker(
        experiment_name="TestLayer5Exp",
        storage_dir=tmp_path / "mlflow_store",
    )

    with tracker as t:
        run_id = t.start_run(run_name="cv_run", tags={"owner_email": "lead@example.com"})
        t.log_dataset_metadata("credit_data", "abc123md5", shape=(100, 5))
        t.log_yaml_config(cfg_path)
        t.log_param("contact_email", "secret@example.com")

        cv_summary = t.log_cv_metrics(
            [
                {"accuracy": 0.90, "f1": 0.88},
                {"accuracy": 0.92, "f1": 0.90},
                {"accuracy": 0.94, "f1": 0.92},
            ],
            model_name="AutoGluon",
        )
        t.log_artifact(report_path, artifact_path="reports", lock_source_readonly=True)

    assert np.isclose(cv_summary["accuracy"]["mean"], 0.92)
    assert cv_summary["accuracy"]["std"] > 0.0
    assert is_readonly(report_path) is True
    unlock_file_writable(report_path)

    run = tracker.get_run(run_id)
    assert run.data.params["dataset.md5"] == "abc123md5"
    assert run.data.params["config.model"] == "TabPFN"
    assert run.data.params["contact_email"] == "[MASKED_PII]"
    assert np.isclose(run.data.metrics["AutoGluon.accuracy_mean"], 0.92)

    downloaded = tracker.download_artifact("reports/shap_summary.txt", run_id=run_id)
    assert downloaded.read_text(encoding="utf-8") == "feature_a: 0.42"


def test_checkpoint_manager_atomic_resume_and_readonly(tmp_path: Path) -> None:
    cm = CheckpointManager(checkpoint_dir=tmp_path / "ckpts", lock_readonly=True)
    initial_df = pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})
    call_counts = {"val": 0, "eda": 0, "feat": 0}
    should_fail = {"eda": True}

    def step_val(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
        call_counts["val"] += 1
        out = df.copy()
        out["validated"] = True
        state["val_done"] = True
        return out, state

    def step_eda(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
        call_counts["eda"] += 1
        if should_fail["eda"]:
            raise RuntimeError("Simulated OOM during EDA")
        out = df.copy()
        out["eda_score"] = out["x"] * 2
        state["eda_done"] = True
        return out, state

    def step_feat(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
        call_counts["feat"] += 1
        out = df.copy()
        out["feat_sum"] = out["x"] + out["y"]
        state["feat_done"] = True
        return out, state

    steps = [("validation", step_val), ("eda", step_eda), ("features", step_feat)]

    with pytest.raises(RuntimeError, match="Simulated OOM"):
        cm.run_resumable("run_001", steps, initial_df=initial_df, initial_state={})

    manifest_mid = cm.get_manifest("run_001")
    assert manifest_mid["status"] == "failed"
    assert manifest_mid["latest_stage"] == "validation"
    assert Path(manifest_mid["stages"]["validation"]["dataframe_path"]).exists()
    assert is_readonly(manifest_mid["stages"]["validation"]["dataframe_path"]) is True

    # Resume after fixing the transient failure
    should_fail["eda"] = False
    resumed = cm.run_resumable("run_001", steps, resume=True)

    assert call_counts == {"val": 1, "eda": 2, "feat": 1}
    assert resumed["skipped_stages"] == ["validation"]
    assert resumed["executed_stages"] == ["eda", "features"]
    assert resumed["state"]["feat_done"] is True
    assert list(resumed["dataframe"]["feat_sum"]) == [11, 22, 33]
    assert cm.get_manifest("run_001")["status"] == "completed"

    cm.clear_checkpoints("run_001")
    assert not (tmp_path / "ckpts" / "run_001").exists()


def test_drift_detector_ks_chi2_psi_evidently_and_mlflow_baseline(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        {
            "age": rng.normal(35, 5, size=200),
            "segment": rng.choice(["A", "B", "C"], size=200, p=[0.6, 0.3, 0.1]),
        }
    )
    same_df = pd.DataFrame(
        {
            "age": rng.normal(35, 5, size=200),
            "segment": rng.choice(["A", "B", "C"], size=200, p=[0.6, 0.3, 0.1]),
        }
    )
    drifted_df = pd.DataFrame(
        {
            "age": rng.normal(60, 5, size=200),
            "segment": rng.choice(["A", "B", "C"], size=200, p=[0.1, 0.2, 0.7]),
        }
    )

    tracker = ExperimentTracker("DriftTestExp", storage_dir=tmp_path / "mlflow")
    detector = DriftDetector(p_value_threshold=0.05, psi_threshold=0.2)

    with tracker as t:
        run_id = t.start_run(run_name="baseline_run")
        baseline = detector.fit_baseline(
            ref_df,
            domain_thresholds={"age": {"p_value": 0.01, "psi": 0.15}},
            save_path=tmp_path / "baseline.json",
            tracker=t,
        )

    loaded_baseline = detector.load_baseline(run_id=run_id, tracker=tracker)
    assert set(loaded_baseline["features"].keys()) == {"age", "segment"}

    no_drift = detector.detect_drift(current_df=same_df, baseline=loaded_baseline)
    assert no_drift["overall_drift_detected"] is False

    alerts_captured: list[dict] = []
    html_out = tmp_path / "evidently_drift.html"
    drift_res = detector.detect_drift(
        current_df=drifted_df,
        reference_df=ref_df,
        baseline=baseline,
        html_report_path=html_out,
        alert_callback=alerts_captured.append,
    )
    assert drift_res["overall_drift_detected"] is True
    assert set(drift_res["drifted_features"]) == {"age", "segment"}
    assert drift_res["feature_results"]["age"]["p_value"] < 0.01
    assert drift_res["feature_results"]["segment"]["p_value"] < 0.05
    assert drift_res["evidently_metrics_count"] > 0
    assert html_out.exists()
    assert len(alerts_captured) == 1


def test_structured_logger_json_timing_context_and_pii_masking(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "events.jsonl"
    logger = configure_logger(
        name="test.layer5.logger",
        log_file=log_file,
        console=False,
    )

    @timer(logger=logger, operation_name="feature_compute")
    def compute_val(x: int) -> int:
        logger.info("Processing email alice@secret.io for record %s", x)
        return x * 2

    with agent_context(agent_id="eda_agent", run_id="r_99", stage="eda"):
        assert compute_val(21) == 42

    try:
        1 / 0
    except ZeroDivisionError:
        exc_type, exc_val, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_val is not None
        log_unhandled_exception(logger, exc_type, exc_val, exc_tb)

    _close_logger_handlers(logger)

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3

    info_entry, timer_entry, err_entry = lines
    assert "alice@secret.io" not in info_entry["message"]
    assert "[MASKED_EMAIL]" in info_entry["message"]
    assert info_entry["agent_id"] == "eda_agent"
    assert info_entry["run_id"] == "r_99"
    assert timer_entry["execution_time_ms"] is not None
    assert timer_entry["execution_time_ms"] >= 0.0
    assert err_entry["level"] == "CRITICAL"
    assert err_entry["exception_type"] == "ZeroDivisionError"
    assert "ZeroDivisionError" in err_entry["stack_trace"]


def test_feature_registry_parquet_catalog_and_serving_replay(tmp_path: Path) -> None:
    client = FeatureRegistryClient(
        registry_dir=tmp_path / "registry",
        catalog_format="yaml",
        lock_readonly=True,
    )

    train_df = pd.DataFrame(
        {
            "entity_id": [1, 2, 3, 4],
            "income": [100.0, 200.0, 300.0, 400.0],
            "debt": [19.0, 39.0, 59.0, 79.0],
        }
    )
    train_df["ratio_income_debt"] = train_df["income"] / (train_df["debt"] + 1)
    train_df["net_balance"] = train_df["income"] - train_df["debt"]

    client.register_dataframe_features(
        df=train_df,
        definitions={
            "ratio_income_debt": "income / (debt + 1)",
            "net_balance": "income - debt",
        },
        dependencies_map={
            "ratio_income_debt": ["income", "debt"],
            "net_balance": ["income", "debt"],
        },
        id_column="entity_id",
        nan_strategy="mean",
        scaling="standard",
    )

    listed = client.list_features()
    assert {item["name"] for item in listed} == {"ratio_income_debt", "net_balance"}

    train_assembled = client.get_features(["ratio_income_debt", "net_balance"])
    assert isinstance(train_assembled, pd.DataFrame)
    assert list(train_assembled.columns) == ["entity_id", "ratio_income_debt", "net_balance"]
    assert len(train_assembled) == 4

    train_polars = client.get_features(["ratio_income_debt"], as_polars=True)
    assert isinstance(train_polars, pl.DataFrame)

    # Inference serving uses the exact fitted NaN fill & scaling factors
    serving_raw = pd.DataFrame(
        {
            "income": [100.0, np.nan],
            "debt": [19.0, 19.0],
        }
    )
    served = client.apply_transformations(serving_raw, ["ratio_income_debt", "net_balance"])
    assert list(served.columns) == ["ratio_income_debt", "net_balance"]
    assert not served.isna().any().any()
    assert np.isclose(served.loc[0, "ratio_income_debt"], 0.0)


def test_end_to_end_layer5_pipeline(tmp_path: Path) -> None:
    pipe = Layer5Pipeline(
        workspace_dir=tmp_path / "l5_ws",
        experiment_name="E2E_Layer5",
        lock_readonly=True,
        console_logging=False,
    )

    raw_df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "name": ["A", "B", "C", "D", "E", "F"],
            "email": [f"u{i}@example.com" for i in range(6)],
            "income": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
            "debt": [9.0, 14.0, 19.0, 24.0, 29.0, 34.0],
        }
    )
    csv_path = tmp_path / "raw_upload.csv"
    raw_df.to_csv(csv_path, index=False)
    md5 = compute_md5_file(csv_path)

    with pipe.tracker as t:
        ml_run_id = t.start_run(run_name="e2e_run")
        ingested = pipe.ingest_dataset(
            file_path=csv_path,
            dataset_name="raw_upload",
            expected_md5=md5,
            mlflow_run_id=ml_run_id,
        )
        assert set(ingested["masked_columns"]) == {"name", "email"}

        def stage_engineer(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
            out = df.copy()
            out["ratio_income_debt"] = out["income"] / (out["debt"] + 1)
            state["engineered"] = True
            return out, state

        res = pipe.run_resumable_pipeline(
            run_id="e2e_ckpt",
            stages=[("engineer", stage_engineer)],
            initial_df=ingested["dataframe"],
        )
        feat_df = res["dataframe"]

        pipe.register_engineered_features(
            df=feat_df,
            definitions={"ratio_income_debt": "income / (debt + 1)"},
            id_column="id",
            nan_strategy="mean",
            mlflow_run_id=ml_run_id,
        )
        pipe.fit_and_log_drift_baseline(
            reference_df=feat_df[["income", "debt", "ratio_income_debt"]],
            mlflow_run_id=ml_run_id,
        )

        # Inference batch with shifted income -> drift expected
        inf_raw = pd.DataFrame({"income": [500.0] * 10, "debt": [9.0] * 10})
        inf_feats = pipe.registry.apply_transformations(
            inf_raw, ["ratio_income_debt"], include_raw=True
        )
        drift_report = pipe.monitor_drift(
            current_df=inf_feats[["income", "debt", "ratio_income_debt"]],
            reference_df=feat_df[["income", "debt", "ratio_income_debt"]],
            mlflow_run_id=ml_run_id,
        )
        assert drift_report["overall_drift_detected"] is True

    _close_logger_handlers(pipe.logger)
    pipe.checkpoints.clear_checkpoints("e2e_ckpt")

    log_path = tmp_path / "l5_ws" / "logs" / "layer5.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) >= 4
    assert all("timestamp" in e and "module_name" in e for e in entries)
