"""Interactive manual demo for Layer 5 (Versioning and Concerns).

Run from Predictive-Analysis-Framework directory:
    python -m layer5_versioning.demo
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer5_versioning import (  # noqa: E402
    Layer5Pipeline,
    compute_md5_file,
    is_readonly,
    timer,
)


def main() -> None:
    demo_dir = Path(__file__).resolve().parent / "demo_output"
    if demo_dir.exists():
        # Clean previous checkpoint read-only files if re-running demo
        tmp_pipe = Layer5Pipeline(workspace_dir=demo_dir, console_logging=False)
        tmp_pipe.checkpoints.clear_checkpoints("demo_pipeline_run")
        for h in list(tmp_pipe.logger.handlers):
            h.close()
            tmp_pipe.logger.removeHandler(h)

    pipe = Layer5Pipeline(
        workspace_dir=demo_dir,
        experiment_name="Internship_Demo_Layer5",
        lock_readonly=True,
        console_logging=True,
    )

    print("\n=== STEP 1: Dataset Upload + Local Security (MD5 + PII Masking) ===")
    raw_df = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104, 105, 106, 107, 108],
            "customer_name": [
                "Arun", "Priya", "Karthik", "Divya",
                "Vikram", "Sneha", "Rahul", "Meera",
            ],
            "email": [f"user{i}@example.com" for i in range(1, 9)],
            "income": [45000.0, 52000.0, 61000.0, 48000.0, 75000.0, 82000.0, 59000.0, 67000.0],
            "debt": [9000.0, 12000.0, 15000.0, 11000.0, 18000.0, 20000.0, 14000.0, 16000.0],
            "segment": ["Retail", "Retail", "Prime", "Retail", "Prime", "Prime", "Retail", "Prime"],
        }
    )
    csv_path = demo_dir / "uploaded_customers.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(csv_path, index=False)
    file_md5 = compute_md5_file(csv_path)
    print(f"Dataset saved: {csv_path} | MD5: {file_md5}")

    with pipe.tracker.run(run_name="demo_run_v1") as ml_run_id:
        ingested = pipe.ingest_dataset(
            file_path=csv_path,
            dataset_name="uploaded_customers",
            expected_md5=file_md5,
            mlflow_run_id=ml_run_id,
        )
        print("Masked PII columns:", ingested["masked_columns"])
        print(ingested["masked_preview_df"][["customer_id", "customer_name", "email", "income"]].head(3))

        print("\n=== STEP 2: Checkpoints (Simulated Crash & Resume from Failure) ===")
        fail_once = {"flag": True}

        def stage_validation(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
            print("  -> Running Stage 1: Data Validation...")
            out = df.copy()
            out["is_valid"] = True
            state["validation_passed"] = True
            return out, state

        def stage_eda_and_features(df: pd.DataFrame | None, state: dict) -> tuple[pd.DataFrame, dict]:
            print("  -> Running Stage 2: Feature Engineering...")
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("Simulated crash before Stage 2 completed!")
            out = df.copy()
            out["ratio_income_debt"] = out["income"] / (out["debt"] + 1.0)
            state["features_created"] = ["ratio_income_debt"]
            return out, state

        stages = [
            ("data_validation", stage_validation),
            ("feature_engineering", stage_eda_and_features),
        ]

        try:
            pipe.run_resumable_pipeline(
                run_id="demo_pipeline_run",
                stages=stages,
                initial_df=ingested["dataframe"],
            )
        except RuntimeError as err:
            print(f"  [!] Caught expected crash: {err}")
            print("  -> Resuming pipeline from last successful checkpoint...")

        resumed = pipe.run_resumable_pipeline(
            run_id="demo_pipeline_run",
            stages=stages,
            resume=True,
        )
        print("  Skipped stages (already checkpointed):", resumed["skipped_stages"])
        print("  Executed stages on resume:", resumed["executed_stages"])
        manifest = pipe.checkpoints.get_manifest("demo_pipeline_run")
        val_parquet = manifest["stages"]["data_validation"]["dataframe_path"]
        print(f"  Checkpoint read-only locked? {is_readonly(val_parquet)} ({val_parquet})")

        print("\n=== STEP 3: Feature Registry (Parquet + YAML Catalog + Serving Replay) ===")
        feat_df = resumed["dataframe"]
        pipe.register_engineered_features(
            df=feat_df,
            definitions={"ratio_income_debt": "income / (debt + 1)"},
            dependencies_map={"ratio_income_debt": ["income", "debt"]},
            id_column="customer_id",
            nan_strategy="mean",
            scaling="standard",
            mlflow_run_id=ml_run_id,
        )
        print("Registered features:", pipe.registry.list_features())
        print("Training feature retrieval (top 3 rows):")
        print(pipe.registry.get_features(["ratio_income_debt"]).head(3))

        print("\n=== STEP 4: AI Flow Tracking (MLflow CV Fold Metrics + Artifacts) ===")

        @timer(logger=pipe.logger, operation_name="mock_cv_training")
        def log_model_cv() -> dict:
            return pipe.tracker.log_cv_metrics(
                [
                    {"accuracy": 0.89, "f1": 0.87},
                    {"accuracy": 0.91, "f1": 0.90},
                    {"accuracy": 0.93, "f1": 0.92},
                ],
                model_name="TabPFN",
                run_id=ml_run_id,
            )

        cv_summary = log_model_cv()
        print("Logged TabPFN CV summary to MLflow:", cv_summary)

        print("\n=== STEP 5: Drift Detection (Evidently AI + KS + Chi-Square + PSI) ===")
        ref_features = feat_df[["income", "debt", "ratio_income_debt", "segment"]]
        pipe.fit_and_log_drift_baseline(
            reference_df=ref_features,
            mlflow_run_id=ml_run_id,
        )

        # Simulate shifted inference batch
        rng = np.random.default_rng(42)
        shifted_raw = pd.DataFrame(
            {
                "income": rng.normal(140000.0, 12000.0, size=25),
                "debt": rng.normal(45000.0, 5000.0, size=25),
                "segment": rng.choice(["Retail", "Prime"], size=25, p=[0.1, 0.9]),
            }
        )
        shifted_raw["ratio_income_debt"] = shifted_raw["income"] / (shifted_raw["debt"] + 1.0)
        html_report = demo_dir / "evidently_drift_report.html"
        drift_report = pipe.monitor_drift(
            current_df=shifted_raw[["income", "debt", "ratio_income_debt", "segment"]],
            reference_df=ref_features,
            html_report_path=html_report,
            mlflow_run_id=ml_run_id,
        )
        print("Drift detected?:", drift_report["overall_drift_detected"])
        print("Drifted features:", drift_report["drifted_features"])

    for h in list(pipe.logger.handlers):
        h.close()
        pipe.logger.removeHandler(h)

    sqlite_uri = pipe.tracker.tracking_uri
    print("\n=== DEMO COMPLETE — FILES TO SHOW YOUR MANAGER ===")
    print(f"1. JSON Structured Logs : {demo_dir / 'logs' / 'layer5.jsonl'}")
    print(f"2. Checkpoint Manifest  : {demo_dir / 'checkpoints' / 'demo_pipeline_run' / 'manifest.json'}")
    print(f"3. Feature Catalog YAML : {demo_dir / 'feature_registry' / 'catalog.yaml'}")
    print(f"4. Evidently HTML Report: {html_report}")
    print(f"5. MLflow UI Command    : mlflow ui --backend-store-uri {sqlite_uri}")

    sample_log = (demo_dir / "logs" / "layer5.jsonl").read_text(encoding="utf-8").splitlines()[0]
    print("\nSample JSON log line:\n", json.dumps(json.loads(sample_log), indent=2))


if __name__ == "__main__":
    main()
