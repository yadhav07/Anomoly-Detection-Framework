"""Layer 5: Check Points (Resume from Failure).

Saves intermediate DataFrames as Parquet and agent/pipeline Python states as
joblib or pickle files using atomic writes, maintains a JSON checkpoint manifest,
applies OS-level read-only permissions to completed checkpoints, and supports
resuming execution from the exact point of failure.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import pandas as pd

from .security import (
    compute_md5_dataframe,
    lock_file_readonly,
    unlock_file_writable,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(target: Path, write_fn: Callable[[Path], None]) -> None:
    """Write via a temporary file in the same directory and atomically replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        try:
            unlock_file_writable(target)
        except Exception:
            pass
        # On Windows, also try to force-delete the file if it's locked
        if os.name == "nt":
            try:
                if target.exists():
                    target.unlink()
            except Exception:
                pass

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.stem}_",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        if target.exists():
            try:
                unlock_file_writable(target)
                target.unlink()
            except Exception:
                pass
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class CheckpointManager:
    """Manages atomic stage checkpoints and pipeline recovery."""

    DEFAULT_NODES = (
        "data_validation",
        "eda_analysis",
        "feature_verification",
        "model_training",
        "reporting",
    )

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike[str] = "checkpoints",
        lock_readonly: bool = True,
        default_serializer: str = "joblib",
    ) -> None:
        if default_serializer not in ("joblib", "pickle"):
            raise ValueError("default_serializer must be 'joblib' or 'pickle'")
        self.base_dir = Path(checkpoint_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.lock_readonly = lock_readonly
        self.default_serializer = default_serializer

    def _run_dir(self, run_id: str) -> Path:
        safe_id = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in run_id)
        return self.base_dir / safe_id

    def _manifest_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "manifest.json"

    def get_manifest(self, run_id: str) -> dict[str, Any]:
        """Load the JSON checkpoint manifest for a run, or return an empty structure."""
        manifest_path = self._manifest_path(run_id)
        if not manifest_path.exists():
            return {
                "run_id": run_id,
                "status": "initialized",
                "latest_stage": None,
                "completed_stages": [],
                "stages": {},
                "updated_at": None,
            }
        with manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _save_manifest(self, run_id: str, manifest: dict[str, Any]) -> Path:
        manifest_path = self._manifest_path(run_id)
        manifest["updated_at"] = _utc_now_iso()

        def _write(tmp: Path) -> None:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2, default=str)

        _atomic_write_bytes(manifest_path, _write)
        return manifest_path

    def save_checkpoint(
        self,
        run_id: str,
        stage_name: str,
        dataframe: pd.DataFrame | None = None,
        state: Any = None,
        metadata: dict[str, Any] | None = None,
        serializer: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist a stage DataFrame (Parquet) and Python state (joblib/pickle)."""
        ser = serializer or self.default_serializer
        if ser not in ("joblib", "pickle"):
            raise ValueError("serializer must be 'joblib' or 'pickle'")

        run_dir = self._run_dir(run_id)
        stage_dir = run_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        df_path: str | None = None
        df_md5: str | None = None
        if dataframe is not None:
            pq_file = stage_dir / "data.parquet"
            pq_df = dataframe.copy()
            if pq_df.columns.duplicated().any():
                new_cols: list[str] = []
                seen_cols: dict[str, int] = {}
                for raw_c in pq_df.columns:
                    c_str = str(raw_c)
                    cnt = seen_cols.get(c_str, 0) + 1
                    seen_cols[c_str] = cnt
                    new_cols.append(c_str if cnt == 1 else f"{c_str}__dup{cnt - 1}")
                pq_df.columns = new_cols
            else:
                pq_df.columns = [str(c) for c in pq_df.columns]

            def _write_pq(tmp: Path) -> None:
                try:
                    pq_df.to_parquet(tmp, index=True)
                except Exception:
                    safe_pq = pq_df.copy()
                    for col in safe_pq.select_dtypes(include=["object"]).columns:
                        safe_pq[col] = safe_pq[col].astype(str)
                    safe_pq.to_parquet(tmp, index=True)

            _atomic_write_bytes(pq_file, _write_pq)
            if self.lock_readonly:
                lock_file_readonly(pq_file)
            df_path = str(pq_file)
            df_md5 = compute_md5_dataframe(dataframe)

        state_path: str | None = None
        if state is not None:
            ext = "joblib" if ser == "joblib" else "pkl"
            st_file = stage_dir / f"state.{ext}"

            def _write_state(tmp: Path) -> None:
                if ser == "joblib":
                    joblib.dump(state, tmp)
                else:
                    with tmp.open("wb") as fh:
                        pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)

            _atomic_write_bytes(st_file, _write_state)
            if self.lock_readonly:
                lock_file_readonly(st_file)
            state_path = str(st_file)

        manifest = self.get_manifest(run_id)
        if stage_name not in manifest["completed_stages"]:
            manifest["completed_stages"].append(stage_name)
        manifest["latest_stage"] = stage_name
        manifest["status"] = "in_progress"
        stage_entry = {
            "stage_name": stage_name,
            "completed_at": _utc_now_iso(),
            "dataframe_path": df_path,
            "dataframe_md5": df_md5,
            "dataframe_shape": list(dataframe.shape) if dataframe is not None else None,
            "state_path": state_path,
            "serializer": ser if state is not None else None,
            "readonly_locked": self.lock_readonly,
            "metadata": metadata or {},
        }
        manifest["stages"][stage_name] = stage_entry
        self._save_manifest(run_id, manifest)
        return stage_entry

    def mark_completed(self, run_id: str) -> dict[str, Any]:
        """Mark the pipeline run as fully completed in the manifest."""
        manifest = self.get_manifest(run_id)
        manifest["status"] = "completed"
        self._save_manifest(run_id, manifest)
        return manifest

    def mark_failed(self, run_id: str, stage_name: str, error: str) -> dict[str, Any]:
        """Record a failure event in the manifest so recovery knows where it stopped."""
        manifest = self.get_manifest(run_id)
        manifest["status"] = "failed"
        manifest["failed_stage"] = stage_name
        manifest["error"] = error
        self._save_manifest(run_id, manifest)
        return manifest

    def has_completed(self, run_id: str, stage_name: str) -> bool:
        """Return True if the specified stage has a saved checkpoint."""
        manifest = self.get_manifest(run_id)
        return stage_name in manifest.get("completed_stages", [])

    def get_latest_stage(self, run_id: str) -> str | None:
        """Return the name of the latest completed checkpoint stage, or None."""
        return self.get_manifest(run_id).get("latest_stage")

    def load_checkpoint(
        self,
        run_id: str,
        stage_name: str | None = None,
    ) -> dict[str, Any]:
        """Load the saved DataFrame, state, and metadata for a stage (defaults to latest)."""
        manifest = self.get_manifest(run_id)
        target_stage = stage_name or manifest.get("latest_stage")
        if not target_stage or target_stage not in manifest.get("stages", {}):
            raise FileNotFoundError(
                f"No checkpoint found for run_id={run_id!r}, stage={target_stage!r}"
            )

        entry = manifest["stages"][target_stage]
        df: pd.DataFrame | None = None
        if entry.get("dataframe_path"):
            df_file = Path(entry["dataframe_path"])
            if not df_file.exists():
                raise FileNotFoundError(f"Checkpoint parquet missing: {df_file}")
            df = pd.read_parquet(df_file)

        state: Any = None
        if entry.get("state_path"):
            st_file = Path(entry["state_path"])
            if not st_file.exists():
                raise FileNotFoundError(f"Checkpoint state missing: {st_file}")
            ser = entry.get("serializer", "joblib")
            if ser == "joblib":
                state = joblib.load(st_file)
            else:
                with st_file.open("rb") as fh:
                    state = pickle.load(fh)

        return {
            "stage_name": target_stage,
            "dataframe": df,
            "state": state,
            "metadata": entry.get("metadata", {}),
            "entry": entry,
        }

    def run_resumable(
        self,
        run_id: str,
        steps: Iterable[tuple[str, Callable[[pd.DataFrame | None, dict[str, Any]], tuple[pd.DataFrame | None, dict[str, Any]]]]],
        initial_df: pd.DataFrame | None = None,
        initial_state: dict[str, Any] | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute pipeline steps sequentially, skipping already-checkpointed stages.

        Each step callable receives ``(current_df, current_state)`` and must return
        ``(updated_df, updated_state)``.
        """
        current_df = initial_df
        current_state: dict[str, Any] = dict(initial_state or {})
        executed_stages: list[str] = []
        skipped_stages: list[str] = []

        step_list = list(steps)
        if resume:
            latest = self.get_latest_stage(run_id)
            if latest:
                loaded = self.load_checkpoint(run_id, latest)
                if loaded["dataframe"] is not None:
                    current_df = loaded["dataframe"]
                if isinstance(loaded["state"], dict):
                    current_state = loaded["state"]

        for stage_name, step_fn in step_list:
            if resume and self.has_completed(run_id, stage_name):
                skipped_stages.append(stage_name)
                continue

            try:
                current_df, updated_state = step_fn(current_df, current_state)
                if updated_state is not None:
                    current_state = updated_state
                self.save_checkpoint(
                    run_id=run_id,
                    stage_name=stage_name,
                    dataframe=current_df,
                    state=current_state,
                )
                executed_stages.append(stage_name)
            except Exception as exc:
                self.mark_failed(run_id, stage_name, str(exc))
                raise

        self.mark_completed(run_id)
        return {
            "run_id": run_id,
            "dataframe": current_df,
            "state": current_state,
            "executed_stages": executed_stages,
            "skipped_stages": skipped_stages,
        }

    def clear_checkpoints(self, run_id: str) -> None:
        """Delete all checkpoints for a run, unlocking read-only files safely."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return
        for path in run_dir.rglob("*"):
            if path.is_file():
                unlock_file_writable(path)
        shutil.rmtree(run_dir)
