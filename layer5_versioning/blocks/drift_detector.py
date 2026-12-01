"""Layer 5: Drift Detection (ML-Divergence).

Monitors incoming inference datasets against training baselines using
Evidently AI (``DataDriftPreset``) plus explicit Kolmogorov-Smirnov (numerical),
Chi-Square (categorical), and Population Stability Index (PSI) statistical tests.
Supports saving/loading baselines via local disk or MLflow ``ExperimentTracker``,
domain-overridable thresholds, structured warning logging, and webhook/callback
alerting.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy import stats

from .security import lock_file_readonly, mask_pii_value, unlock_file_writable
from .structured_logger import get_logger

if TYPE_CHECKING:
    from .mlflow_tracker import ExperimentTracker


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_psi(
    expected_probs: np.ndarray,
    actual_probs: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between two probability vectors."""
    exp = np.clip(np.asarray(expected_probs, dtype=float), eps, None)
    act = np.clip(np.asarray(actual_probs, dtype=float), eps, None)
    exp = exp / exp.sum()
    act = act / act.sum()
    return float(np.sum((act - exp) * np.log(act / exp)))


class DriftDetector:
    """Detects covariate/feature drift using Evidently AI and statistical tests."""

    DEFAULT_THRESHOLDS = {
        "p_value": 0.05,
        "psi": 0.2,
    }

    def __init__(
        self,
        p_value_threshold: float = 0.05,
        psi_threshold: float = 0.2,
        n_bins: int = 10,
        domain_thresholds: dict[str, dict[str, float]] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.p_value_threshold = p_value_threshold
        self.psi_threshold = psi_threshold
        self.n_bins = n_bins
        self.domain_thresholds = domain_thresholds or {}
        self.logger = logger or get_logger()

    def _feature_thresholds(
        self,
        feature: str,
        override_thresholds: dict[str, dict[str, float]] | None = None,
        baseline_thresholds: dict[str, dict[str, float]] | None = None,
    ) -> tuple[float, float]:
        merged: dict[str, float] = {
            "p_value": self.p_value_threshold,
            "psi": self.psi_threshold,
        }
        if baseline_thresholds and feature in baseline_thresholds:
            merged.update(baseline_thresholds[feature])
        if feature in self.domain_thresholds:
            merged.update(self.domain_thresholds[feature])
        if override_thresholds and feature in override_thresholds:
            merged.update(override_thresholds[feature])
        return float(merged["p_value"]), float(merged["psi"])

    def fit_baseline(
        self,
        reference_df: pd.DataFrame,
        features: list[str] | None = None,
        domain_thresholds: dict[str, dict[str, float]] | None = None,
        save_path: str | os.PathLike[str] | None = None,
        tracker: "ExperimentTracker | None" = None,
        artifact_path: str = "drift_baselines",
        lock_readonly: bool = False,
    ) -> dict[str, Any]:
        """Compute and optionally persist/log statistical baseline profiles."""
        cols = features or list(reference_df.columns)
        feature_profiles: dict[str, Any] = {}

        for col in cols:
            if col not in reference_df.columns:
                continue
            series = reference_df[col].dropna()
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                vals = series.astype(float).to_numpy()
                if len(vals) == 0:
                    continue
                quantiles = np.linspace(0, 1, self.n_bins + 1)
                bin_edges = np.unique(np.quantile(vals, quantiles))
                if len(bin_edges) < 2:
                    bin_edges = np.array([vals.min() - 0.5, vals.max() + 0.5])
                counts, edges = np.histogram(vals, bins=bin_edges)
                probs = counts / max(counts.sum(), 1)
                feature_profiles[col] = {
                    "type": "numerical",
                    "count": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "q25": float(np.quantile(vals, 0.25)),
                    "median": float(np.quantile(vals, 0.50)),
                    "q75": float(np.quantile(vals, 0.75)),
                    "bin_edges": [float(x) for x in edges],
                    "bin_probs": [float(p) for p in probs],
                }
            else:
                vc = series.astype(str).value_counts(dropna=True)
                total = int(vc.sum())
                probs_map = {str(k): float(v / max(total, 1)) for k, v in vc.items()}
                feature_profiles[col] = {
                    "type": "categorical",
                    "count": total,
                    "categories": probs_map,
                    "top_category": str(vc.index[0]) if len(vc) > 0 else None,
                }

        baseline = {
            "created_at": _utc_now_iso(),
            "row_count": int(len(reference_df)),
            "features": feature_profiles,
            "domain_thresholds": domain_thresholds or self.domain_thresholds,
        }

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                unlock_file_writable(out_path)
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(baseline, fh, indent=2)
            if lock_readonly:
                lock_file_readonly(out_path)
            if tracker is not None:
                tracker.log_artifact(out_path, artifact_path=artifact_path)
        elif tracker is not None:
            tracker.log_dict(baseline, "baseline.json", artifact_path=artifact_path)

        return baseline

    def load_baseline(
        self,
        baseline_path: str | os.PathLike[str] | None = None,
        run_id: str | None = None,
        tracker: "ExperimentTracker | None" = None,
        artifact_path: str = "drift_baselines/baseline.json",
    ) -> dict[str, Any]:
        """Load a drift baseline from local JSON or an MLflow tracking run."""
        if baseline_path is not None:
            path = Path(baseline_path)
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        if tracker is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                downloaded = tracker.download_artifact(
                    artifact_path=artifact_path,
                    dst_path=tmp_dir,
                    run_id=run_id,
                )
                with downloaded.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
        raise ValueError("Provide either baseline_path or tracker to load a baseline.")

    def _compare_numerical(
        self,
        cur_vals: np.ndarray,
        ref_vals: np.ndarray | None,
        profile: dict[str, Any] | None,
        p_thresh: float,
        psi_thresh: float,
    ) -> dict[str, Any]:
        p_value: float | None = None
        statistic: float | None = None

        if ref_vals is not None and len(ref_vals) > 0 and len(cur_vals) > 0:
            ref_fin = ref_vals[np.isfinite(ref_vals)]
            cur_fin = cur_vals[np.isfinite(cur_vals)]
            if len(ref_fin) == 0 or len(cur_fin) == 0:
                statistic, p_value = 0.0, 1.0
            elif np.ptp(ref_fin) == 0.0 and np.ptp(cur_fin) == 0.0:
                if ref_fin[0] == cur_fin[0]:
                    statistic, p_value = 0.0, 1.0
                else:
                    statistic, p_value = 1.0, 0.0
            else:
                ks_res = stats.ks_2samp(ref_fin, cur_fin)
                statistic = float(ks_res.statistic)
                p_value = float(ks_res.pvalue)

        psi_val = 0.0
        if profile and "bin_edges" in profile and "bin_probs" in profile and len(cur_vals) > 0:
            edges = np.asarray(profile["bin_edges"], dtype=float)
            edges[0] = min(edges[0], float(cur_vals.min())) - 1e-9
            edges[-1] = max(edges[-1], float(cur_vals.max())) + 1e-9
            cur_counts, _ = np.histogram(cur_vals, bins=edges)
            cur_probs = cur_counts / max(cur_counts.sum(), 1)
            psi_val = compute_psi(np.asarray(profile["bin_probs"], dtype=float), cur_probs)
        elif ref_vals is not None and len(ref_vals) > 0 and len(cur_vals) > 0:
            edges = np.unique(np.quantile(ref_vals, np.linspace(0, 1, self.n_bins + 1)))
            if len(edges) < 2:
                edges = np.array([ref_vals.min() - 0.5, ref_vals.max() + 0.5])
            edges[0] = min(edges[0], float(cur_vals.min())) - 1e-9
            edges[-1] = max(edges[-1], float(cur_vals.max())) + 1e-9
            ref_counts, _ = np.histogram(ref_vals, bins=edges)
            cur_counts, _ = np.histogram(cur_vals, bins=edges)
            psi_val = compute_psi(
                ref_counts / max(ref_counts.sum(), 1),
                cur_counts / max(cur_counts.sum(), 1),
            )

        drifted_by_p = p_value is not None and p_value < p_thresh
        drifted_by_psi = psi_val >= psi_thresh
        return {
            "type": "numerical",
            "test": "ks_2samp + psi" if p_value is not None else "psi_baseline",
            "statistic": statistic,
            "p_value": p_value,
            "psi": float(psi_val),
            "p_value_threshold": p_thresh,
            "psi_threshold": psi_thresh,
            "drifted": bool(drifted_by_p or drifted_by_psi),
        }

    def _compare_categorical(
        self,
        cur_series: pd.Series,
        ref_series: pd.Series | None,
        profile: dict[str, Any] | None,
        p_thresh: float,
        psi_thresh: float,
    ) -> dict[str, Any]:
        cur_vc = cur_series.dropna().astype(str).value_counts()
        cur_total = int(cur_vc.sum())

        if profile and "categories" in profile:
            ref_probs_map: dict[str, float] = {
                str(k): float(v) for k, v in profile["categories"].items()
            }
            ref_total = max(int(profile.get("count", cur_total)), 1)
        elif ref_series is not None:
            ref_vc = ref_series.dropna().astype(str).value_counts()
            ref_total = max(int(ref_vc.sum()), 1)
            ref_probs_map = {str(k): float(v / ref_total) for k, v in ref_vc.items()}
        else:
            ref_probs_map = {}
            ref_total = 1

        all_cats = sorted(set(ref_probs_map.keys()) | set(cur_vc.index.astype(str)))
        if not all_cats or cur_total == 0:
            return {
                "type": "categorical",
                "test": "chi_square + psi",
                "statistic": 0.0,
                "p_value": 1.0,
                "psi": 0.0,
                "p_value_threshold": p_thresh,
                "psi_threshold": psi_thresh,
                "drifted": False,
            }

        eps = 1e-6
        exp_probs = np.array([max(ref_probs_map.get(c, 0.0), eps) for c in all_cats], dtype=float)
        exp_probs = exp_probs / exp_probs.sum()
        act_counts = np.array([float(cur_vc.get(c, 0)) for c in all_cats], dtype=float)
        act_probs = act_counts / max(act_counts.sum(), 1.0)

        psi_val = compute_psi(exp_probs, act_probs)
        exp_counts = exp_probs * cur_total
        # Smooth zero-expected bins slightly to prevent scipy divide-by-zero warnings
        exp_counts = np.clip(exp_counts, 1e-3, None)
        exp_counts = exp_counts * (act_counts.sum() / exp_counts.sum())

        chi_res = stats.chisquare(f_obs=act_counts, f_exp=exp_counts)
        p_value = float(chi_res.pvalue)
        statistic = float(chi_res.statistic)
        drifted = bool((p_value < p_thresh) or (psi_val >= psi_thresh))

        return {
            "type": "categorical",
            "test": "chi_square + psi",
            "statistic": statistic,
            "p_value": p_value,
            "psi": float(psi_val),
            "p_value_threshold": p_thresh,
            "psi_threshold": psi_thresh,
            "drifted": drifted,
        }

    def _run_evidently_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        html_report_path: str | os.PathLike[str] | None = None,
        json_report_path: str | os.PathLike[str] | None = None,
    ) -> dict[str, Any]:
        common_cols = [c for c in reference_df.columns if c in current_df.columns]
        ref_sub = reference_df[common_cols]
        cur_sub = current_df[common_cols]
        snapshot = Report([DataDriftPreset()]).run(cur_sub, ref_sub)

        if html_report_path is not None:
            html_file = Path(html_report_path)
            html_file.parent.mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(html_file))

        if json_report_path is not None:
            json_file = Path(json_report_path)
            json_file.parent.mkdir(parents=True, exist_ok=True)
            snapshot.save_json(str(json_file))

        return snapshot.dict()

    def _dispatch_alerts(
        self,
        report_payload: dict[str, Any],
        webhook_url: str | None = None,
        alert_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[str]:
        alerts_sent: list[str] = []
        drifted = report_payload["drifted_features"]
        if not drifted:
            return alerts_sent

        msg = (
            f"Data drift detected in {len(drifted)} feature(s): "
            f"{', '.join(drifted)}"
        )
        self.logger.warning(msg, extra={"drifted_features": drifted})
        alerts_sent.append(f"log_warning:{msg}")

        if alert_callback is not None:
            alert_callback(mask_pii_value(report_payload))
            alerts_sent.append("callback_invoked")

        if webhook_url:
            body = json.dumps(mask_pii_value(report_payload), default=str).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                alerts_sent.append(f"webhook_status:{resp.status}")
        return alerts_sent

    def detect_drift(
        self,
        current_df: pd.DataFrame,
        reference_df: pd.DataFrame | None = None,
        baseline: dict[str, Any] | None = None,
        thresholds: dict[str, dict[str, float]] | None = None,
        html_report_path: str | os.PathLike[str] | None = None,
        json_report_path: str | os.PathLike[str] | None = None,
        webhook_url: str | None = None,
        alert_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Compare incoming inference data against reference data and/or baseline."""
        if reference_df is None and baseline is None:
            raise ValueError("Provide at least one of reference_df or baseline.")

        if baseline is None and reference_df is not None:
            baseline = self.fit_baseline(reference_df)

        baseline_features = baseline.get("features", {}) if baseline else {}
        baseline_thresh = baseline.get("domain_thresholds", {}) if baseline else {}

        candidate_cols = list(
            dict.fromkeys(
                list(baseline_features.keys())
                + (list(reference_df.columns) if reference_df is not None else [])
            )
        )
        evaluated_cols = [c for c in candidate_cols if c in current_df.columns]

        feature_results: dict[str, dict[str, Any]] = {}
        drifted_features: list[str] = []

        for col in evaluated_cols:
            p_thresh, psi_thresh = self._feature_thresholds(
                col, override_thresholds=thresholds, baseline_thresholds=baseline_thresh
            )
            profile = baseline_features.get(col)
            cur_series = current_df[col].dropna()
            ref_series = reference_df[col].dropna() if (reference_df is not None and col in reference_df.columns) else None

            is_num = (
                (profile and profile.get("type") == "numerical")
                or (
                    profile is None
                    and pd.api.types.is_numeric_dtype(current_df[col])
                    and not pd.api.types.is_bool_dtype(current_df[col])
                )
            )
            if is_num:
                cur_vals = cur_series.astype(float).to_numpy()
                ref_vals = ref_series.astype(float).to_numpy() if ref_series is not None else None
                res = self._compare_numerical(cur_vals, ref_vals, profile, p_thresh, psi_thresh)
            else:
                res = self._compare_categorical(cur_series, ref_series, profile, p_thresh, psi_thresh)

            feature_results[col] = res
            if res["drifted"]:
                drifted_features.append(col)

        evidently_summary: dict[str, Any] | None = None
        if reference_df is not None and evaluated_cols:
            evidently_summary = self._run_evidently_report(
                reference_df=reference_df[evaluated_cols],
                current_df=current_df[evaluated_cols],
                html_report_path=html_report_path,
                json_report_path=json_report_path,
            )

        report_payload: dict[str, Any] = {
            "timestamp": _utc_now_iso(),
            "overall_drift_detected": len(drifted_features) > 0,
            "drifted_feature_count": len(drifted_features),
            "evaluated_feature_count": len(evaluated_cols),
            "drifted_features": drifted_features,
            "feature_results": feature_results,
            "html_report_path": str(html_report_path) if html_report_path else None,
            "json_report_path": str(json_report_path) if json_report_path else None,
            "evidently_metrics_count": len(evidently_summary.get("metrics", [])) if evidently_summary else 0,
        }
        report_payload["alerts"] = self._dispatch_alerts(
            report_payload,
            webhook_url=webhook_url,
            alert_callback=alert_callback,
        )
        return report_payload
