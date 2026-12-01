"""Layer 3: Pipeline orchestrating Blocks 1-6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .blocks import (
    block1_cv_selector,
    block2_tabpfn_zeroshot,
    block3_decision_engine,
    block4_adaptive_baseline,
    block5_autogluon_ensemble,
    block6_unified_summary,
)


def run_pipeline(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    domain: str = "general",
    use_streaming: bool = False,
    save_results: bool = True,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Run the full Layer 3 modelling pipeline and return a unified summary."""
    from dkb import get_metric_priorities, get_thresholds, load_domain_rules

    load_domain_rules(domain)
    dkb_thresholds = get_thresholds(domain)
    resolved_threshold = float(
        threshold if threshold is not None else dkb_thresholds.get("anomaly_threshold", 0.5)
    )

    # --- Block 1: CV Selector ---
    train_df, holdout_df, cv_strategy = block1_cv_selector(
        df,
        target_col=target_col,
        group_col=group_col,
        timestamp_col=timestamp_col,
    )

    # --- Block 3: Decision Engine ---
    routing_decision = block3_decision_engine(
        df,
        target_col=target_col,
        timestamp_col=timestamp_col,
        group_col=group_col,
        domain=domain,
        use_streaming=use_streaming,
    )

    # --- Block 4: Adaptive Baseline ---
    adaptive_scores = block4_adaptive_baseline(
        df, target_col=target_col, timestamp_col=timestamp_col
    )

    route_name = routing_decision.get("decision", "ab_champion")

    # --- Block 2: TabPFN Zero-Shot (for ab_champion route) ---
    tabpfn_results = None
    if route_name == "ab_champion":
        tabpfn_results = block2_tabpfn_zeroshot(
            train_df,
            target_col=target_col,
            timestamp_col=timestamp_col,
            holdout_df=holdout_df,
            group_col=group_col,
        )

    # --- Block 5: AutoGluon / HistGB / Unsupervised Ensemble ---
    autogluon_results = None
    if route_name != "baseline_only":
        autogluon_results = block5_autogluon_ensemble(
            train_df,
            holdout_df,
            target_col=target_col,
            metric_priority=get_metric_priorities(domain).get("primary", "f1"),
            domain=domain,
            timestamp_col=timestamp_col,
            group_col=group_col,
        )

    # --- Block 6: Unified Summary ---
    summary = block6_unified_summary(
        tabpfn_results=tabpfn_results,
        autogluon_results=autogluon_results,
        cv_metadata={
            "strategy": cv_strategy,
            "train_size": len(train_df),
            "holdout_size": len(holdout_df),
        },
        routing_decision=routing_decision,
        adaptive_scores=adaptive_scores,
        domain=domain,
        df=df,
        threshold=resolved_threshold,
    )

    if save_results:
        serializable = {k: v for k, v in summary.items() if k != "_champion_estimator"}
        out_path = Path("anomaly_summary.json")
        out_path.write_text(json.dumps(serializable, indent=2, default=str))
        summary["output_path"] = str(out_path.resolve())

    return summary
