"""Layer 3: Pipeline orchestrating Blocks 1-6."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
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
) -> Dict[str, Any]:
    """
    Run the full Layer 3 modelling pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    target_col : str, optional
        Name of the target column (binary: normal/anomaly).
    timestamp_col : str, optional
        Name of the timestamp column for time-series data.
    group_col : str, optional
        Name of the group/device ID column for grouped CV.
    domain : str
        Domain config key ('general', 'finance_fraud', 'iot_streaming').
    use_streaming : bool
        Whether low-latency streaming mode is enabled.
    save_results : bool
        Whether to save the unified summary JSON.

    Returns
    -------
    Dict[str, Any]
        Unified model summary dictionary.
    """
    from dkb import load_domain_rules, get_thresholds, get_metric_priorities

    rules = load_domain_rules(domain)
    thresholds = get_thresholds(domain)

    # --- Block 1: CV Selector ---
    train_df, holdout_df, cv_strategy = block1_cv_selector(
        df, target_col=target_col, group_col=group_col
    )

    # --- Block 2: TabPFN Zero-Shot ---
    tabpfn_results = block2_tabpfn_zeroshot(
        train_df, target_col=target_col, timestamp_col=timestamp_col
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

    # --- Block 5: AutoGluon Ensemble ---
    autogluon_results = block5_autogluon_ensemble(
        train_df,
        holdout_df,
        target_col=target_col,
        metric_priority=get_metric_priorities(domain).get("primary", "f1"),
        domain=domain,
    )

    # --- Block 6: Unified Summary ---
    summary = block6_unified_summary(
        tabpfn_results=tabpfn_results,
        autogluon_results=autogluon_results,
        cv_metadata={"strategy": cv_strategy, "train_size": len(train_df), "holdout_size": len(holdout_df)},
        routing_decision=routing_decision,
        adaptive_scores=adaptive_scores,
        domain=domain,
    )

    if save_results:
        out_path = Path("anomaly_summary.json")
        out_path.write_text(json.dumps(summary, indent=2, default=str))
        summary["output_path"] = str(out_path.resolve())

    return summary