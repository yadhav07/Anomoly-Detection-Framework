"""Layer 3: Dynamic Agent-Driven Pipeline orchestrating the Model Arena."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .blocks.agent_arena import resolve_task_type, run_dynamic_agent_modelling


def run_pipeline(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    domain: str = "general",
    use_streaming: bool = False,
    save_results: bool = True,
    threshold: Optional[float] = None,
    agent_plan: Optional[Dict[str, Any]] = None,
    eda_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the Layer 3 Agent-driven modelling arena and return a unified summary."""
    from dkb import get_thresholds, load_domain_rules

    load_domain_rules(domain)
    dkb_thresholds = get_thresholds(domain)
    resolved_threshold = float(
        threshold if threshold is not None else dkb_thresholds.get("anomaly_threshold", 0.5)
    )

    summary = run_dynamic_agent_modelling(
        df=df,
        target_col=target_col,
        timestamp_col=timestamp_col,
        group_col=group_col,
        domain=domain,
        use_streaming=use_streaming,
        threshold=resolved_threshold,
        agent_plan=agent_plan,
        eda_report=eda_report,
    )

    if save_results:
        serializable = {k: v for k, v in summary.items() if k != "_champion_estimator"}
        out_path = Path("anomaly_summary.json")
        out_path.write_text(json.dumps(serializable, indent=2, default=str))
        summary["output_path"] = str(out_path.resolve())

    return summary
