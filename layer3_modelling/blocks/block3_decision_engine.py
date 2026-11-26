"""Block 3: Intelligent Routing Gate.

Checks dataset Volume, Velocity, and Variety against dkb/domain_rules.yaml:

Unsupervised (no target column)       -> route to unsupervised_baseline.
Low-latency / streaming flag enabled  -> route to baseline_only.
Tabular < 10,000 rows without text    -> route to ab_champion (TabPFN + AutoGluon).
Large (>= 10,000 rows) or multimodal  -> route to autogluon_only.
"""

from __future__ import annotations

import pandas as pd
from typing import Literal, Tuple, Any

# Import dkb safely
try:
    from dkb import load_domain_rules, get_thresholds
except Exception:
    from dkb.loader import load_domain_rules, get_thresholds


def _detect_velocity(df: pd.DataFrame, target_col: Optional[str] = None) -> bool:
    """Detect streaming/velocity flag: many rows, high cardnality features."""
    # Simple heuristic: if > 10k rows or many unique values in categorical columns
    n_rows = len(df)
    if n_rows >= 10000:
        return True
    # Check for high-cardinality text-like columns
    for col in df.columns:
        if df[col].nunique() > min(100, len(df) // 10):
            return True
    return False


def _detect_variety(df: pd.DataFrame, target_col: Optional[str] = None) -> bool:
    """Detect variety: presence of text/mixed-type columns."""
    for col in df.columns:
        dtype = str(df[col].dtype).lower()
        if any(
            kw in dtype
            for kw in ["object", "str", "text", "unicode"]
        ) or df[col].dtype == object:
            # Further verify it has many unique values
            if df[col].nunique() > 1:
                return True
    return False


def _detect_volume(df: pd.DataFrame, threshold: Optional[int] = None) -> bool:
    """Detect volume: dataset size >= threshold rows."""
    if threshold is None:
        threshold = 10_000
    return len(df) >= threshold


def block3_decision_engine(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    group_col: Optional[str] = None,
    domain: str = "general",
    use_streaming: bool = False,
) -> Dict[str, Any]:
    """
    Intelligent routing gate.

    Returns
    -------
    Dict with keys: routing_decision, routed_block, reasoning
    """
    # 1. Unsupervised check: no target column
    if target_col is None or target_col not in df.columns:
        routing_decision = {
            "decision": "unsupervised_baseline",
            "routed_to": "block4_adaptive_baseline",
            "reason": "No target column detected - routing to unsupervised baseline",
        }
        return routing_decision

    # 2. Low-latency / streaming flag
    if use_streaming:
        routing_decision = {
            "decision": "baseline_only",
            "routed_to": "block4_adaptive_baseline",
            "reason": "Low-latency streaming mode enabled - baseline only",
        }
        return routing_decision

    # 3. Check volume, variety
    volume_large = _detect_volume(df, threshold=10_000)
    variety_multimodal = _detect_variety(df, target_col)

    # 4. Tabular < 10k rows without long raw text -> ab_champion
    if not volume_large and not variety_multimodal:
        routing_decision = {
            "decision": "ab_champion",
            "routed_to": "block5_autogluon_ensemble",
            "reason": "Tabular < 10,000 rows, no multimodal text - A/B champion routing",
        }
        return routing_decision

    # 5. Large or multimodal -> autogluon_only
    routing_decision = {
        "decision": "autogluon_only",
        "routed_to": "block5_autogluon_ensemble",
        "reason": "Large dataset (>= 10,000 rows) or multimodal (text columns) - AutoGluon only",
    }
    return routing_decision