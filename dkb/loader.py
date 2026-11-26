"""Loads YAML thresholds, time limits, and metric priorities from domain_rules.yaml."""

import yaml
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent


def load_domain_rules(domain: str = "general") -> dict:
    """Load domain-specific rules from domain_rules.yaml."""
    rules_path = BASE_DIR / "domain_rules.yaml"
    with open(rules_path, "r") as f:
        all_rules = yaml.safe_load(f)
    return all_rules.get(domain, all_rules.get("general", {}))


def get_thresholds(domain: str = "general") -> dict:
    """Get anomaly detection thresholds for a domain."""
    rules = load_domain_rules(domain)
    return {
        "anomaly_threshold": rules.get("anomaly_threshold", 0.5),
        "min_anomaly_ratio": rules.get("min_anomaly_ratio", 0.05),
    }


def get_metric_priorities(domain: str = "general") -> dict:
    """Get metric priorities for a domain (primary/secondary metrics)."""
    rules = load_domain_rules(domain)
    return rules.get("metric_priorities", {"primary": "f1", "secondary": "roc_auc"})