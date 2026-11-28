"""Layer 4: Reporting.

Anomaly-detection reporting package providing HTML reports, SHAP explanations,
storytelling, and pipeline coordination.
"""

from __future__ import annotations

import os


def get_module_info() -> dict:
    """Get module information for Layer 4."""
    return {
        "name": "Reporting",
        "version": "1.0.0",
        "description": "Generates reports, dashboards, and export formats (PDF, HTML, Excel)",
        "functions": ["build_report", "ReportingPipeline", "run_reporting_pipeline"],
    }