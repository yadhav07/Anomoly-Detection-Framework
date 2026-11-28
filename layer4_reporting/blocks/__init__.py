"""Layer 4: Reporting blocks.

Anomaly-detection reporting package providing SHAP explanations,
storytelling, and HTML report building blocks.
"""

from .html_report_builder import HTMLReportBuilder
from .pipeline import ReportingPipeline, run_reporting_pipeline
from .shap_explainer import SHAPExplainer
from .storytelling_agent import StorytellingAgent


__all__ = [
    "HTMLReportBuilder",
    "ReportingPipeline",
    "SHAPExplainer",
    "StorytellingAgent",
    "run_reporting_pipeline",
]