"""Reporting pipeline for anomaly-detection model outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .html_report_builder import HTMLReportBuilder
    from .shap_explainer import SHAPExplainer
    from .storytelling_agent import StorytellingAgent
except ImportError:
    from html_report_builder import HTMLReportBuilder
    from shap_explainer import SHAPExplainer
    from storytelling_agent import StorytellingAgent


class ReportingPipeline:
    """Coordinate explanation, narrative, and HTML report generation."""

    def __init__(
        self,
        feature_names: Sequence[str] | None = None,
        title: str = "Anomaly Detection Report",
    ) -> None:
        self.explainer = SHAPExplainer(feature_names)
        self.storytelling_agent = StorytellingAgent()
        self.report_builder = HTMLReportBuilder()
        self.title = title

    def run(
        self,
        results: Mapping[str, Any],
        model: Any = None,
        data: Any = None,
        feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        names = list(feature_names or results.get("feature_names", []))
        if model is not None and data is not None:
            explanations = self.explainer.explain(model, data, names)
        else:
            explanations = self.explainer._format_feature_fallback(data, names)

        summary = self.storytelling_agent.generate_summary(
            results, explanations
        )
        html = self.report_builder.build(
            results,
            explanations=explanations,
            summary=summary,
            title=self.title,
        )
        return {
            "html": html,
            "summary": summary,
            "explanations": explanations,
        }

    def generate_report(
        self,
        output_path: str | Path,
        results: Mapping[str, Any],
        model: Any = None,
        data: Any = None,
        feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        report = self.run(
            results,
            model=model,
            data=data,
            feature_names=feature_names,
        )
        report["output_path"] = str(
            self.report_builder.write(
                output_path,
                results,
                explanations=report["explanations"],
                summary=report["summary"],
                title=self.title,
            )
        )
        return report


def run_reporting_pipeline(
    results: Mapping[str, Any],
    output_path: str | Path | None = None,
    model: Any = None,
    data: Any = None,
    feature_names: Sequence[str] | None = None,
    title: str = "Anomaly Detection Report",
) -> dict[str, Any]:
    pipeline = ReportingPipeline(feature_names=feature_names, title=title)
    if output_path:
        return pipeline.generate_report(
            output_path,
            results,
            model=model,
            data=data,
            feature_names=feature_names,
        )
    return pipeline.run(
        results,
        model=model,
        data=data,
        feature_names=feature_names,
    )
