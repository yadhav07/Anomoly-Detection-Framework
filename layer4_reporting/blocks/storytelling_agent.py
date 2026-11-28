"""Generate concise natural-language summaries for anomaly reports."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


class StorytellingAgent:
    """Turn anomaly metrics and explanations into an executive summary."""

    def generate_summary(
        self,
        results: Mapping[str, Any],
        explanations: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        scores = results.get("scores", [])
        predictions = results.get("predictions", results.get("anomalies", []))
        total_rows = int(results.get("total_rows", len(scores)))
        anomaly_count = int(
            results.get(
                "anomaly_count",
                sum(1 for value in predictions if bool(value)),
            )
        )
        threshold = float(results.get("threshold", 0.50))

        if total_rows:
            anomaly_rate = anomaly_count / total_rows
        else:
            anomaly_rate = 0.0

        top_features = self._top_features(explanations)
        if top_features:
            feature_text = ", ".join(top_features[:3])
            feature_sentence = (
                f"The strongest contributing features were {feature_text}."
            )
        else:
            feature_sentence = (
                "No feature-level attribution was available for this run."
            )

        headline = (
            f"{anomaly_count} of {total_rows} records were flagged "
            f"at a probability threshold of {threshold:.2f}."
        )
        severity = self._severity(anomaly_rate)
        narrative = (
            f"{headline} This represents an anomaly rate of "
            f"{anomaly_rate:.1%}, which is {severity}. "
            f"{feature_sentence}"
        )

        return {
            "headline": headline,
            "narrative": narrative,
            "severity": severity,
            "anomaly_count": anomaly_count,
            "total_rows": total_rows,
            "anomaly_rate": anomaly_rate,
            "threshold": threshold,
            "top_features": top_features,
        }

    @staticmethod
    def _severity(anomaly_rate: float) -> str:
        if anomaly_rate >= 0.20:
            return "high and warrants immediate investigation"
        if anomaly_rate >= 0.05:
            return "moderate and should be reviewed"
        return "low and should continue to be monitored"

    @staticmethod
    def _top_features(
        explanations: Mapping[str, Any] | None,
    ) -> list[str]:
        if not explanations:
            return []
        items = explanations.get("feature_importance", [])
        ranked = sorted(
            items,
            key=lambda item: float(item.get("importance", 0)),
            reverse=True,
        )
        return [str(item["feature"]) for item in ranked if item.get("feature")]
