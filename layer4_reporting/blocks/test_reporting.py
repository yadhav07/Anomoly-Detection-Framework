import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer4_reporting.blocks.html_report_builder import HTMLReportBuilder
from layer4_reporting.blocks.pipeline import ReportingPipeline, run_reporting_pipeline
from layer4_reporting.blocks.shap_explainer import SHAPExplainer
from layer4_reporting.blocks.storytelling_agent import StorytellingAgent


class SHAPExplainerTests(unittest.TestCase):
    def test_variance_fallback_returns_feature_importance(self):
        explainer = SHAPExplainer(["cpu", "latency"])
        explanations = explainer.explain(
            model=None,
            data=[[10, 20], [12, 30], [14, 40]],
        )

        self.assertEqual(explanations["method"], "variance_fallback")
        self.assertEqual(
            [item["feature"] for item in explanations["feature_importance"]],
            ["cpu", "latency"],
        )
        self.assertEqual(explanations["feature_names"], ["cpu", "latency"])
        self.assertGreater(
            explanations["feature_importance"][1]["importance"],
            explanations["feature_importance"][0]["importance"],
        )

    def test_infers_feature_names_for_tabular_data(self):
        explainer = SHAPExplainer()
        explanations = explainer.explain(
            model=None,
            data=[[1, 2, 3], [2, 3, 4]],
        )

        self.assertEqual(
            explanations["feature_names"],
            ["feature_0", "feature_1", "feature_2"],
        )


class StorytellingAgentTests(unittest.TestCase):
    def test_summary_calculates_rate_and_ranks_features(self):
        agent = StorytellingAgent()
        summary = agent.generate_summary(
            {
                "scores": [0.1, 0.8, 0.9, 0.2],
                "predictions": [0, 1, 1, 0],
                "total_rows": 4,
                "threshold": 0.5,
            },
            {
                "feature_importance": [
                    {"feature": "latency", "importance": 0.4},
                    {"feature": "cpu", "importance": 0.8},
                ]
            },
        )

        self.assertEqual(summary["anomaly_count"], 2)
        self.assertEqual(summary["top_features"], ["cpu", "latency"])
        self.assertEqual(summary["anomaly_rate"], 0.5)
        self.assertIn("high", summary["severity"])
        self.assertIn("2 of 4 records", summary["headline"])

    def test_empty_predictions_report_zero_anomalies(self):
        summary = StorytellingAgent().generate_summary(
            {"predictions": [], "scores": [], "total_rows": 0}
        )

        self.assertEqual(summary["anomaly_count"], 0)
        self.assertEqual(summary["anomaly_rate"], 0.0)
        self.assertIn("No feature-level attribution", summary["narrative"])


class HTMLReportBuilderTests(unittest.TestCase):
    def test_build_contains_metrics_and_escapes_text(self):
        report = HTMLReportBuilder().build(
            {
                "scores": [0.1, 0.9],
                "predictions": [0, 1],
                "total_rows": 2,
            },
            explanations={
                "feature_importance": [
                    {"feature": "<cpu>", "importance": 0.75}
                ]
            },
            summary={
                "headline": "1 of 2 records",
                "narrative": "<script>alert('x')</script>",
                "severity": "moderate",
                "anomaly_count": 1,
                "total_rows": 2,
                "anomaly_rate": 0.5,
                "threshold": 0.5,
            },
            title="Test <Report>",
        )

        self.assertIn("<!DOCTYPE html>", report)
        self.assertIn("Test &lt;Report&gt;", report)
        self.assertIn("&lt;cpu&gt;", report)
        self.assertIn("&lt;script&gt;", report)
        self.assertIn("Anomaly", report)

    def test_write_creates_nested_output_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "report.html"
            result = HTMLReportBuilder().write(
                output,
                {"scores": [0.2], "predictions": [0]},
            )

            self.assertTrue(result.exists())
            self.assertIn("Anomaly Detection Report", result.read_text())


class ReportingPipelineTests(unittest.TestCase):
    def test_run_returns_html_summary_and_explanations(self):
        report = ReportingPipeline(["cpu", "latency"]).run(
            {
                "scores": [0.1, 0.9],
                "predictions": [0, 1],
                "total_rows": 2,
                "threshold": 0.5,
            },
            data=[[10, 20], [20, 80]],
        )

        self.assertIn("Executive summary", report["html"])
        self.assertEqual(report["summary"]["anomaly_count"], 1)
        self.assertEqual(
            report["explanations"]["method"],
            "variance_fallback",
        )

    def test_generate_report_writes_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.html"
            report = run_reporting_pipeline(
                {
                    "scores": [0.1, 0.9],
                    "predictions": [0, 1],
                    "total_rows": 2,
                },
                output_path=output,
                data=[[10, 20], [20, 80]],
                feature_names=["cpu", "latency"],
            )

            self.assertEqual(report["output_path"], str(output))
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
