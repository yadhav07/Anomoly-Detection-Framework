"""Build a standalone HTML report for anomaly-detection results."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence


class HTMLReportBuilder:
    """Render anomaly metrics and explanations as a standalone HTML document."""

    def build(
        self,
        results: Mapping[str, Any],
        explanations: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        title: str = "Anomaly Detection Report",
    ) -> str:
        explanations = explanations or {}
        summary = summary or {}
        feature_rows = self._feature_rows(
            explanations.get("feature_importance", [])
        )
        anomaly_rows = self._anomaly_rows(results)

        total_rows = summary.get("total_rows", results.get("total_rows", 0))
        anomaly_count = summary.get(
            "anomaly_count", results.get("anomaly_count", 0)
        )
        anomaly_rate = float(summary.get("anomaly_rate", 0.0))
        threshold = float(summary.get("threshold", results.get("threshold", 0.50)))
        severity = escape(str(summary.get("severity", "not assessed")))
        narrative = escape(
            str(
                summary.get(
                    "narrative",
                    "No narrative summary was generated for this run.",
                )
            )
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    :root {{ --navy:#1f4b99; --blue:#2f80ed; --pink:#e53e65; --ink:#263238;
      --muted:#68768a; --line:#dfe7f1; --paper:#ffffff; --bg:#f4f7fb; }}
    * {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg);
      color:var(--ink); font-family:Inter,Segoe UI,Arial,sans-serif; }}
    .page {{ max-width:1100px; margin:auto; padding:36px 24px 56px; }}
    .header {{ display:flex; align-items:center; gap:14px; margin-bottom:24px; }}
    .shield {{ width:42px; height:42px; border-radius:10px;
      background:linear-gradient(135deg,#4dabf7,#2463d4); }}
    h1 {{ margin:0; color:#2d4f86; font-size:34px; }}
    .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
    .card {{ background:var(--paper); border:1px solid var(--line);
      border-radius:10px; padding:18px; box-shadow:0 2px 8px #1f4b9910; }}
    .metric {{ color:var(--muted); font-size:13px; }} .value {{
      display:block; margin-top:8px; color:var(--navy); font-size:26px; font-weight:700; }}
    .wide {{ grid-column:1/-1; }} h2 {{ color:var(--navy); margin:0 0 14px;
      font-size:20px; }}
    table {{ width:100%; border-collapse:collapse; }}
    th {{ text-align:left; color:var(--muted); border-bottom:1px solid var(--line);
      padding:10px; }} td {{ border-bottom:1px solid #edf1f6; padding:10px;
      font-size:14px; }}
    .badge {{ display:inline-block; border-radius:999px; background:#fff0f3;
      color:#b62f51; padding:5px 9px; font-size:12px; font-weight:700; }}
    .narrative {{ line-height:1.65; }} .footer {{ color:var(--muted);
      text-align:right; margin-top:18px; font-size:12px; }}
    @media (max-width:700px) {{ .grid {{ grid-template-columns:1fr 1fr; }}
      h1 {{ font-size:26px; }} }}
  </style>
</head>
<body>
  <main class="page">
    <header class="header"><div class="shield"></div><h1>{escape(title)}</h1></header>
    <section class="grid">
      <div class="card"><span class="metric">Total records</span>
        <span class="value">{escape(str(total_rows))}</span></div>
      <div class="card"><span class="metric">Anomalies</span>
        <span class="value">{escape(str(anomaly_count))}</span></div>
      <div class="card"><span class="metric">Anomaly rate</span>
        <span class="value">{anomaly_rate:.1%}</span></div>
      <div class="card"><span class="metric">Threshold</span>
        <span class="value">{threshold:.2f}</span></div>
      <div class="card wide"><h2>Executive summary</h2>
        <p class="narrative">{narrative}</p>
        <span class="badge">{severity}</span></div>
      <div class="card wide"><h2>Feature attribution</h2>
        <table><thead><tr><th>Feature</th><th>Importance</th></tr></thead>
        <tbody>{feature_rows or '<tr><td colspan="2">No feature attribution available</td></tr>'}</tbody></table>
      </div>
      <div class="card wide"><h2>Anomaly results</h2>
        <table><thead><tr><th>Row</th><th>Anomaly score</th><th>Status</th></tr></thead>
        <tbody>{anomaly_rows or '<tr><td colspan="3">No result rows available</td></tr>'}</tbody></table>
      </div>
    </section>
    <div class="footer">Layer 4 - Reporting</div>
  </main>
</body>
</html>
"""

    def write(
        self,
        path: str | Path,
        results: Mapping[str, Any],
        explanations: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        title: str = "Anomaly Detection Report",
    ) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            self.build(results, explanations, summary, title),
            encoding="utf-8",
        )
        return output

    @staticmethod
    def _feature_rows(items: Sequence[Mapping[str, Any]]) -> str:
        return "".join(
            "<tr>"
            f"<td>{escape(str(item.get('feature', 'Unknown')))}</td>"
            f"<td>{float(item.get('importance', 0.0)):.6f}</td>"
            "</tr>"
            for item in items
        )

    @staticmethod
    def _anomaly_rows(results: Mapping[str, Any]) -> str:
        scores = results.get("scores", [])
        predictions = results.get("predictions", results.get("anomalies", []))
        if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
            return ""
        rows = []
        for index, score in enumerate(scores[:100]):
            try:
                numeric_score = float(score)
            except (TypeError, ValueError):
                numeric_score = 0.0
            prediction = (
                predictions[index] if index < len(predictions) else False
            )
            status = "Anomaly" if bool(prediction) else "Normal"
            rows.append(
                "<tr>"
                f"<td>{index}</td>"
                f"<td>{numeric_score:.6f}</td>"
                f'<td><span class="badge">{status}</span></td>'
                "</tr>"
            )
        return "".join(rows)
