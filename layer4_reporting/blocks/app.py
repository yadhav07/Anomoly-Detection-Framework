"""Local web UI for the Anomaly Agentic AI Framework reporting pipeline."""

from __future__ import annotations

import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from html_report_builder import HTMLReportBuilder
from shap_explainer import SHAPExplainer
from storytelling_agent import StorytellingAgent


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Anomaly Agentic AI Framework</title>
  <style>
    :root { --blue:#1f63d6; --pink:#f20f67; --line:#e2e7ef; --navy:#263a63;
      --muted:#667085; --bg:#f5f7fb; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,"Segoe UI",Arial,sans-serif; color:#263238;
      background:var(--bg); }
    .shell { display:grid; grid-template-columns:280px minmax(0,1fr); min-height:100vh; }
    .sidebar { background:#fff; border-right:1px solid var(--line); padding:44px 18px 24px;
      position:relative; }
    .main { padding:34px 36px 48px; min-width:0; }
    .brand { display:flex; align-items:center; justify-content:center; gap:12px;
      color:var(--navy); margin-bottom:30px; }
    .shield { width:38px; height:42px; clip-path:polygon(50% 0,92% 18%,84% 68%,50% 100%,16% 68%,8% 18%);
      background:linear-gradient(145deg,#56b8ff,#1776db); border:2px solid #8ed1ff; }
    .brand h1 { margin:0; font-size:27px; letter-spacing:-.5px; }
    .section-title { color:#3d7ab8; font-size:15px; font-weight:700; margin:20px 0 12px; }
    .section-title .folder { margin-right:6px; }
    label.small { display:block; color:#596575; font-size:12px; margin:10px 0 8px; }
    .option { display:flex; gap:8px; align-items:flex-start; padding:5px 0; font-size:12px;
      color:#526070; cursor:pointer; }
    .option input { accent-color:#ef436f; margin-top:1px; }
    .option.active { color:#263238; }
    .option.active span { color:#4e78a5; }
    select, input[type="text"] { width:100%; border:1px solid var(--line); border-radius:7px;
      background:#fff; padding:9px 10px; color:#536172; }
    .domain { margin-top:10px; }
    .collapsible { border:1px solid #edf0f4; border-radius:6px; padding:10px;
      color:#526070; font-size:12px; margin-top:12px; }
    .threshold { width:100%; accent-color:#ef4266; }
    .run { width:100%; border:0; border-radius:7px; background:var(--pink); color:#fff;
      padding:13px 12px; font-weight:700; cursor:pointer; margin-top:14px;
      box-shadow:0 4px 12px #f20f6730; }
    .card { background:#fff; border:1px solid #edf0f4; border-radius:9px;
      box-shadow:0 1px 4px #263a6310; margin-bottom:18px; }
    .preview { overflow:auto; }
    .preview-bar { display:flex; align-items:center; gap:7px; color:#60718c;
      border-bottom:1px solid var(--line); padding:11px 14px; font-size:12px; }
    .chev { color:#276bc4; } .preview-actions { margin-left:auto; color:#7f93a7; }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th { color:#98a3b3; text-align:left; background:#fafbfc; padding:12px 10px;
      border-bottom:1px solid var(--line); white-space:nowrap; }
    td { padding:10px; border-bottom:1px solid #edf1f6; color:#526171; }
    td.num { text-align:right; font-variant-numeric:tabular-nums; }
    tbody tr:nth-child(even) { background:#fcfdff; }
    .status-normal { color:#5d88ad; } .status-anomaly { color:#d83b65; font-weight:700; }
    .preview-meta { color:#8c99a8; font-size:11px; padding:10px 14px; }
    .layer-header { background:linear-gradient(90deg,#edf6ff,#dceaff); color:#2766b3;
      border-radius:8px 8px 0 0; padding:17px 20px; font-size:21px; font-weight:700; }
    .layer-body { padding:15px 18px 18px; }
    .subtitle { color:#8493a5; font-size:12px; margin-bottom:16px; }
    .run-small { border:0; border-radius:7px; background:#eb2a64; color:#fff;
      padding:12px 18px; font-weight:700; cursor:pointer; }
    .result { margin-top:16px; background:#dcecff; color:#4779ba; padding:12px;
      border-radius:7px; font-size:12px; min-height:42px; }
    .metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-bottom:12px; }
    .metric { background:#fff; border:1px solid var(--line); border-radius:8px; padding:13px; }
    .metric span { display:block; color:#8795a7; font-size:11px; }
    .metric strong { display:block; color:#315f9b; font-size:22px; margin-top:4px; }
    @media (max-width:900px) { .shell { grid-template-columns:220px minmax(0,1fr); }
      .main { padding:24px 18px; } .brand h1 { font-size:20px; } }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="section-title"><span class="folder">📁</span>Data Input</div>
      <label class="small">Select data source:</label>
      <label class="option active"><input type="radio" checked><span>Built-in Synthetic Anomaly Dataset</span></label>
      <label class="option"><input type="radio"><span>Upload csv file</span></label>
      <label class="option"><input type="radio"><span>Upload parquet file</span></label>

      <div class="section-title"><span>⏱</span> Framework Layers</div>
      <label class="small">Select a layer:</label>
      <label class="option"><input type="radio"><span>Layer 1: Validation</span></label>
      <label class="option"><input type="radio"><span>Layer 2: Analysis</span></label>
      <label class="option"><input type="radio"><span>Layer 3: Modeling</span></label>
      <label class="option active"><input type="radio" checked><span>Layer 4: Reporting</span></label>
      <label class="option"><input type="radio"><span>Layer 5: Versioning</span></label>

      <div class="collapsible">Generated synthetic dataset with<br><b>500 rows</b>.</div>
      <label class="small">Select DKB Domain:</label>
      <select id="domain" class="domain"><option>general</option><option>manufacturing</option>
        <option>finance</option><option>cybersecurity</option></select>
      <div class="collapsible">› &nbsp; Column Mapping</div>
      <label class="option" style="margin-top:14px"><input type="checkbox"> Low-latency streaming mode</label>
      <label class="small">Anomaly probability threshold:</label>
      <input id="threshold" class="threshold" type="range" min="0" max="1" step="0.01" value="0.50">
      <button class="run" id="sideRun">▶ Generate Reporting Layer</button>
    </aside>
    <main class="main">
      <header class="brand"><div class="shield"></div><h1>Anomaly Agentic AI Framework</h1></header>
      <section class="card preview">
        <div class="preview-bar"><span class="chev">⌄</span> Data Preview
          <div class="preview-actions">◎ &nbsp; ≛ &nbsp; Q &nbsp; ⋮</div></div>
        <div id="table"></div>
        <div class="preview-meta">Shape: 500 rows × 9 columns</div>
      </section>
      <section class="card">
        <div class="layer-header">Layer 4: Reporting - Anomaly Report Pipeline</div>
        <div class="layer-body">
          <div class="subtitle">Generates SHAP feature explanations, an executive anomaly summary, and a standalone HTML report.</div>
          <button class="run-small" id="mainRun">▶ &nbsp; Generate Anomaly Report</button>
          <div id="result" class="result">Click <b>▶ Generate Anomaly Report</b> to start the reporting pipeline.</div>
        </div>
      </section>
    </main>
  </div>
  <script>
    async function loadPreview() {
      const response = await fetch('/api/data');
      const data = await response.json();
      let html = '<table><thead><tr>';
      data.columns.forEach(name => html += '<th>' + name + '</th>');
      html += '</tr></thead><tbody>';
      data.rows.forEach((row, i) => {
        html += '<tr><td>' + i + '</td>';
        row.forEach((value, j) => {
          if (typeof value === 'number') html += '<td class="num">' + value.toFixed(4) + '</td>';
          else html += '<td>' + value + '</td>';
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      document.getElementById('table').innerHTML = html;
    }
    async function runPipeline() {
      const threshold = document.getElementById('threshold').value;
      const result = document.getElementById('result');
      result.textContent = 'Running the reporting pipeline...';
      const response = await fetch('/api/run', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({threshold:Number(threshold)})
      });
      const report = await response.json();
      result.innerHTML = '<div class="metrics">'
        + '<div class="metric"><span>Total records</span><strong>' + report.summary.total_rows + '</strong></div>'
        + '<div class="metric"><span>Anomalies</span><strong>' + report.summary.anomaly_count + '</strong></div>'
        + '<div class="metric"><span>Anomaly rate</span><strong>' + (report.summary.anomaly_rate * 100).toFixed(1) + '%</strong></div>'
        + '</div><b>' + report.summary.headline + '</b><br>' + report.summary.narrative
        + '<br><a href="/report.html" target="_blank">Open full HTML report</a>';
    }
    document.getElementById('mainRun').addEventListener('click', runPipeline);
    document.getElementById('sideRun').addEventListener('click', runPipeline);
    loadPreview();
  </script>
</body>
</html>
"""


def generate_dataset(rows: int = 500) -> tuple[list[str], list[list[object]], list[list[float]], list[int]]:
    columns = [
        "feature_0", "feature_1", "feature_2", "feature_3",
        "feature_4", "target", "timestamp", "text_feature", "device_id",
    ]
    preview: list[list[object]] = []
    features: list[list[float]] = []
    predictions: list[int] = []
    random.seed(42)

    for index in range(rows):
        feature_row = [round(random.gauss(0, 1), 4) for _ in range(5)]
        features.append(feature_row)
        score = sum(abs(value) for value in feature_row) / 5
        prediction = 1 if (index in {9, 19, 34, 51, 87, 120, 244, 390} or score > 1.25) else 0
        predictions.append(prediction)
        if index < 10:
            preview.append([
                *feature_row,
                prediction,
                f"2024-01-{1 + index:02d} 00:00:00",
                "ANOMALY_SIGNAL" if prediction else "sample_text",
                f"device_{index}",
            ])

    return columns, preview, features, predictions


class Handler(BaseHTTPRequestHandler):
    server_version = "AnomalyFramework/1.0"

    def do_HEAD(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html", "/report.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(PAGE)
        elif path == "/api/data":
            columns, preview, _, _ = generate_dataset()
            self._send_json({"columns": [""] + columns, "rows": [[index, *row] for index, row in enumerate(preview)]})
        elif path == "/report.html":
            report_path = Path(__file__).with_name("report.html")
            if report_path.exists():
                self._send_html(report_path.read_text(encoding="utf-8"))
            else:
                self._send_html("<h1>Generate the pipeline first.</h1>", status=404)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except json.JSONDecodeError:
            payload = {}
        threshold = max(0.0, min(1.0, float(payload.get("threshold", 0.5))))
        columns, preview, features, predictions = generate_dataset()
        scores = [sum(abs(value) for value in row) / 5 for row in features]
        threshold_predictions = [
            1 if score >= threshold else 0 for score in scores
        ]
        results = {
            "scores": scores,
            "predictions": threshold_predictions,
            "total_rows": len(scores),
            "threshold": threshold,
            "feature_names": columns[:5],
        }

        explanations = SHAPExplainer(columns[:5]).explain(
            model=None, data=features, feature_names=columns[:5]
        )
        summary = StorytellingAgent().generate_summary(results, explanations)
        report_path = Path(__file__).with_name("report.html")
        HTMLReportBuilder().write(
            report_path,
            results,
            explanations=explanations,
            summary=summary,
            title="Anomaly Detection Report",
        )
        self._send_json({"summary": summary})

    def _send_html(self, content: str, status: int = 200) -> None:
        encoded = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        print("%s - %s" % (self.address_string(), format % args))


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Anomaly Agentic AI Framework running at http://127.0.0.1:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()
