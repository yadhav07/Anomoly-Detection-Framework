"""Streamlit Visual UI (Part 2 Rich Edition) for the Autonomous 5-Layer LangGraph Agent."""

from __future__ import annotations

import html
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from agent_orchestrator import AgentOrchestrator, build_pipeline_graphviz
from layer2_analysis import SmartEDACopilot
from layer5_versioning.blocks.security import mask_dataframe_pii

# Ordered LangGraph nodes for visual pipeline cards
PIPELINE_STAGE_SPECS: list[dict[str, str]] = [
    {"key": "planner", "icon": "🧠", "title": "Supervisor", "subtitle": "DKB + Schema + MD5"},
    {"key": "layer1_validation", "icon": "🛡️", "title": "Layer 1", "subtitle": "Data Validation"},
    {"key": "auto_remediate", "icon": "🧹", "title": "Auto-Clean", "subtitle": "Inf / NaN Fix"},
    {"key": "layer2_analysis", "icon": "🔬", "title": "Layer 2", "subtitle": "EDA + Features"},
    {"key": "feature_gate", "icon": "🚧", "title": "Verify Gate", "subtitle": "Leak / Dup Check"},
    {"key": "repair_features", "icon": "🔧", "title": "Self-Repair", "subtitle": "Agent Loopback"},
    {"key": "layer3_modelling", "icon": "⚙️", "title": "Layer 3", "subtitle": "ML Routing + CV"},
    {"key": "layer4_reporting", "icon": "📝", "title": "Layer 4", "subtitle": "SHAP + HTML"},
    {"key": "layer5_versioning", "icon": "📦", "title": "Layer 5", "subtitle": "MLflow + Drift"},
]

NODE_COLORS: dict[str, str] = {
    "planner": "#6366F1",
    "layer1_validation": "#0EA5E9",
    "auto_remediate": "#F59E0B",
    "layer2_analysis": "#8B5CF6",
    "feature_gate": "#A855F7",
    "repair_features": "#F97316",
    "layer3_modelling": "#10B981",
    "layer4_reporting": "#EC4899",
    "layer5_versioning": "#14B8A6",
}


@st.cache_resource
def get_cached_orchestrator() -> AgentOrchestrator:
    """Cache the compiled LangGraph orchestrator across Streamlit reruns."""
    return AgentOrchestrator()


def _clean_html(raw: str) -> str:
    """Strip leading indentation per line so Markdown never treats HTML as code blocks."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def _inject_agent_ui_css() -> None:
    """Inject scoped CSS for animated pipeline cards, decision feed, and KPI dashboard."""
    css = """
<style>
@keyframes pafPulseGlow {
    0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.45); transform: translateY(0px); }
    50% { box-shadow: 0 0 18px 4px rgba(245, 158, 11, 0.28); transform: translateY(-2px); }
    100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.45); transform: translateY(0px); }
}
@keyframes pafDotBlink {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
}
@keyframes pafSlideIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0px); }
}

.paf-hero {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 48%, #0f172a 100%);
    border: 1px solid rgba(129, 140, 248, 0.35);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    color: #f8fafc;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.18);
}
.paf-hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}
.paf-hero-title {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 0;
    color: #ffffff;
}
.paf-hero-sub {
    margin: 6px 0 0 0;
    font-size: 0.88rem;
    color: #cbd5e1;
    line-height: 1.45;
}
.paf-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.paf-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #e2e8f0;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

.paf-banner {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    background: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 10px;
    padding: 10px 14px;
    margin: 8px 0 12px 0;
    font-size: 0.85rem;
}
.paf-progress-track {
    width: 100%;
    height: 6px;
    background: rgba(148, 163, 184, 0.25);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
}
.paf-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366f1, #10b981);
    transition: width 0.35s ease;
}

.paf-cards-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 11px;
    margin-bottom: 14px;
}
@media (max-width: 900px) {
    .paf-cards-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}
.paf-card {
    border-radius: 12px;
    padding: 11px 12px;
    border: 1.5px solid #cbd5e1;
    background: rgba(248, 250, 252, 0.72);
    transition: transform 0.2s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    position: relative;
    min-height: 98px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.paf-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 4px;
}
.paf-card-icon {
    font-size: 1.15rem;
}
.paf-card-title {
    font-size: 0.86rem;
    font-weight: 700;
    margin-top: 5px;
    color: #0f172a;
}
.paf-card-sub {
    font-size: 0.72rem;
    color: #475569;
    margin-top: 2px;
}
.paf-card-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    font-size: 0.71rem;
    font-weight: 600;
}
.paf-badge {
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.paf-latency {
    color: #334155;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

.paf-status-pending {
    border-style: dashed;
    border-color: #94a3b8;
    background: rgba(241, 245, 249, 0.55);
}
.paf-status-pending .paf-badge { background: #e2e8f0; color: #475569; }

.paf-status-running {
    border-color: #f59e0b;
    background: linear-gradient(145deg, #fffbeb 0%, #fef3c7 100%);
    animation: pafPulseGlow 1.5s infinite ease-in-out;
}
.paf-status-running .paf-badge { background: #f59e0b; color: #ffffff; }
.paf-live-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #ffffff;
    margin-right: 4px;
    animation: pafDotBlink 0.9s infinite;
}

.paf-status-passed {
    border-color: #16a34a;
    background: linear-gradient(145deg, #f0fdf4 0%, #dcfce7 100%);
}
.paf-status-passed .paf-badge { background: #16a34a; color: #ffffff; }

.paf-status-warning, .paf-status-retrying {
    border-color: #ea580c;
    background: linear-gradient(145deg, #fff7ed 0%, #ffedd5 100%);
}
.paf-status-warning .paf-badge, .paf-status-retrying .paf-badge { background: #ea580c; color: #ffffff; }

.paf-status-failed {
    border-color: #dc2626;
    background: linear-gradient(145deg, #fef2f2 0%, #fee2e2 100%);
}
.paf-status-failed .paf-badge { background: #dc2626; color: #ffffff; }

.paf-status-skipped {
    border-style: dashed;
    border-color: #cbd5e1;
    background: rgba(241, 245, 249, 0.38);
    opacity: 0.68;
}
.paf-status-skipped .paf-badge { background: #cbd5e1; color: #475569; }

.paf-timeline {
    max-height: 520px;
    overflow-y: auto;
    padding-right: 6px;
}
.paf-decision-card {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-left: 4px solid #6366f1;
    border-radius: 10px;
    padding: 10px 13px;
    margin-bottom: 9px;
    background: rgba(248, 250, 252, 0.65);
    animation: pafSlideIn 0.25s ease-out;
}
.paf-dec-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 5px;
}
.paf-dec-step {
    font-size: 0.78rem;
    font-weight: 700;
    color: #1e293b;
}
.paf-dec-meta {
    display: flex;
    gap: 6px;
    align-items: center;
}
.paf-chip {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    background: #e0e7ff;
    color: #3730a3;
}
.paf-chip-ms {
    background: #ecfeff;
    color: #155e75;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.paf-dec-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3px;
}
.paf-dec-reason {
    font-size: 0.8rem;
    color: #334155;
    line-height: 1.42;
}

.paf-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 10px;
    margin: 10px 0 14px 0;
}
.paf-kpi-card {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-top: 3px solid #6366f1;
    border-radius: 10px;
    padding: 11px 13px;
    background: rgba(248, 250, 252, 0.7);
}
.paf-kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.paf-kpi-value {
    font-size: 1.25rem;
    font-weight: 800;
    color: #0f172a;
    margin-top: 3px;
}
.paf-kpi-sub {
    font-size: 0.73rem;
    color: #475569;
    margin-top: 2px;
}

@media (prefers-color-scheme: dark) {
    .paf-card { background: rgba(30, 41, 59, 0.78); border-color: #475569; }
    .paf-card-title, .paf-dec-title, .paf-kpi-value { color: #f1f5f9; }
    .paf-card-sub, .paf-latency, .paf-dec-reason, .paf-kpi-sub { color: #cbd5e1; }
    .paf-dec-step { color: #e2e8f0; }
    .paf-decision-card, .paf-kpi-card { background: rgba(30, 41, 59, 0.75); border-color: rgba(148, 163, 184, 0.25); }
    .paf-status-passed { background: rgba(20, 83, 45, 0.45); }
    .paf-status-running { background: rgba(120, 53, 15, 0.5); }
    .paf-status-warning, .paf-status-retrying { background: rgba(124, 45, 18, 0.48); }
    .paf-status-failed { background: rgba(127, 29, 29, 0.5); }
    .paf-status-pending, .paf-status-skipped { background: rgba(15, 23, 42, 0.5); }
}
</style>
"""
    st.markdown(_clean_html(css), unsafe_allow_html=True)


def _render_hero_header(df: pd.DataFrame, domain: str, agent_mode_label: str) -> None:
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    n_num = int(df.select_dtypes(include="number").shape[1])
    raw = f"""
<div class="paf-hero" style="padding: 14px 18px; margin-bottom: 12px;">
    <div class="paf-hero-top">
        <div>
            <div class="paf-hero-title">🤖 Autonomous 5-Layer Agentic AI</div>
            <p class="paf-hero-sub">
                One-click autonomous validation, EDA, self-repairing feature engineering, ML anomaly detection, reporting &amp; drift MLOps.
            </p>
        </div>
        <div class="paf-pill-row">
            <span class="paf-pill">📊 {len(df):,} × {df.shape[1]}</span>
            <span class="paf-pill">🔢 {n_num} Numeric</span>
            <span class="paf-pill">💾 {mem_mb:.2f} MB</span>
            <span class="paf-pill">🧭 {html.escape(str(domain))}</span>
        </div>
    </div>
</div>
"""
    st.markdown(_clean_html(raw), unsafe_allow_html=True)


def _render_execution_banner(state: dict[str, Any] | None, is_running: bool = False) -> str:
    statuses = (state or {}).get("node_statuses") or {}
    decisions = (state or {}).get("agent_decisions") or []
    total_ms = sum(float(d.get("duration_ms", 0.0)) for d in decisions)
    run_id = (state or {}).get("run_id", "ready")
    domain = (state or {}).get("domain", "auto")

    done_states = {"passed", "warning", "failed", "skipped"}
    completed = sum(1 for spec in PIPELINE_STAGE_SPECS if statuses.get(spec["key"]) in done_states)
    pct = int(round((completed / len(PIPELINE_STAGE_SPECS)) * 100)) if statuses else 0
    active_nodes = [spec["title"] for spec in PIPELINE_STAGE_SPECS if statuses.get(spec["key"]) == "running"]

    if is_running and active_nodes:
        status_txt = f"⚡ Executing: <strong>{html.escape(', '.join(active_nodes))}</strong>"
    elif statuses and completed == len(PIPELINE_STAGE_SPECS):
        status_txt = "⚠️ Halted Safely at Layer 1" if (state or {}).get("stopped_early") else "✅ All 5 Layers Completed"
    elif decisions:
        status_txt = f"🔄 Progress: <strong>{completed}/{len(PIPELINE_STAGE_SPECS)}</strong> stages"
    else:
        status_txt = "🕒 Ready — Click <strong>Run Autonomous 5-Layer Agent</strong> to start"

    raw = f"""
<div class="paf-banner">
    <div style="flex: 1 1 280px;">
        <div>{status_txt} &nbsp;|&nbsp; Domain: <code>{html.escape(str(domain))}</code> &nbsp;|&nbsp; Run: <code>{html.escape(str(run_id))}</code></div>
        <div class="paf-progress-track">
            <div class="paf-progress-fill" style="width: {pct}%;"></div>
        </div>
    </div>
    <div style="font-weight:700; font-size:0.86rem;">
        ⏱️ {total_ms:,.1f} ms &nbsp;|&nbsp; {pct}%
    </div>
</div>
"""
    return _clean_html(raw)


def _render_pipeline_cards_html(
    node_statuses: dict[str, str] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> str:
    """Render animated/styled HTML pipeline stage cards with live latency badges."""
    statuses = node_statuses or {}
    latency_by_node: dict[str, float] = {}
    for dec in decisions or []:
        node_key = str(dec.get("node", ""))
        if node_key:
            latency_by_node[node_key] = latency_by_node.get(node_key, 0.0) + float(dec.get("duration_ms", 0.0))

    cards_html: list[str] = ['<div class="paf-cards-grid">']
    for spec in PIPELINE_STAGE_SPECS:
        key = spec["key"]
        st_name = statuses.get(key, "pending")
        if st_name not in {"pending", "running", "passed", "warning", "retrying", "failed", "skipped"}:
            st_name = "pending"
        dot_html = '<span class="paf-live-dot"></span>' if st_name == "running" else ""
        ms_val = latency_by_node.get(key)
        ms_str = f"{ms_val:.1f} ms" if ms_val is not None else ("..." if st_name == "running" else "--")
        cards_html.append(
            f"""
<div class="paf-card paf-status-{st_name}">
    <div>
        <div class="paf-card-head">
            <span class="paf-card-icon">{spec['icon']}</span>
            <span class="paf-badge">{dot_html}{html.escape(st_name)}</span>
        </div>
        <div class="paf-card-title">{html.escape(spec['title'])}</div>
        <div class="paf-card-sub">{html.escape(spec['subtitle'])}</div>
    </div>
    <div class="paf-card-foot">
        <span>Latency</span>
        <span class="paf-latency">{html.escape(ms_str)}</span>
    </div>
</div>
"""
        )
    cards_html.append("</div>")
    return _clean_html("\n".join(cards_html))


def _render_decision_feed(decisions: list[dict[str, Any]]) -> str:
    """Format agent decisions as clean Markdown timeline cards (compatibility helper)."""
    if not decisions:
        return "_Waiting for agent execution..._"
    blocks: list[str] = []
    for item in decisions:
        badge = "🤖 LLM" if item.get("llm_used") else "⚡ Rule Engine"
        blocks.append(
            f"**Step {item['step']} — {item['layer']}** (`{badge}` | `{item['duration_ms']} ms`)  \n"
            f"**Decision:** `{item['decision']}`  \n"
            f"{item['reason']}"
        )
    return "\n\n---\n\n".join(blocks)


def _render_decision_feed_html(decisions: list[dict[str, Any]]) -> str:
    """Render styled scrollable timeline cards for live agent decisions."""
    if not decisions:
        return _clean_html(
            """
<div class="paf-decision-card" style="border-left-color:#94a3b8;">
    <div class="paf-dec-title">Waiting for Agent Execution</div>
    <div class="paf-dec-reason">Click <strong>Run Autonomous 5-Layer Agent</strong> above to stream live Supervisor &amp; Layer decisions here.</div>
</div>
"""
        )

    items_html: list[str] = ['<div class="paf-timeline">']
    for item in reversed(decisions):
        node_key = str(item.get("node", "planner"))
        accent = NODE_COLORS.get(node_key, "#6366F1")
        badge = "🤖 LLM" if item.get("llm_used") else "⚡ Rule Engine"
        step_num = html.escape(str(item.get("step", "?")))
        layer_txt = html.escape(str(item.get("layer", "")))
        decision_txt = html.escape(str(item.get("decision", "")))
        reason_txt = html.escape(str(item.get("reason", "")))
        ms_txt = f"{float(item.get('duration_ms', 0.0)):.2f} ms"

        items_html.append(
            f"""
<div class="paf-decision-card" style="border-left-color: {accent};">
    <div class="paf-dec-header">
        <span class="paf-dec-step">Step {step_num} &bull; {layer_txt}</span>
        <div class="paf-dec-meta">
            <span class="paf-chip">{badge}</span>
            <span class="paf-chip paf-chip-ms">{ms_txt}</span>
        </div>
    </div>
    <div class="paf-dec-title">{decision_txt}</div>
    <div class="paf-dec-reason">{reason_txt}</div>
</div>
"""
        )
    items_html.append("</div>")
    return _clean_html("\n".join(items_html))


def _build_latency_chart(decisions: list[dict[str, Any]]) -> go.Figure:
    """Build a Plotly horizontal bar chart showing live per-step execution latency (ms)."""
    fig = go.Figure()
    if not decisions:
        fig.add_annotation(
            text="Run the Autonomous Agent to view live node latency breakdown",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color="#64748B"),
        )
        fig.update_layout(
            height=250,
            margin=dict(l=16, r=16, t=34, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=dict(text="⏱️ Live Execution Latency (ms)", font=dict(size=14)),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    ordered = list(decisions)
    y_labels = [f"#{d.get('step', i + 1)} {d.get('layer', d.get('node', ''))}" for i, d in enumerate(ordered)]
    x_vals = [round(float(d.get("duration_ms", 0.0)), 2) for d in ordered]
    colors = [NODE_COLORS.get(str(d.get("node", "")), "#6366F1") for d in ordered]
    hover_texts = [
        (
            f"<b>{d.get('layer', '')}</b><br>"
            f"Decision: {d.get('decision', '')}<br>"
            f"Brain: {'LLM' if d.get('llm_used') else 'Rule Engine'}<br>"
            f"Latency: {float(d.get('duration_ms', 0.0)):.2f} ms"
        )
        for d in ordered
    ]

    total_ms = sum(x_vals)
    max_x = max(x_vals) if x_vals else 1.0
    fig.add_trace(
        go.Bar(
            x=x_vals[::-1],
            y=y_labels[::-1],
            orientation="h",
            marker=dict(color=colors[::-1], line=dict(width=0)),
            text=[f"{v:.1f} ms" for v in x_vals[::-1]],
            textposition="outside",
            hovertext=hover_texts[::-1],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=dict(text=f"⏱️ Live Execution Latency — Total: {total_ms:,.1f} ms", font=dict(size=14)),
        height=max(260, 40 * len(ordered) + 85),
        margin=dict(l=10, r=68, t=42, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Duration (ms)",
            range=[0, max_x * 1.24 if max_x > 0 else 10],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.22)",
            zeroline=False,
        ),
        yaxis=dict(automargin=True, showgrid=False),
        showlegend=False,
    )
    return fig


def _build_horizontal_bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    x_title: str,
    color: str = "#6366F1",
) -> go.Figure:
    """Reusable clean horizontal Plotly bar chart."""
    fig = go.Figure(
        go.Bar(
            x=list(values)[::-1],
            y=list(labels)[::-1],
            orientation="h",
            marker_color=color,
            text=[f"{v:.4f}" for v in list(values)[::-1]],
            textposition="outside",
        )
    )
    max_abs = max((abs(v) for v in values), default=1.0)
    min_val = min(values, default=0.0)
    x_min = min_val * 1.25 if min_val < 0 else 0.0
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=max(240, 34 * len(labels) + 80),
        margin=dict(l=10, r=55, t=42, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title=x_title, range=[x_min, max_abs * 1.25 if max_abs > 0 else 1], gridcolor="rgba(148,163,184,0.2)"),
        yaxis=dict(automargin=True),
    )
    return fig


def _render_kpi_strip(state: dict[str, Any]) -> None:
    """Render styled 6-card executive KPI strip."""
    model_res = state.get("pipeline_result") or {}
    l5_sum = state.get("layer5_summary") or {}
    drift_rep = state.get("drift_report") or {}
    decisions = state.get("agent_decisions") or []

    v_status = state.get("validation_status", "-")
    g_status = state.get("gate_status", "-")
    g_attempts = int(state.get("gate_attempts", 0))
    champ = model_res.get("champion_model", "-")
    anomalies = model_res.get("anomaly_count", "-")
    total_ms = sum(float(d.get("duration_ms", 0.0)) for d in decisions)
    if drift_rep:
        drift_label = "Detected" if drift_rep.get("overall_drift_detected") else "Clean"
        drift_sub = f"{len(drift_rep.get('drifted_features', []))}/{drift_rep.get('evaluated_feature_count', 0)} drifted"
    else:
        drift_label = "-"
        drift_sub = "Not evaluated"

    rid = l5_sum.get("mlflow_run_id")
    rid_short = (rid[:8] + "...") if rid else "-"

    task_lbl = str(model_res.get("task_type") or (state.get("modelling_decision") or {}).get("task_type") or "auto")
    cv_lbl = str((state.get("modelling_decision") or {}).get("cv_strategy", "-"))
    kpis = [
        ("Layer 1 Verdict", v_status, f"Domain: {state.get('domain', '-')}", "#0EA5E9"),
        ("Layer 2 Gate", g_status, f"Verification attempts: {g_attempts}", "#8B5CF6"),
        ("Champion Model", champ, f"Task: {task_lbl} | CV: {cv_lbl}", "#10B981"),
        ("Anomalies Flagged", str(anomalies), f"MLflow: {rid_short}", "#F59E0B"),
        ("Total Latency", f"{total_ms:,.1f} ms", f"{len(decisions)} agent steps", "#6366F1"),
        ("Data Drift", drift_label, drift_sub, "#EF4444" if drift_label == "Detected" else "#14B8A6"),
    ]
    cards = ['<div class="paf-kpi-grid">']
    for label, val, sub, color in kpis:
        cards.append(
            f"""
<div class="paf-kpi-card" style="border-top-color:{color};">
    <div class="paf-kpi-label">{html.escape(str(label))}</div>
    <div class="paf-kpi-value">{html.escape(str(val))}</div>
    <div class="paf-kpi-sub">{html.escape(str(sub))}</div>
</div>
"""
        )
    cards.append("</div>")
    st.markdown(_clean_html("\n".join(cards)), unsafe_allow_html=True)


def _sync_session_from_agent(final_state: dict[str, Any], session: Any) -> None:
    """Sync Layer 1-5 outputs into Streamlit session_state for individual layer tabs."""
    session["target_col"] = final_state.get("target_col")
    session["target_cols"] = final_state.get("target_cols") or ([final_state["target_col"]] if final_state.get("target_col") else [])
    session["unsupervised_mode"] = bool(final_state.get("unsupervised_mode", False))
    session["timestamp_col"] = final_state.get("timestamp_col")
    session["group_col"] = final_state.get("group_col")
    if final_state.get("validation_report"):
        session["layer1_report"] = final_state["validation_report"]
    if final_state.get("eda_report"):
        session["eda_report"] = final_state["eda_report"]
    if final_state.get("pipeline_result"):
        session["pipeline_result"] = final_state["pipeline_result"]
    if final_state.get("layer5_summary"):
        session["layer5_summary"] = final_state["layer5_summary"]
    if final_state.get("drift_report"):
        session["layer5_drift_report"] = final_state["drift_report"]

    lc = session.setdefault("layer_complete", {})
    if final_state.get("validation_status") in ("PASS", "WARNING"):
        lc["layer1"] = True
    if not final_state.get("stopped_early"):
        lc["layer2"] = True
        lc["layer3"] = True
        lc["layer4"] = True
        lc["layer5"] = True


def render_eda_copilot_panel(
    df: pd.DataFrame,
    target_col: str | None = None,
    agent_mode: str = "rule_based",
    llm_model: str | None = None,
    api_key: str | None = None,
    key_prefix: str = "eda_copilot",
) -> None:
    """Render the interactive PandasAI-style Natural Language EDA Copilot."""
    with st.container(border=True):
        st.markdown("### 💬 PandasAI EDA Copilot (Ask Your Dataset)")
        st.caption(
            "Ask natural-language questions (like PandasAI `df.chat(...)`) to explore outliers, correlations, distributions, "
            "or relationships — works instantly offline or via your Gemini / Ollama brain."
        )

        quick_prompts = [
            ("📊 Summarize Dataset", "Summarize this dataset"),
            ("📌 Top Outliers", "Which columns have the most outliers?"),
            ("🔗 Correlations", "Show top correlations with target"),
            ("❓ Missing Values", "Check missing values across columns"),
        ]
        q_cols = st.columns(len(quick_prompts))
        selected_quick: str | None = None
        for idx, (label, prompt_text) in enumerate(quick_prompts):
            if q_cols[idx].button(label, key=f"{key_prefix}_quick_{idx}"):
                selected_quick = prompt_text

        in_col, btn_col = st.columns([4.0, 1.1])
        with in_col:
            user_query = st.text_input(
                "Ask an EDA question",
                placeholder="e.g. Plot feature_1 vs feature_2, or Top 10 highest feature_1 rows",
                label_visibility="collapsed",
                key=f"{key_prefix}_query_input",
            )
        with btn_col:
            ask_clicked = st.button("🚀 Ask Copilot", type="primary", key=f"{key_prefix}_ask_btn")

        active_query = selected_quick or (user_query.strip() if ask_clicked and user_query.strip() else None)
        state_key = f"{key_prefix}_last_result"
        if active_query:
            mode_val = agent_mode if agent_mode in ("rule_based", "ollama", "gemini") else "rule_based"
            copilot = SmartEDACopilot(
                df=df,
                target_col=target_col,
                agent_mode=mode_val,  # type: ignore[arg-type]
                llm_model=llm_model,
                api_key=api_key,
            )
            st.session_state[state_key] = {
                "query": active_query,
                **copilot.chat(active_query),
            }

        res = st.session_state.get(state_key)
        if res:
            st.markdown(f"**Question:** _{res.get('query', '')}_ &nbsp;|&nbsp; **Engine:** `{res.get('engine', '')}`")
            st.info(res.get("answer", ""))
            if res.get("figure") is not None:
                st.plotly_chart(res["figure"], width="stretch", key=f"{key_prefix}_plotly_out")
            tbl = res.get("table")
            if isinstance(tbl, pd.DataFrame) and not tbl.empty:
                st.dataframe(tbl, width="stretch", hide_index=True)
            if res.get("code"):
                with st.expander("View Executed Pandas Code"):
                    st.code(res["code"], language="python")


def render_validation_report_details(
    df: pd.DataFrame,
    v_rep: dict[str, Any],
    key_prefix: str = "l1_report",
) -> None:
    """Render rich Layer 1 LLM understanding, target config, decision explanations, and report export."""
    if not v_rep:
        return

    llm_st = v_rep.get("llm_status") or {}
    if llm_st:
        if llm_st.get("llm_used"):
            st.success(
                f"🤖 **LLM Validation Active** (`{llm_st.get('provider')}` / `{llm_st.get('model')}`) — "
                f"{llm_st.get('status_message', 'LLM reasoning applied.')}"
            )
        else:
            st.warning(
                f"⚡ **Deterministic Fallback Mode** (`{llm_st.get('provider', 'rule_based')}`) — "
                f"{llm_st.get('status_message', 'LLM unavailable; Python-only checks executed.')}"
            )

    understanding = v_rep.get("dataset_understanding") or {}
    if understanding:
        with st.expander("🧠 Dataset Understanding & Column Interpretation", expanded=True):
            src_badge = "🤖 LLM" if understanding.get("source") == "llm" else "⚡ Deterministic Fallback"
            st.markdown(f"**Source:** `{src_badge}` &nbsp;|&nbsp; **Domain Guess:** `{understanding.get('domain_guess', 'general')}`")
            st.info(understanding.get("human_summary") or understanding.get("dataset_purpose") or "")
            if understanding.get("potential_quality_issues"):
                st.markdown("**Potential Quality Issues Identified:**")
                for issue in understanding["potential_quality_issues"]:
                    st.markdown(f"- {issue}")
            if understanding.get("suspicious_or_irrelevant_columns"):
                st.markdown("**Suspicious / Irrelevant Columns:**")
                st.dataframe(pd.DataFrame(understanding["suspicious_or_irrelevant_columns"]), width="stretch", hide_index=True)
            interps = understanding.get("column_interpretations") or []
            if interps:
                st.dataframe(pd.DataFrame(interps), width="stretch", hide_index=True)

    suggested = v_rep.get("suggested_targets") or {}
    t_cfg = v_rep.get("target_configuration") or {}
    if suggested or t_cfg:
        with st.expander("🎯 Target Identification & Configuration", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Configuration Type", str(t_cfg.get("config_type", "unsupervised")).title())
            sel_cols = t_cfg.get("target_cols") or []
            c2.metric("Selected Targets", ", ".join(sel_cols) if sel_cols else "None (Unsupervised)")
            c3.metric("Manual Override", "Yes" if t_cfg.get("manual_override") else "No (Auto)")
            if t_cfg.get("consequences"):
                st.info(f"**Configuration Impact:** {t_cfg['consequences']}")
            if suggested.get("overall_reasoning"):
                st.caption(f"**Target Identification Reasoning ({suggested.get('source', 'unknown')}):** {suggested['overall_reasoning']}")
            if suggested.get("suggested_targets"):
                st.markdown("**Suggested Candidate Targets:**")
                st.dataframe(pd.DataFrame(suggested["suggested_targets"]), width="stretch", hide_index=True)
            if suggested.get("non_target_columns"):
                st.markdown("**Columns Excluded as Targets:**")
                st.dataframe(pd.DataFrame(suggested["non_target_columns"]), width="stretch", hide_index=True)

    findings = v_rep.get("validation_findings") or []
    if findings:
        with st.expander(f"🔍 Validation Findings & Beginner Explanations ({len(findings)})", expanded=True):
            for f in findings:
                sev = str(f.get("severity", "observation")).lower()
                icon = "🔴 ERROR" if sev == "error" else ("🟠 WARNING" if sev == "warning" else "🔵 OBSERVATION")
                src = "🤖 LLM+Python" if "llm" in str(f.get("source", "")) else "🐍 Python Check"
                st.markdown(f"**{icon}** — **{f.get('title', 'Finding')}** (`{src}` | Cols: `{', '.join(f.get('affected_columns') or ['dataset'])}`)")
                st.markdown(
                    f"- **What was detected:** {f.get('what_was_detected', '-')}\n"
                    f"- **Why it was detected:** {f.get('why_detected', '-')}\n"
                    f"- **Why it matters:** {f.get('why_it_matters', '-')}\n"
                    f"- **Evidence:** `{f.get('evidence', {})}`\n"
                    f"- **Recommended action:** {f.get('recommended_action', '-')}\n"
                    f"- **If ignored:** {f.get('if_ignored', '-')}"
                )
                st.divider()

    clean_exec = v_rep.get("cleaning_execution") or {}
    if clean_exec and (clean_exec.get("applied_actions") or clean_exec.get("rejected_actions") or clean_exec.get("pending_actions")):
        with st.expander("🧹 Cleaning Actions Audit (Original Preserved)", expanded=False):
            st.caption(
                f"Original Preserved: `{clean_exec.get('original_preserved', True)}` | "
                f"Shape: `{clean_exec.get('before_shape')}` -> `{clean_exec.get('after_shape')}` | "
                f"Records/Values Affected: `{clean_exec.get('total_records_or_values_affected', 0)}`"
            )
            for label, key in (
                ("Applied (Approved)", "applied_actions"),
                ("Rejected", "rejected_actions"),
                ("Pending Approval", "pending_actions"),
                ("Failed", "failed_actions"),
            ):
                items = clean_exec.get(key) or []
                if items:
                    st.markdown(f"**{label} ({len(items)}):**")
                    st.dataframe(pd.DataFrame(items), width="stretch", hide_index=True)

    full_rep = v_rep.get("validation_report") or v_rep
    try:
        from layer1_validation import validation_report_to_json

        rep_json = validation_report_to_json(full_rep)
        st.download_button(
            "📥 Download Layer 1 Validation Report (.json)",
            data=rep_json,
            file_name="layer1_validation_report.json",
            mime="application/json",
            key=f"{key_prefix}_dl_json",
        )
    except Exception:
        pass


def render_agent_layer_1(df: pd.DataFrame, state: dict[str, Any]) -> None:
    """Render clean Layer 1: Validation results from an Autonomous Agent run."""
    v_rep = state.get("validation_report") or {}
    strat = state.get("strategy_plan") or {}
    profile = v_rep.get("data_profile") or {}
    t_cols = state.get("target_cols") or v_rep.get("target_cols") or ([state["target_col"]] if state.get("target_col") else [])

    c_v1, c_v2, c_v3, c_v4 = st.columns(4)
    c_v1.metric("Verdict", str(state.get("validation_status", "-")))
    c_v2.metric("Resolved Domain", str(state.get("domain", "-")))
    c_v3.metric("Target Column(s)", ", ".join(t_cols) if t_cols else "Unlabeled")
    c_v4.metric("Missing Ratio", f"{float(profile.get('missing_ratio', 0.0)):.2%}")

    c_v5, c_v6, c_v7, c_v8 = st.columns(4)
    c_v5.metric("Rows Validated", f"{int(profile.get('row_count', len(df))):,}")
    c_v6.metric("Columns Checked", str(profile.get("column_count", df.shape[1])))
    c_v7.metric("Detected Target Type", str(v_rep.get("detected_target_type", "-")).title())
    c_v8.metric("Timestamp / Group", f"{state.get('timestamp_col') or '-'} / {state.get('group_col') or '-'}")

    if strat:
        st.info(
            f"**Supervisor Strategy Plan:** Pathway=`{strat.get('recommended_pathway')}`, "
            f"CV=`{strat.get('recommended_cv')}` — {strat.get('rationale')}"
        )
    if state.get("remediation_notes"):
        st.success(f"**Auto-Remediate Agent:** {'; '.join(state['remediation_notes'])}")
    if v_rep.get("errors"):
        st.error(f"Errors: {'; '.join(map(str, v_rep['errors']))}")
    if v_rep.get("warnings"):
        st.warning(f"Warnings: {'; '.join(map(str, v_rep['warnings']))}")

    render_validation_report_details(df, v_rep, key_prefix="agent_layer1")

    col_types = profile.get("column_types") or {str(df.columns[i]): str(df.iloc[:, i].dtype) for i in range(df.shape[1])}
    schema_rows = []
    for col_name, dtype_str in col_types.items():
        if col_name in df.columns:
            col_obj = df[col_name].iloc[:, 0] if isinstance(df[col_name], pd.DataFrame) else df[col_name]
            miss_cnt = int(col_obj.isna().sum())
            uniq_cnt = int(col_obj.nunique(dropna=True))
        else:
            miss_cnt = 0
            uniq_cnt = 0
        role = (
            "🎯 Target"
            if col_name in t_cols or col_name == state.get("target_col")
            else ("⏱️ Timestamp" if col_name == state.get("timestamp_col") else ("🆔 Group/ID" if col_name == state.get("group_col") else "Feature"))
        )
        schema_rows.append(
            {
                "Column": col_name,
                "Role": role,
                "Data Type": dtype_str,
                "Missing Count": miss_cnt,
                "Missing %": f"{(miss_cnt / max(len(df), 1)) * 100:.1f}%",
                "Unique Values": uniq_cnt,
                "Status": "✅ Clean" if miss_cnt == 0 else "⚠️ Imputed/Warn",
            }
        )
    if schema_rows:
        st.markdown("**📋 Schema & Column Quality Summary**")
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)


def render_agent_layer_2(df: pd.DataFrame, state: dict[str, Any]) -> None:
    """Render clean Layer 2: EDA, Verification Gate & PandasAI Copilot from an Agent run."""
    planned = state.get("planned_features") or []
    gate = state.get("gate_result") or {}
    eda = state.get("eda_report") or {}
    eda_prof = eda.get("profile") or {}
    eda_sum = eda.get("eda_summary") or {}
    outlier_info = eda.get("outliers") or {}

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Rows Analyzed", f"{int(eda_prof.get('row_count', len(df))):,}")
    e2.metric("Numeric Features", str(eda_sum.get("numeric_columns", 0)))
    e3.metric("Categorical Features", str(eda_sum.get("categorical_columns", 0)))
    e4.metric("Total IQR Outliers", f"{int(outlier_info.get('summary', 0)):,}")

    col_l2_a, col_l2_b = st.columns(2)
    with col_l2_a:
        st.markdown("**🧬 Agent Engineered Feature Plan**")
        if planned:
            plan_df = pd.DataFrame(planned)[
                [c for c in ("name", "operation", "expression", "reason") if c in pd.DataFrame(planned).columns]
            ]
            plan_df.columns = [c.title() for c in plan_df.columns]
            st.dataframe(plan_df, width="stretch", hide_index=True)
        else:
            st.info("No engineered features planned.")
    with col_l2_b:
        st.markdown(f"**🚧 Feature Verification Gate (`{gate.get('status', '-')}` | Attempts: {state.get('gate_attempts', 0)})**")
        if gate.get("checks"):
            checks_df = pd.DataFrame(gate["checks"])
            checks_df.columns = [c.title() for c in checks_df.columns]
            st.dataframe(checks_df, width="stretch", hide_index=True)

    col_profiles = eda_prof.get("column_profiles") or {}
    outlier_counts = outlier_info.get("outlier_counts") or {}
    if col_profiles:
        stat_rows = []
        for col_name, info in col_profiles.items():
            stat_rows.append(
                {
                    "Column": col_name,
                    "Type": info.get("dtype", "-"),
                    "Missing": info.get("missing_count", 0),
                    "Unique": info.get("unique_count", 0),
                    "Min": round(info["min"], 3) if info.get("min") is not None else "-",
                    "Mean": round(info["mean"], 3) if info.get("mean") is not None else "-",
                    "Median": round(info["median"], 3) if info.get("median") is not None else "-",
                    "Max": round(info["max"], 3) if info.get("max") is not None else "-",
                    "Std": round(info["std"], 3) if info.get("std") is not None else "-",
                    "Outliers": outlier_counts.get(col_name, 0),
                }
            )
        st.markdown("**📊 Exploratory Column Statistics**")
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    top_corr = (eda.get("correlations") or {}).get("top_correlated", [])
    top_corr_gen = (eda.get("correlations") or {}).get("top_correlated_general", [])
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        if top_corr:
            labels = [str(item[0]) for item in top_corr[:10]]
            vals = [float(item[1]) for item in top_corr[:10]]
            st.plotly_chart(
                _build_horizontal_bar_chart(labels, vals, "🔗 Top Correlations with Target", "Correlation", "#8B5CF6"),
                width="stretch",
                key="sidebar_l2_corr_chart",
            )
        elif top_corr_gen:
            labels = [f"{a} × {b}" for a, b, _ in top_corr_gen[:8]]
            vals = [float(v) for _, _, v in top_corr_gen[:8]]
            st.plotly_chart(
                _build_horizontal_bar_chart(labels, vals, "🔗 Top Feature-Pair Correlations", "Correlation", "#8B5CF6"),
                width="stretch",
                key="sidebar_l2_corr_chart_gen",
            )
    with col_c2:
        if outlier_counts:
            sorted_out = sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            st.plotly_chart(
                _build_horizontal_bar_chart(
                    [str(k) for k, _ in sorted_out],
                    [float(v) for _, v in sorted_out],
                    "📌 IQR Outliers per Numeric Column",
                    "Outlier Count",
                    "#F59E0B",
                ),
                width="stretch",
                key="sidebar_l2_outlier_chart",
            )

    st.divider()
    render_eda_copilot_panel(
        df=state.get("df_engineered") if state.get("df_engineered") is not None else df,
        target_col=state.get("target_col"),
        agent_mode=str(state.get("agent_mode", "rule_based")),
        llm_model=state.get("llm_model"),
        api_key=state.get("api_key"),
        key_prefix="agent_tab_l2",
    )


def render_agent_layer_3(df: pd.DataFrame, state: dict[str, Any]) -> None:
    """Render Agent-driven Layer 3: Task plan, Model Arena leaderboard, metrics & predictions export."""
    model_res = state.get("pipeline_result") or {}
    if not model_res:
        st.info("Modelling skipped because pipeline stopped early.")
        return

    md = state.get("modelling_decision") or {}
    m_plan = model_res.get("modelling_plan") or state.get("modelling_plan") or {}
    task_type = str(model_res.get("task_type") or md.get("task_type") or "auto").upper()
    eval_metrics = model_res.get("evaluation_metrics", {})
    ab = model_res.get("ab_comparison") or {}
    ab_text = (
        f" | **Champion:** `{ab.get('champion')}` ({ab.get('primary_metric')}={ab.get('champion_score')})"
        if ab.get("champion")
        else ""
    )
    st.info(
        f"**Detected Task:** `{task_type}` | **CV:** `{md.get('cv_strategy', 'N/A')}`{ab_text}"
        + (f"\n\n**Agent Strategy:** {m_plan.get('reasoning')}" if m_plan.get("reasoning") else "")
    )

    if eval_metrics:
        m_cols = st.columns(min(4, max(1, len(eval_metrics))))
        for idx, (mk, mv) in enumerate(list(eval_metrics.items())[:4]):
            fmt_val = f"{mv:.4f}" if isinstance(mv, float) else str(mv)
            m_cols[idx].metric(str(mk).upper(), fmt_val)

    leaderboard = model_res.get("leaderboard") or []
    if leaderboard:
        with st.container(border=True):
            st.markdown("**🏆 Dynamic Agent Model Arena Leaderboard**")
            st.dataframe(pd.DataFrame(leaderboard), width="stretch", hide_index=True)

    col_l3_a, col_l3_b = st.columns(2)
    with col_l3_a:
        fi = model_res.get("feature_importance", {})
        if fi:
            sorted_fi = sorted(fi.items(), key=lambda x: abs(float(x[1])), reverse=True)[:12]
            st.plotly_chart(
                _build_horizontal_bar_chart(
                    [str(k) for k, _ in sorted_fi],
                    [float(v) for _, v in sorted_fi],
                    "🎯 Feature Importance (Top 12)",
                    "Importance",
                    "#10B981",
                ),
                width="stretch",
                key="sidebar_l3_fi_chart",
            )
    with col_l3_b:
        scores = model_res.get("anomaly_scores", [])
        if task_type == "REGRESSION" and model_res.get("predictions_raw") and model_res.get("target_col") in df.columns:
            t_col = model_res["target_col"]
            y_act = pd.to_numeric(df[t_col], errors="coerce").iloc[:250].tolist()
            y_prd = list(model_res["predictions_raw"][:250])
            r_fig = go.Figure()
            r_fig.add_trace(go.Scatter(y=y_act, mode="lines", name="Actual", line=dict(color="#38BDF8", width=2)))
            r_fig.add_trace(go.Scatter(y=y_prd, mode="lines", name="Predicted", line=dict(color="#10B981", width=2, dash="dot")))
            r_fig.update_layout(
                title=dict(text=f"📈 Actual vs Predicted ({t_col}, First 250 Rows)", font=dict(size=14)),
                height=300,
                margin=dict(l=10, r=16, t=42, b=24),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Sample Index",
                yaxis_title=str(t_col),
            )
            st.plotly_chart(r_fig, width="stretch", key="sidebar_l3_reg_chart")
        elif scores:
            s_fig = go.Figure()
            s_fig.add_trace(
                go.Scatter(
                    y=list(scores[:250]),
                    mode="lines",
                    name="Anomaly Score",
                    line=dict(color="#6366F1", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(99,102,241,0.12)",
                )
            )
            thr = float(model_res.get("threshold", state.get("threshold", 0.5)))
            s_fig.add_hline(y=thr, line_dash="dash", line_color="#EF4444", annotation_text=f"Threshold {thr:.2f}")
            s_fig.update_layout(
                title=dict(text="📈 Anomaly Score Stream (First 250 Rows)", font=dict(size=14)),
                height=300,
                margin=dict(l=10, r=16, t=42, b=24),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Sample Index",
                yaxis_title="Score",
            )
            st.plotly_chart(s_fig, width="stretch", key="sidebar_l3_score_chart")

    scores_full = model_res.get("scores", model_res.get("anomaly_scores", []))
    df_eng = state.get("df_engineered") if state.get("df_engineered") is not None else df
    if isinstance(df_eng, pd.DataFrame) and len(scores_full) == len(df_eng):
        thr_val = float(model_res.get("threshold", 0.5))
        preview_df = df_eng.copy()
        raw_preds = model_res.get("predictions_raw")
        if isinstance(raw_preds, list) and len(raw_preds) == len(preview_df):
            preview_df["_predicted"] = raw_preds
        preview_df["_anomaly_score"] = scores_full
        preview_df["_is_anomaly"] = preview_df["_anomaly_score"] > thr_val
        flagged = preview_df[preview_df["_is_anomaly"]].sort_values("_anomaly_score", ascending=False)
        flagged_masked, _ = mask_dataframe_pii(flagged.head(20))

        h_col1, h_col2 = st.columns([2.5, 1.2])
        with h_col1:
            rec_label = "Residual Outliers / Anomalies" if task_type == "REGRESSION" else "Flagged Anomalous Records"
            st.markdown(f"**🚨 Top {rec_label} ({len(flagged)} total above threshold {thr_val:.2f}):**")
        with h_col2:
            st.download_button(
                "📥 Download Scored Dataset (.csv)",
                data=preview_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_predictions.csv",
                mime="text/csv",
                key="btn_download_scored_csv",
            )

        if len(flagged_masked) > 0:
            st.dataframe(flagged_masked, width="stretch", hide_index=True)
        else:
            st.success("No records exceeded the anomaly threshold.")


def render_agent_layer_4(state: dict[str, Any]) -> None:
    """Render clean Layer 4: Executive narrative & downloadable HTML report."""
    rep_out = state.get("reporting_result") or {}
    if not rep_out:
        st.info("Reporting skipped.")
        return

    rep_sum = rep_out.get("summary")
    if isinstance(rep_sum, dict):
        st.markdown("**AI / Code-Verified Executive Summary:**")
        st.info(f"**{rep_sum.get('headline', '')}**\n\n{rep_sum.get('narrative', '')}")
    elif rep_sum:
        st.markdown("**AI / Code-Verified Summary:**")
        st.info(str(rep_sum))

    html_str = rep_out.get("html", "")
    if html_str:
        st.download_button(
            "💾 Download Layer 4 HTML Report",
            data=html_str,
            file_name="autonomous_agent_report.html",
            mime="text/html",
            key="sidebar_l4_download_html",
        )
        with st.expander("Preview Interactive HTML Report", expanded=True):
            components.html(html_str, height=550, scrolling=True)


def render_agent_layer_5(state: dict[str, Any]) -> None:
    """Render clean Layer 5: Security, Checkpoints, Feature Store & Drift Advisor."""
    l5_sum = state.get("layer5_summary") or {}
    drift_rep = state.get("drift_report") or {}

    c5_a, c5_b, c5_c = st.columns(3)
    c5_a.metric("Dataset MD5", str(l5_sum.get("dataset_md5", "-"))[:14] + "...")
    c5_b.metric("Masked PII Cols", str(len(l5_sum.get("masked_columns", []))))
    c5_c.metric("Locked Checkpoints", str(len(l5_sum.get("completed_stages", []))))

    st.markdown(f"**Full MD5 Fingerprint:** `{l5_sum.get('dataset_md5', '-')}`")
    if l5_sum.get("tracking_uri"):
        st.code(f"mlflow ui --backend-store-uri {l5_sum['tracking_uri']}", language="powershell")

    col_l5_1, col_l5_2 = st.columns(2)
    with col_l5_1:
        stages = l5_sum.get("completed_stages") or []
        if stages:
            st.markdown("**💾 Crash-Safe Checkpoints**")
            ckpt_df = pd.DataFrame([{"Stage": s, "Integrity": "🔒 Read-Only Locked"} for s in stages])
            st.dataframe(ckpt_df, width="stretch", hide_index=True)
    with col_l5_2:
        masked_cols = l5_sum.get("masked_columns") or []
        masked_prev = l5_sum.get("masked_preview_df")
        st.markdown(f"**🛡️ PII Security Guard ({len(masked_cols)} column(s) masked)**")
        if isinstance(masked_prev, pd.DataFrame) and not masked_prev.empty:
            st.dataframe(masked_prev.head(6), width="stretch", hide_index=True)
        else:
            st.info("No PII columns detected in uploaded dataset.")

    reg_feats = l5_sum.get("registered_features") or []
    if reg_feats:
        st.markdown("**🧬 Registered Features in Feature Store**")
        clean_reg = []
        for item in reg_feats:
            nan_r = item.get("nan_rules") or {}
            scale_r = item.get("scaling_factors") or {}
            clean_reg.append(
                {
                    "Feature": item.get("name", "-"),
                    "Version": item.get("version", "-"),
                    "Definition": item.get("definition", "-"),
                    "Dependencies": ", ".join(item.get("dependencies") or []),
                    "NaN Strategy": nan_r.get("strategy", "-") if isinstance(nan_r, dict) else str(nan_r),
                    "Scaling": scale_r.get("method", "-") if isinstance(scale_r, dict) else str(scale_r),
                }
            )
        st.dataframe(pd.DataFrame(clean_reg), width="stretch", hide_index=True)

    if drift_rep and drift_rep.get("feature_results"):
        st.markdown(f"**Drift Check (70/30 Split) — Overall Drift Detected: `{drift_rep.get('overall_drift_detected')}`**")
        drift_adv = state.get("drift_action_plan") or {}
        if drift_adv:
            st.info(
                f"**Drift Advisor (`{drift_adv.get('severity')}`):** "
                f"{drift_adv.get('recommended_action')} — {drift_adv.get('explanation')}"
            )
        rows = [
            {
                "Feature": k,
                "Test": v.get("test"),
                "p-value": round(v["p_value"], 6) if v.get("p_value") is not None else None,
                "PSI": round(v["psi"], 4),
                "Drifted": v.get("drifted"),
            }
            for k, v in drift_rep["feature_results"].items()
        ]
        col_d1, col_d2 = st.columns([1.1, 1.0])
        with col_d1:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with col_d2:
            st.plotly_chart(
                _build_horizontal_bar_chart(
                    [r["Feature"] for r in rows],
                    [float(r["PSI"]) for r in rows],
                    "📉 Feature PSI Drift Magnitude",
                    "PSI",
                    "#EF4444" if drift_rep.get("overall_drift_detected") else "#14B8A6",
                ),
                width="stretch",
                key="sidebar_l5_psi_chart",
            )


def render_agent_orchestrator_ui(df: pd.DataFrame, session: Any) -> None:
    """Render a calm, streamlined visual dashboard for the Autonomous 5-Layer Agent."""
    _inject_agent_ui_css()
    orchestrator = get_cached_orchestrator()

    # Compact Control Bar + Collapsible Options & Preview
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.35, 1.05, 1.35])
        with c1:
            agent_choice = st.selectbox(
                "Agent Decision Brain",
                [
                    "Deterministic Rule Agent (Instant)",
                    "Local LLM (Ollama)",
                    "Google Gemini LLM",
                ],
                key="agent_brain_choice",
            )
        with c2:
            domain_opts = ["auto", "general", "finance_fraud", "iot_streaming"]
            cur_dom = session.get("domain", "auto")
            domain = st.selectbox(
                "DKB Domain",
                domain_opts,
                index=domain_opts.index(cur_dom) if cur_dom in domain_opts else 0,
                key="agent_domain_choice",
            )
            if domain != "auto":
                session["domain"] = domain
        with c3:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            run_clicked = st.button(
                "🤖 Run Autonomous 5-Layer Agent",
                type="primary",
                key="btn_run_autonomous_agent",
            )

        llm_model: str | None = None
        api_key: str | None = None
        if agent_choice == "Local LLM (Ollama)":
            agent_mode = "ollama"
            llm_model = st.text_input("Ollama Model Name", value="llama3.2", key="agent_ollama_model")
        elif agent_choice == "Google Gemini LLM":
            agent_mode = "gemini"
            c_m, c_k = st.columns(2)
            with c_m:
                llm_model = st.text_input("Gemini Model", value="gemini-2.5-flash", key="agent_gemini_model")
            with c_k:
                api_key = st.text_input(
                    "Gemini API Key (Free at aistudio.google.com/apikey)",
                    type="password",
                    value=os.environ.get("GEMINI_API_KEY", ""),
                    help="Get a free Gemini API key from Google AI Studio (aistudio.google.com/apikey).",
                    key="agent_gemini_key",
                )
        else:
            agent_mode = "rule_based"

        with st.expander("⚙️ Advanced Options & Dataset Preview", expanded=False):
            opt1, opt2, opt3 = st.columns([1.0, 1.0, 1.4])
            with opt1:
                use_streaming = st.checkbox(
                    "Streaming Mode (Low Latency)",
                    value=bool(session.get("use_streaming", False)),
                    key="agent_streaming_chk",
                )
                session["use_streaming"] = use_streaming
            with opt2:
                simulate_bad_feature = st.checkbox(
                    "🧪 Demo Gate Self-Repair",
                    value=False,
                    help="Injects a leaked/bad feature in Layer 2 to demo Verification Gate self-repair.",
                    key="agent_sim_bad_feat",
                )
            with opt3:
                target_mode_choice = st.selectbox(
                    "Target Configuration",
                    options=["Auto-Detect (Agent Decides)", "Manual Multi-Target Selection", "None (Force Unsupervised)"],
                    index=0,
                    key="agent_target_mode",
                )
                manual_target_cols: list[str] = []
                if target_mode_choice == "Manual Multi-Target Selection":
                    manual_target_cols = st.multiselect(
                        "Select Target Column(s)",
                        options=[str(c) for c in df.columns],
                        default=[c for c in (session.get("target_cols") or []) if c in df.columns],
                        key="agent_target_multiselect",
                    )
            preview_head, detected_pii = mask_dataframe_pii(df.head(5))
            if detected_pii:
                st.caption(f"🔒 Auto-masked PII in preview: {', '.join(detected_pii)}")
            st.dataframe(preview_head, width="stretch", hide_index=True)

    _render_hero_header(df, domain, agent_choice)

    # Live Telemetry Strip (Execution Banner + Animated Pipeline Cards)
    banner_placeholder = st.empty()
    cards_placeholder = st.empty()

    # Clean 2-tab workspace so main screen stays calm & uncluttered
    tab_flow, tab_trace = st.tabs(["🗺️ Live Workflow Flowchart", "⏱️ Execution Latency & Decision Trace"])
    with tab_flow:
        with st.container(border=True):
            graph_placeholder = st.empty()
    with tab_trace:
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            with st.container(border=True):
                latency_placeholder = st.empty()
        with col_right:
            with st.container(border=True):
                st.markdown("**📜 Live Agent Decision Timeline**")
                feed_placeholder = st.empty()

    if run_clicked:
        if target_mode_choice == "Auto-Detect (Agent Decides)":
            resolved_target_arg = session.get("target_col") or None
            resolved_target_cols = session.get("target_cols") or None
            is_unsup = bool(session.get("unsupervised_mode", False))
        elif target_mode_choice == "None (Force Unsupervised)":
            resolved_target_arg = "__UNSUPERVISED__"
            resolved_target_cols = []
            is_unsup = True
        else:
            resolved_target_cols = manual_target_cols
            resolved_target_arg = manual_target_cols[0] if manual_target_cols else "__UNSUPERVISED__"
            is_unsup = len(manual_target_cols) == 0

        initial_state = orchestrator.build_initial_state(
            df=df,
            dataset_name=f"ui_{domain}_dataset",
            target_col=resolved_target_arg,
            target_cols=resolved_target_cols,
            unsupervised_mode=is_unsup,
            timestamp_col=session.get("timestamp_col") or None,
            group_col=session.get("group_col") or None,
            domain=domain,
            use_streaming=use_streaming,
            threshold=float(session.get("threshold", 0.5)),
            agent_mode=agent_mode,  # type: ignore[arg-type]
            llm_model=llm_model,
            api_key=api_key,
            simulate_bad_feature=simulate_bad_feature,
            approved_cleaning_ids=session.get("approved_cleaning_ids"),
            rejected_cleaning_ids=session.get("rejected_cleaning_ids"),
        )

        banner_placeholder.markdown(_render_execution_banner(initial_state, is_running=True), unsafe_allow_html=True)
        cards_placeholder.markdown(
            _render_pipeline_cards_html(initial_state.get("node_statuses"), []),
            unsafe_allow_html=True,
        )
        graph_placeholder.graphviz_chart(
            build_pipeline_graphviz(initial_state.get("node_statuses")),
            width="stretch",
            height=360,
        )
        latency_placeholder.plotly_chart(
            _build_latency_chart([]),
            width="stretch",
            key="live_latency_init",
        )
        feed_placeholder.markdown(_render_decision_feed_html([]), unsafe_allow_html=True)

        final_state = dict(initial_state)
        step_counter = 0
        for _, updated_state in orchestrator.stream_run(initial_state):
            step_counter += 1
            final_state = dict(updated_state)
            decisions = final_state.get("agent_decisions", [])
            statuses = final_state.get("node_statuses")

            banner_placeholder.markdown(_render_execution_banner(final_state, is_running=True), unsafe_allow_html=True)
            cards_placeholder.markdown(
                _render_pipeline_cards_html(statuses, decisions),
                unsafe_allow_html=True,
            )
            graph_placeholder.graphviz_chart(
                build_pipeline_graphviz(
                    statuses,
                    final_state.get("modelling_decision"),
                    int(final_state.get("gate_attempts", 0)),
                ),
                width="stretch",
                height=360,
            )
            latency_placeholder.plotly_chart(
                _build_latency_chart(decisions),
                width="stretch",
                key=f"live_latency_step_{step_counter}",
            )
            feed_placeholder.markdown(
                _render_decision_feed_html(decisions),
                unsafe_allow_html=True,
            )

        banner_placeholder.markdown(_render_execution_banner(final_state, is_running=False), unsafe_allow_html=True)
        session["agent_final_state"] = final_state
        _sync_session_from_agent(final_state, session)
        if final_state.get("stopped_early"):
            st.error("Pipeline halted cleanly at Layer 1 Validation Gate.")
        else:
            st.success("✅ Autonomous 5-Layer Agent completed all layers!")
    else:
        existing = session.get("agent_final_state")
        if existing:
            decisions = existing.get("agent_decisions", [])
            statuses = existing.get("node_statuses")
            banner_placeholder.markdown(_render_execution_banner(existing, is_running=False), unsafe_allow_html=True)
            cards_placeholder.markdown(_render_pipeline_cards_html(statuses, decisions), unsafe_allow_html=True)
            graph_placeholder.graphviz_chart(
                build_pipeline_graphviz(
                    statuses,
                    existing.get("modelling_decision"),
                    int(existing.get("gate_attempts", 0)),
                ),
                width="stretch",
                height=360,
            )
            latency_placeholder.plotly_chart(_build_latency_chart(decisions), width="stretch", key="idle_latency_existing")
            feed_placeholder.markdown(_render_decision_feed_html(decisions), unsafe_allow_html=True)
        else:
            banner_placeholder.markdown(_render_execution_banner(None, is_running=False), unsafe_allow_html=True)
            cards_placeholder.markdown(_render_pipeline_cards_html(), unsafe_allow_html=True)
            graph_placeholder.graphviz_chart(build_pipeline_graphviz(), width="stretch", height=360)
            latency_placeholder.plotly_chart(_build_latency_chart([]), width="stretch", key="idle_latency_empty")
            feed_placeholder.markdown(_render_decision_feed_html([]), unsafe_allow_html=True)

    # Compact Executive Summary only (detailed Layer 1-5 views live in the Sidebar!)
    state = session.get("agent_final_state")
    if not state:
        return

    st.divider()
    st.subheader("📊 Execution Summary")
    _render_kpi_strip(state)
    st.info("👉 Select **Layer 1 → Layer 5** in the **left sidebar** to inspect detailed results, PandasAI EDA Copilot, anomaly exports, HTML report, and drift charts.")
