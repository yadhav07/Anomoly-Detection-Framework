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
    """Inject scoped Daylight Alabaster SaaS CSS for crisp white cards, stepper, and Bento KPIs."""
    css = """
<style>
@keyframes pafPulseGlow {
    0% { box-shadow: 0 0 0 0 rgba(79, 70, 229, 0.28); }
    50% { box-shadow: 0 0 0 5px rgba(79, 70, 229, 0.10); }
    100% { box-shadow: 0 0 0 0 rgba(79, 70, 229, 0.28); }
}
@keyframes pafDotBlink {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
}
@keyframes pafSlideIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0px); }
}

.paf-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 100%);
    border: 1px solid #E2E8F0;
    border-left: 4px solid #4F46E5;
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    color: #0F172A;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}
.paf-hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}
.paf-hero-title {
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: #0F172A;
}
.paf-hero-sub {
    margin: 3px 0 0 0;
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.45;
}
.paf-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.paf-pill {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    color: #334155;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
}

.paf-banner {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 10px 14px;
    margin: 0 0 10px 0;
    font-size: 0.81rem;
    color: #1E293B;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.paf-progress-track {
    width: 100%;
    height: 6px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 7px;
}
.paf-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4F46E5, #10B981);
    transition: width 0.35s ease;
}

/* 5-Layer Executive Stepper */
.paf-stepper {
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.paf-step-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    padding: 10px 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
.paf-step-left {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    flex: 1 1 220px;
    min-width: 190px;
}
.paf-step-num {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 800;
    flex-shrink: 0;
}
.paf-step-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.25;
}
.paf-step-sub {
    font-size: 0.74rem;
    color: #64748B;
    margin-top: 2px;
}
.paf-step-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
}
.paf-step-subchip {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #475569;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.67rem;
    font-weight: 600;
}

/* Light cards grid (kept compatible) */
.paf-cards-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
}
@media (max-width: 680px) {
    .paf-cards-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.paf-card {
    border-radius: 12px;
    padding: 12px 14px;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    min-height: 88px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.paf-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
}
.paf-card-icon { font-size: 1.05rem; }
.paf-card-title { font-size: 0.87rem; font-weight: 700; margin-top: 5px; color: #0F172A; }
.paf-card-sub { font-size: 0.72rem; color: #64748B; margin-top: 2px; }
.paf-card-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    font-size: 0.70rem;
    font-weight: 600;
    color: #64748B;
}
.paf-badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.64rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.paf-latency {
    color: #475569;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.73rem;
}

.paf-status-pending { border-style: dashed; border-color: #CBD5E1; background: #F8FAFC; }
.paf-status-pending .paf-badge { background: #F1F5F9; color: #64748B; border: 1px solid #CBD5E1; }
.paf-status-pending .paf-step-num { background: #F1F5F9; color: #64748B; border: 1px solid #CBD5E1; }

.paf-status-running { border-color: #6366F1; background: #EEF2FF; animation: pafPulseGlow 1.5s infinite ease-in-out; }
.paf-status-running .paf-badge { background: #EEF2FF; color: #4338CA; border: 1px solid #C7D2FE; }
.paf-status-running .paf-step-num { background: #4F46E5; color: #FFFFFF; }
.paf-live-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #4F46E5;
    margin-right: 4px;
    animation: pafDotBlink 0.9s infinite;
}

.paf-status-passed { border-color: #A7F3D0; background: #FFFFFF; }
.paf-status-passed .paf-badge { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.paf-status-passed .paf-step-num { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }

.paf-status-warning, .paf-status-retrying { border-color: #FDE68A; background: #FFFDF7; }
.paf-status-warning .paf-badge, .paf-status-retrying .paf-badge { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.paf-status-warning .paf-step-num, .paf-status-retrying .paf-step-num { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }

.paf-status-failed { border-color: #FECACA; background: #FFFBFB; }
.paf-status-failed .paf-badge { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.paf-status-failed .paf-step-num { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }

.paf-status-skipped { border-style: dashed; border-color: #E2E8F0; background: #F8FAFC; opacity: 0.72; }
.paf-status-skipped .paf-badge { background: #F1F5F9; color: #64748B; border: 1px solid #E2E8F0; }
.paf-status-skipped .paf-step-num { background: #F1F5F9; color: #64748B; }

.paf-timeline {
    max-height: 490px;
    overflow-y: auto;
    padding-right: 6px;
}
.paf-decision-card {
    border: 1px solid #E2E8F0;
    border-left: 3px solid #4F46E5;
    border-radius: 10px;
    padding: 11px 13px;
    margin-bottom: 9px;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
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
    font-size: 0.76rem;
    font-weight: 700;
    color: #334155;
}
.paf-dec-meta {
    display: flex;
    gap: 6px;
    align-items: center;
}
.paf-chip {
    font-size: 0.67rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
}
.paf-chip-ms {
    background: #ECFDF5;
    color: #047857;
    border-color: #A7F3D0;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
.paf-dec-title {
    font-size: 0.87rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 3px;
}
.paf-dec-reason {
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.45;
}

/* Crisp White Bento KPI Cards */
.paf-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin: 8px 0 14px 0;
}
.paf-kpi-card {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px;
    background: #FFFFFF;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.paf-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.paf-kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #64748B;
    line-height: 1.3;
}
.paf-kpi-pill {
    font-size: 0.64rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
}
.paf-kpi-value {
    font-size: clamp(1.02rem, 1.32vw, 1.34rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: #0F172A;
    margin-top: 7px;
    line-height: 1.22;
    overflow-wrap: break-word;
    word-break: normal;
}
.paf-kpi-sub {
    font-size: 0.72rem;
    color: #64748B;
    margin-top: 5px;
    line-height: 1.35;
}

/* Light Callout Alerts */
.paf-callout {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 12px 15px;
    margin: 8px 0 14px 0;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.paf-callout-icon {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.84rem;
    font-weight: 700;
    flex-shrink: 0;
    margin-top: 1px;
}
.paf-callout-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 2px;
}
.paf-callout-body {
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.48;
}

.paf-finding-card {
    border: 1px solid #E2E8F0;
    border-left: 3px solid #0284C7;
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 10px;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.paf-finding-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 0.86rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 6px;
}
.paf-finding-body {
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.48;
}
</style>
"""
    st.markdown(_clean_html(css), unsafe_allow_html=True)


def _render_callout(title: str, body: str, tone: str = "info") -> None:
    """Render a compact light-mode bordered Alert callout."""
    tones = {
        "info": ("#EEF2FF", "#4338CA", "#C7D2FE", "⚡"),
        "success": ("#ECFDF5", "#047857", "#A7F3D0", "✓"),
        "warning": ("#FFFBEB", "#B45309", "#FDE68A", "!"),
        "danger": ("#FEF2F2", "#B91C1C", "#FECACA", "✕"),
    }
    bg, fg, bd, ico = tones.get(tone, tones["info"])
    raw = (
        f'<div class="paf-callout" style="border-color:{bd};">'
        f'<div class="paf-callout-icon" style="background:{bg};color:{fg};border:1px solid {bd};">{ico}</div>'
        f'<div style="min-width:0;">'
        f'<div class="paf-callout-title">{html.escape(str(title))}</div>'
        f'<div class="paf-callout-body">{html.escape(str(body))}</div>'
        f'</div></div>'
    )
    st.markdown(_clean_html(raw), unsafe_allow_html=True)


def _render_metric_tiles(
    items: list[tuple[Any, ...]],
    min_width: int = 175,
    columns: int | None = None,
) -> None:
    """Render crisp light-mode Bento KPI tiles with semantic tinted status pills."""
    if not items:
        return
    grid_tpl = (
        f"repeat({int(columns)},minmax(0,1fr))"
        if columns
        else f"repeat(auto-fit,minmax({int(min_width)}px,1fr))"
    )
    cards = [f'<div class="paf-kpi-grid" style="grid-template-columns:{grid_tpl};">']
    for item in items:
        label = item[0]
        val = item[1]
        sub = item[2] if len(item) >= 3 else ""
        val_upper = str(val).upper()
        val_tokens = set(val_upper.replace("-", " ").replace("_", " ").split())
        if val_tokens & {"FAIL", "FAILED", "ERROR", "HIGH"}:
            pill_bg, pill_bd, pill_fg, badge_txt = "#FEF2F2", "#FECACA", "#B91C1C", "ALERT"
        elif val_tokens & {"WARN", "WARNING", "MODERATE"}:
            pill_bg, pill_bd, pill_fg, badge_txt = "#FFFBEB", "#FDE68A", "#B45309", "CHECK"
        elif val_tokens & {"PASS", "PASSED", "LOW", "STABLE", "1.0", "1.0000", "CLEAN"}:
            pill_bg, pill_bd, pill_fg, badge_txt = "#ECFDF5", "#A7F3D0", "#047857", "OPTIMAL"
        else:
            pill_bg, pill_bd, pill_fg, badge_txt = "#EEF2FF", "#C7D2FE", "#4338CA", "LIVE"
        pill_html = (
            f'<span class="paf-kpi-pill" style="background:{pill_bg};border:1px solid {pill_bd};color:{pill_fg};">{badge_txt}</span>'
        )
        sub_html = f'<div class="paf-kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
        cards.append(
            f'<div class="paf-kpi-card">'
            f'<div class="paf-kpi-top"><span class="paf-kpi-label">{html.escape(str(label))}</span>{pill_html}</div>'
            f'<div class="paf-kpi-value">{html.escape(str(val))}</div>'
            f'{sub_html}</div>'
        )
    cards.append("</div>")
    st.markdown(_clean_html("\n".join(cards)), unsafe_allow_html=True)


def _render_hero_header(df: pd.DataFrame, domain: str, agent_mode_label: str) -> None:
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    n_num = int(df.select_dtypes(include="number").shape[1])
    miss_pct = float(df.isna().sum().sum() / max(df.shape[0] * df.shape[1], 1) * 100.0)
    raw = f"""
<div class="paf-hero">
    <div class="paf-hero-top">
        <div>
            <div class="paf-hero-title">Predictive Analysis Framework · 5-Layer Studio</div>
            <p class="paf-hero-sub">
                Automated validation, PandasAI EDA, self-repairing feature gate, dynamic Model Arena &amp; drift MLOps.
            </p>
        </div>
        <div class="paf-pill-row">
            <span class="paf-pill">📊 {len(df):,} × {df.shape[1]}</span>
            <span class="paf-pill">🔢 {n_num} Numeric</span>
            <span class="paf-pill">🩺 {miss_pct:.1f}% Missing</span>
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
        status_txt = "🕒 Ready — Select configuration &amp; click <strong>Run Autonomous 5-Layer Pipeline</strong>"

    raw = f"""
<div class="paf-banner">
    <div style="flex: 1 1 260px;">
        <div>{status_txt} &nbsp;|&nbsp; Domain: <code>{html.escape(str(domain))}</code> &nbsp;|&nbsp; Run: <code>{html.escape(str(run_id))}</code></div>
        <div class="paf-progress-track">
            <div class="paf-progress-fill" style="width: {pct}%;"></div>
        </div>
    </div>
    <div class="paf-mono" style="font-weight:700; font-size:0.82rem; color:#0F172A;">
        ⏱️ {total_ms:,.1f} ms &nbsp;|&nbsp; {pct}%
    </div>
</div>
"""
    return _clean_html(raw)


def _render_executive_stepper_html(
    node_statuses: dict[str, str] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> str:
    """Render a clean 5-Layer Executive Stepper collapsing 9 internal nodes into 5 readable stages."""
    statuses = node_statuses or {}
    latency_by_node: dict[str, float] = {}
    for dec in decisions or []:
        node_key = str(dec.get("node", ""))
        if node_key:
            latency_by_node[node_key] = latency_by_node.get(node_key, 0.0) + float(dec.get("duration_ms", 0.0))

    groups = [
        ("1", "Layer 1 · Schema & Validation", "DKB Domain + Target Detection + Auto-Clean", ["planner", "layer1_validation", "auto_remediate"], [("Auto-Clean", "auto_remediate")]),
        ("2", "Layer 2 · EDA & Feature Gate", "Statistical EDA + PandasAI + Leak/Inf Verification", ["layer2_analysis", "feature_gate", "repair_features"], [("Verify Gate", "feature_gate"), ("Self-Repair", "repair_features")]),
        ("3", "Layer 3 · Dynamic Model Arena", "Cross-Validation + Leaderboard + Scoring", ["layer3_modelling"], []),
        ("4", "Layer 4 · Executive Reporting", "Feature Attribution + Interactive HTML Brief", ["layer4_reporting"], []),
        ("5", "Layer 5 · MLOps & Drift Advisor", "MLflow Tracking + Checkpoints + KS/PSI Drift", ["layer5_versioning"], []),
    ]

    rows: list[str] = ['<div class="paf-stepper">']
    for num, title, desc, node_keys, sub_badges in groups:
        st_vals = [statuses.get(k, "pending") for k in node_keys]
        if "running" in st_vals:
            grp_state = "running"
        elif "failed" in st_vals:
            grp_state = "failed"
        elif "warning" in st_vals or "retrying" in st_vals:
            grp_state = "warning"
        elif any(s == "passed" for s in st_vals):
            grp_state = "passed"
        elif all(s == "skipped" for s in st_vals):
            grp_state = "skipped"
        else:
            grp_state = "pending"

        num_glyph = "✓" if grp_state == "passed" else ("!" if grp_state in ("warning", "failed") else num)
        ms_sum = sum(latency_by_node.get(k, 0.0) for k in node_keys)
        has_ms = any(k in latency_by_node for k in node_keys)
        ms_txt = f"{ms_sum:,.1f} ms" if has_ms else ("..." if grp_state == "running" else "--")
        dot_html = '<span class="paf-live-dot"></span>' if grp_state == "running" else ""

        chips_html = "".join(
            f'<span class="paf-step-subchip">{html.escape(lbl)}: {html.escape(statuses.get(sk, "pending"))}</span>'
            for lbl, sk in sub_badges
            if statuses.get(sk) in ("passed", "warning", "failed", "running")
        )
        chips_row = (
            f'<div style="display:flex;flex-wrap:wrap;gap:5px;margin-top:5px;">{chips_html}</div>'
            if chips_html
            else ""
        )
        rows.append(
            f'<div class="paf-step-row paf-status-{grp_state}">'
            f'<div class="paf-step-left">'
            f'<div class="paf-step-num">{num_glyph}</div>'
            f'<div style="min-width:0;">'
            f'<div class="paf-step-title">{html.escape(title)}</div>'
            f'<div class="paf-step-sub">{html.escape(desc)}</div>'
            f'{chips_row}</div></div>'
            f'<div class="paf-step-right">'
            f'<span class="paf-latency">{html.escape(ms_txt)}</span>'
            f'<span class="paf-badge">{dot_html}{html.escape(grp_state)}</span>'
            f'</div></div>'
        )
    rows.append("</div>")
    return _clean_html("\n".join(rows))


def _jump_to_layer_cb(target_layer: str) -> None:
    st.session_state["_pending_layer_nav"] = target_layer


def _render_headline_kpis(state: dict[str, Any] | None) -> None:
    """Render an immediate 4-card headline KPI row directly under Split Studio."""
    if not state:
        _render_metric_tiles(
            [
                ("Validation Status", "Pending", "Awaiting run"),
                ("Champion Model", "--", "Dynamic CV arena"),
                ("Anomalies Flagged", "--", "Above threshold"),
                ("Drift Monitor", "--", "Old vs New 70/30"),
            ],
            min_width=210,
        )
        return
    model_res = state.get("pipeline_result") or {}
    drift_rep = state.get("drift_report") or {}
    champ = str(model_res.get("champion_model") or "-")
    anomalies = str(model_res.get("anomaly_count", "-"))
    task_lbl = str(model_res.get("task_type") or (state.get("modelling_decision") or {}).get("task_type") or "auto")
    drift_lbl = "Detected" if drift_rep.get("overall_drift_detected") else ("Clean" if drift_rep else "-")
    drift_sub = (
        f"{len(drift_rep.get('drifted_features', []))}/{drift_rep.get('evaluated_feature_count', 0)} drifted"
        if drift_rep
        else "Not evaluated"
    )
    _render_metric_tiles(
        [
            ("Validation Verdict", str(state.get("validation_status", "-")), f"Domain: {state.get('domain', '-')}"),
            ("Champion Model", champ, f"Task: {task_lbl}"),
            ("Anomalies Flagged", anomalies, f"Gate: {state.get('gate_status', '-')}"),
            ("Data Drift Status", drift_lbl, drift_sub),
        ],
        min_width=210,
    )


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
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#1E293B"),
            title=dict(text="⏱️ Live Execution Latency (ms)", font=dict(size=14, color="#0F172A")),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    ordered = list(decisions)
    y_labels = [f"#{d.get('step', i + 1)} {d.get('layer', d.get('node', ''))}" for i, d in enumerate(ordered)]
    x_vals = [round(float(d.get("duration_ms", 0.0)), 2) for d in ordered]
    colors = [NODE_COLORS.get(str(d.get("node", "")), "#4F46E5") for d in ordered]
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
        title=dict(text=f"⏱️ Live Execution Latency — Total: {total_ms:,.1f} ms", font=dict(size=14, color="#0F172A")),
        height=max(260, 40 * len(ordered) + 85),
        margin=dict(l=10, r=72, t=42, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B"),
        xaxis=dict(
            title="Duration (ms)",
            range=[0, max_x * 1.28 if max_x > 0 else 10],
            nticks=3,
            showgrid=True,
            gridcolor="#E2E8F0",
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
    color: str = "#4F46E5",
) -> go.Figure:
    """Reusable light-theme horizontal Plotly bar chart without label clipping."""
    short_labels = [
        (lbl[:17] + "…") if len(lbl) > 18 else lbl
        for lbl in labels
    ]
    min_val = min(values, default=0.0)
    txt_pos = "none" if min_val < 0 else "outside"
    fig = go.Figure(
        go.Bar(
            x=list(values)[::-1],
            y=short_labels[::-1],
            orientation="h",
            marker=dict(color=color, line=dict(width=0)),
            text=[f"{v:.4f}" for v in list(values)[::-1]],
            textposition=txt_pos,
            cliponaxis=False,
            hovertext=[f"<b>{lbl}</b>: {val:.4f}" for lbl, val in zip(labels[::-1], values[::-1])],
            hoverinfo="text",
        )
    )
    max_abs = max((abs(v) for v in values), default=1.0)
    x_min = min_val * 1.22 if min_val < 0 else 0.0
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#0F172A")),
        height=max(250, 34 * len(labels) + 84),
        margin=dict(l=118, r=66, t=42, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B"),
        xaxis=dict(
            title=x_title,
            range=[x_min, max_abs * 1.38 if max_abs > 0 else 1],
            nticks=3,
            gridcolor="#E2E8F0",
            zeroline=True,
            zerolinecolor="#CBD5E1",
        ),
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
    _render_metric_tiles(kpis, columns=3)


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
        selected_quick: str | None = None
        for row_start in (0, 2):
            q_cols = st.columns(2)
            for col_idx in range(2):
                p_idx = row_start + col_idx
                label, prompt_text = quick_prompts[p_idx]
                if q_cols[col_idx].button(label, key=f"{key_prefix}_quick_{p_idx}", width="stretch"):
                    selected_quick = prompt_text

        in_col, btn_col, clr_col = st.columns([3.0, 1.35, 1.0])
        with in_col:
            user_query = st.text_input(
                "Ask an EDA question",
                placeholder="e.g. Plot feature_1 vs feature_2, or Top 10 highest rows",
                label_visibility="collapsed",
                key=f"{key_prefix}_query_input",
            )
        with btn_col:
            ask_clicked = st.button("🚀 Ask Copilot", type="primary", key=f"{key_prefix}_ask_btn")
        with clr_col:
            clear_clicked = st.button("🧹 Clear", key=f"{key_prefix}_clear_btn")

        hist_key = f"{key_prefix}_history"
        state_key = f"{key_prefix}_last_result"
        if clear_clicked:
            st.session_state[hist_key] = []
            st.session_state.pop(state_key, None)

        active_query = selected_quick or (user_query.strip() if ask_clicked and user_query.strip() else None)
        if active_query:
            mode_val = agent_mode if agent_mode in ("rule_based", "ollama", "gemini") else "rule_based"
            copilot = SmartEDACopilot(
                df=df,
                target_col=target_col,
                agent_mode=mode_val,  # type: ignore[arg-type]
                llm_model=llm_model,
                api_key=api_key,
            )
            result_item = {"query": active_query, **copilot.chat(active_query)}
            st.session_state[state_key] = result_item
            history = list(st.session_state.get(hist_key) or [])
            history.append(result_item)
            st.session_state[hist_key] = history[-8:]

        history = list(st.session_state.get(hist_key) or [])
        if not history and st.session_state.get(state_key):
            history = [st.session_state[state_key]]

        if not history:
            st.caption("💡 Click any quick prompt above or ask a question about outliers, correlations, distributions, or top rows.")
            return

        for msg_idx, res in enumerate(history):
            with st.chat_message("user"):
                st.markdown(f"**{res.get('query', '')}**")
            with st.chat_message("assistant"):
                st.caption(f"Engine: `{res.get('engine', 'rule_based')}`")
                st.markdown(res.get("answer", ""))
                if res.get("figure") is not None:
                    fig = res["figure"]
                    fig.update_layout(
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(color="#1E293B"),
                    )
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"{key_prefix}_plotly_out_{msg_idx}")
                tbl = res.get("table")
                if isinstance(tbl, pd.DataFrame) and not tbl.empty:
                    st.dataframe(tbl, width="stretch", hide_index=True)
                if res.get("code"):
                    with st.expander("View Executed Pandas Code", expanded=False):
                        st.code(res["code"], language="python")


def render_validation_report_details(
    df: pd.DataFrame,
    v_rep: dict[str, Any],
    key_prefix: str = "l1_report",
) -> None:
    """Render rich Layer 1 LLM understanding, target config, decision explanations, and report export."""
    if not v_rep:
        return
    _inject_agent_ui_css()

    llm_st = v_rep.get("llm_status") or {}
    if llm_st and llm_st.get("llm_used"):
        st.caption(f"🤖 LLM Validation Active (`{llm_st.get('provider')}` / `{llm_st.get('model')}`)")

    understanding = v_rep.get("dataset_understanding") or {}
    suggested = v_rep.get("suggested_targets") or {}
    t_cfg = v_rep.get("target_configuration") or {}
    findings = v_rep.get("validation_findings") or []
    clean_exec = v_rep.get("cleaning_execution") or {}

    tab_ov, tab_find, tab_clean = st.tabs([
        "🧠 Overview & Targets",
        f"🔍 Validation Findings ({len(findings)})",
        "🧹 Cleaning Audit & Export",
    ])

    with tab_ov:
        non_target_cols_set = {
            str(item.get("column"))
            for item in (suggested.get("non_target_columns") or [])
            if isinstance(item, dict) and item.get("column")
        }
        if understanding:
            src_badge = "🤖 LLM" if understanding.get("source") == "llm" else "🐍 Rule-Based"
            st.markdown(f"**Source:** `{src_badge}` &nbsp;|&nbsp; **Domain Guess:** `{understanding.get('domain_guess', 'general')}`")
            summary_txt = understanding.get("human_summary") or understanding.get("dataset_purpose") or ""
            if summary_txt:
                st.info(summary_txt)
            # Only surface quality issues here if they are not already listed in Validation Findings
            if understanding.get("source") == "llm" and understanding.get("potential_quality_issues"):
                finding_texts = " ".join(str(f.get("what_was_detected", "")).lower() for f in findings)
                unique_issues = [
                    issue for issue in understanding["potential_quality_issues"]
                    if str(issue).strip().lower() not in finding_texts
                ]
                if unique_issues:
                    st.markdown("**Potential Quality Issues Identified:**")
                    for issue in unique_issues:
                        st.markdown(f"- {issue}")
            suspicious_cols = [
                item for item in (understanding.get("suspicious_or_irrelevant_columns") or [])
                if isinstance(item, dict) and str(item.get("column")) not in non_target_cols_set
            ]
            if suspicious_cols:
                st.markdown("**Suspicious / Irrelevant Columns:**")
                st.dataframe(pd.DataFrame(suspicious_cols), width="stretch", hide_index=True)
            interps = understanding.get("column_interpretations") or []
            if interps:
                with st.expander(f"📋 Column Interpretations ({len(interps)} columns)", expanded=False):
                    st.dataframe(pd.DataFrame(interps), width="stretch", hide_index=True)

        if suggested or t_cfg:
            sel_cols = t_cfg.get("target_cols") or []
            _render_metric_tiles(
                [
                    ("Configuration Type", str(t_cfg.get("config_type", "unsupervised")).title(), "Detected setup"),
                    ("Selected Targets", ", ".join(sel_cols) if sel_cols else "None (Unsupervised)", f"{len(sel_cols)} col(s)"),
                    ("Manual Override", "Yes" if t_cfg.get("manual_override") else "No (Auto)", "Target mode"),
                ],
                min_width=190,
            )
            if t_cfg.get("consequences"):
                st.info(f"**Configuration Impact:** {t_cfg['consequences']}")
            if suggested.get("overall_reasoning") and suggested.get("source") == "llm":
                st.caption(f"**Target Identification Reasoning:** {suggested['overall_reasoning']}")
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                if suggested.get("suggested_targets"):
                    st.markdown("**Suggested Candidate Targets:**")
                    st.dataframe(pd.DataFrame(suggested["suggested_targets"]), width="stretch", hide_index=True)
            with col_t2:
                if suggested.get("non_target_columns"):
                    st.markdown("**Columns Excluded as Targets:**")
                    st.dataframe(pd.DataFrame(suggested["non_target_columns"]), width="stretch", hide_index=True)

    with tab_find:
        if not findings:
            st.success("✅ No validation issues or anomalies flagged during Layer 1 inspection.")
        else:
            for f in findings:
                sev = str(f.get("severity", "observation")).lower()
                sev_cls = "error" if sev == "error" else ("warning" if sev == "warning" else "info")
                icon = "🔴 ERROR" if sev == "error" else ("🟠 WARNING" if sev == "warning" else "🔵 OBSERVATION")
                src = "🤖 LLM+Python" if "llm" in str(f.get("source", "")) else "🐍 Python Check"
                cols_str = html.escape(", ".join(f.get("affected_columns") or ["dataset"]))
                title_str = html.escape(str(f.get("title", "Finding")))
                what_str = html.escape(str(f.get("what_was_detected", "-")))
                why_str = html.escape(str(f.get("why_it_matters", "-")))
                act_str = html.escape(str(f.get("recommended_action", "-")))
                st.markdown(
                    f'<div class="paf-finding-card {sev_cls}">'
                    f'<div class="paf-finding-head"><span>{icon} — {title_str}</span>'
                    f'<span style="font-size:0.75rem;color:#64748B;">{html.escape(src)} · Cols: <code>{cols_str}</code></span></div>'
                    f'<div class="paf-finding-body">'
                    f'<div><strong>Detected:</strong> {what_str}</div>'
                    f'<div><strong>Impact:</strong> {why_str}</div>'
                    f'<div><strong>Recommended:</strong> {act_str}</div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
                with st.expander(f"Evidence & Technical Details — {f.get('title', 'Finding')}", expanded=False):
                    st.markdown(f"- **Why detected:** {f.get('why_detected', '-')}\n- **If ignored:** {f.get('if_ignored', '-')}")
                    st.json(f.get("evidence", {}))

    with tab_clean:
        if clean_exec and (clean_exec.get("applied_actions") or clean_exec.get("rejected_actions") or clean_exec.get("pending_actions")):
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
        else:
            st.info("No destructive cleaning transformations were needed or executed.")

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
    _inject_agent_ui_css()
    v_rep = state.get("validation_report") or {}
    profile = v_rep.get("data_profile") or {}
    t_cols = state.get("target_cols") or v_rep.get("target_cols") or ([state["target_col"]] if state.get("target_col") else [])

    _render_metric_tiles(
        [
            ("Verdict", str(state.get("validation_status", "-")), str(v_rep.get("detected_target_type", "-")).title()),
            ("Target Column(s)", ", ".join(t_cols) if t_cols else "Unlabeled", f"Domain: {state.get('domain', '-')}"),
            ("Dataset Shape", f"{int(profile.get('row_count', len(df))):,} × {int(profile.get('column_count', df.shape[1]))}", f"Missing: {float(profile.get('missing_ratio', 0.0)):.2%}"),
            ("Timestamp / Group", f"{state.get('timestamp_col') or '-'} / {state.get('group_col') or '-'}", "Detected keys"),
        ],
        min_width=185,
    )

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
        with st.expander(f"📋 Schema & Column Quality Summary ({len(schema_rows)} columns)", expanded=False):
            st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)


def render_agent_layer_2(df: pd.DataFrame, state: dict[str, Any], show_copilot: bool = True) -> None:
    """Render clean Layer 2: EDA, Verification Gate & PandasAI Copilot from an Agent run."""
    _inject_agent_ui_css()
    planned = state.get("planned_features") or []
    gate = state.get("gate_result") or {}
    eda = state.get("eda_report") or {}
    eda_prof = eda.get("profile") or {}
    eda_sum = eda.get("eda_summary") or {}
    outlier_info = eda.get("outliers") or {}

    _render_metric_tiles(
        [
            ("Rows Analyzed", f"{int(eda_prof.get('row_count', len(df))):,}", "Post-Layer 1"),
            ("Numeric Features", str(eda_sum.get("numeric_columns", 0)), "Continuous / integer"),
            ("Categorical Features", str(eda_sum.get("categorical_columns", 0)), "Encoded / object"),
            ("Total IQR Outliers", f"{int(outlier_info.get('summary', 0)):,}", f"Gate: {gate.get('status', '-')}"),
        ],
        min_width=185,
    )

    tab_chat, tab_eda = st.tabs(["💬 PandasAI Chat & Feature Gate", "📈 Statistical Profiles & Charts"])

    with tab_chat:
        if show_copilot:
            render_eda_copilot_panel(
                df=state.get("df_engineered") if state.get("df_engineered") is not None else df,
                target_col=state.get("target_col"),
                agent_mode=str(state.get("agent_mode", "rule_based")),
                llm_model=state.get("llm_model"),
                api_key=state.get("api_key"),
                key_prefix="agent_tab_l2",
            )
        col_fp, col_vg = st.columns(2)
        with col_fp:
            with st.container(border=True):
                st.markdown("**🧬 Agent Engineered Feature Plan**")
                if planned:
                    plan_df = pd.DataFrame(planned)[
                        [c for c in ("name", "operation", "expression", "reason") if c in pd.DataFrame(planned).columns]
                    ]
                    plan_df.columns = [c.title() for c in plan_df.columns]
                    st.dataframe(plan_df, width="stretch", hide_index=True)
                else:
                    st.info("No engineered features planned.")
        with col_vg:
            with st.container(border=True):
                st.markdown(f"**🚧 Verification Gate (`{gate.get('status', '-')}` | Attempts: {state.get('gate_attempts', 0)})**")
                if gate.get("checks"):
                    checks_df = pd.DataFrame(gate["checks"])
                    checks_df.columns = [c.title() for c in checks_df.columns]
                    st.dataframe(checks_df, width="stretch", hide_index=True)

    with tab_eda:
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
                        "Min": float(round(info["min"], 3)) if info.get("min") is not None else None,
                        "Mean": float(round(info["mean"], 3)) if info.get("mean") is not None else None,
                        "Median": float(round(info["median"], 3)) if info.get("median") is not None else None,
                        "Max": float(round(info["max"], 3)) if info.get("max") is not None else None,
                        "Std": float(round(info["std"], 3)) if info.get("std") is not None else None,
                        "Outliers": outlier_counts.get(col_name, 0),
                    }
                )
            with st.expander(f"📊 Exploratory Column Statistics ({len(stat_rows)} columns)", expanded=True):
                st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

        top_corr = (eda.get("correlations") or {}).get("top_correlated", [])
        top_corr_gen = (eda.get("correlations") or {}).get("top_correlated_general", [])
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if top_corr:
                labels = [str(item[0]) for item in top_corr[:10]]
                vals = [float(item[1]) for item in top_corr[:10]]
                st.plotly_chart(
                    _build_horizontal_bar_chart(labels, vals, "🔗 Top Correlations with Target", "Correlation", "#4F46E5"),
                    width="stretch",
                    config={"displayModeBar": False},
                    key="sidebar_l2_corr_chart",
                )
            elif top_corr_gen:
                labels = [f"{a} × {b}" for a, b, _ in top_corr_gen[:8]]
                vals = [float(v) for _, _, v in top_corr_gen[:8]]
                st.plotly_chart(
                    _build_horizontal_bar_chart(labels, vals, "🔗 Top Feature-Pair Correlations", "Correlation", "#4F46E5"),
                    width="stretch",
                    config={"displayModeBar": False},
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
                        "#D97706",
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                    key="sidebar_l2_outlier_chart",
                )


def render_agent_layer_3(df: pd.DataFrame, state: dict[str, Any]) -> None:
    """Render Agent-driven Layer 3: Task plan, Model Arena leaderboard, metrics & predictions export."""
    _inject_agent_ui_css()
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
        f" | Champion: {ab.get('champion')} ({ab.get('primary_metric')}={ab.get('champion_score')})"
        if ab.get("champion")
        else ""
    )
    _render_callout(
        f"Detected Task: {task_type} · CV: {md.get('cv_strategy', 'N/A')}{ab_text}",
        str(m_plan.get("reasoning") or "Autonomous cross-validation selected best candidate model."),
        tone="info",
    )

    if eval_metrics:
        metric_tiles = [
            (str(mk).replace("_", " ").upper(), f"{mv:.4f}" if isinstance(mv, float) else str(mv), "Champion")
            for mk, mv in list(eval_metrics.items())[:4]
        ]
        _render_metric_tiles(metric_tiles, min_width=175)

    leaderboard = model_res.get("leaderboard") or []
    lb_df = pd.DataFrame(leaderboard) if leaderboard else pd.DataFrame()
    name_col = next((c for c in lb_df.columns if c.lower() in ("model", "candidate", "name")), None) if not lb_df.empty else None
    score_col = (
        next(
            (c for c in lb_df.columns if pd.api.types.is_numeric_dtype(lb_df[c]) and c.lower() not in ("rank", "fit_time", "time_s", "latency_s")),
            None,
        )
        if not lb_df.empty
        else None
    )
    if not lb_df.empty:
        with st.container(border=True):
            st.markdown("**🏆 Dynamic Agent Model Arena Leaderboard**")
            champ_name = str(ab.get("champion") or "").strip()
            if name_col and champ_name:
                lb_display = lb_df.copy()
                lb_display[name_col] = lb_display[name_col].apply(
                    lambda m: f"🏆 {m}" if str(m).strip() == champ_name else str(m)
                )
            else:
                lb_display = lb_df
            st.dataframe(lb_display, width="stretch", hide_index=True)

    if not lb_df.empty and name_col and score_col and len(lb_df) > 1:
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.plotly_chart(
                _build_horizontal_bar_chart(
                    [str(v) for v in lb_df[name_col].tolist()],
                    [float(v) if pd.notna(v) else 0.0 for v in lb_df[score_col].tolist()],
                    f"⚡ Arena Comparison ({score_col})",
                    str(score_col),
                    "#6366F1",
                ),
                width="stretch",
                key="sidebar_l3_arena_chart",
            )
        with col_c2:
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
        scores = model_res.get("anomaly_scores", [])
        if task_type == "REGRESSION" and model_res.get("predictions_raw") and model_res.get("target_col") in df.columns:
            t_col = model_res["target_col"]
            y_act = pd.to_numeric(df[t_col], errors="coerce").iloc[:250].tolist()
            y_prd = list(model_res["predictions_raw"][:250])
            r_fig = go.Figure()
            r_fig.add_trace(go.Scatter(y=y_act, mode="lines", name="Actual", line=dict(color="#38BDF8", width=2)))
            r_fig.add_trace(go.Scatter(y=y_prd, mode="lines", name="Predicted", line=dict(color="#10B981", width=2, dash="dot")))
            r_fig.update_layout(
                title=dict(text=f"📈 Actual vs Predicted ({t_col}, 250 Rows)", font=dict(size=14, color="#0F172A")),
                height=300,
                margin=dict(l=16, r=20, t=42, b=24),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#1E293B"),
                xaxis=dict(title="Sample Index", gridcolor="#E2E8F0"),
                yaxis=dict(title=str(t_col), gridcolor="#E2E8F0"),
            )
            st.plotly_chart(r_fig, width="stretch", config={"displayModeBar": False}, key="sidebar_l3_reg_chart")
        elif scores:
            s_fig = go.Figure()
            s_fig.add_trace(
                go.Scatter(
                    y=list(scores[:250]),
                    mode="lines",
                    name="Anomaly Score",
                    line=dict(color="#4F46E5", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(79,70,229,0.10)",
                )
            )
            thr = float(model_res.get("threshold", state.get("threshold", 0.5)))
            s_fig.add_hline(y=thr, line_dash="dash", line_color="#DC2626", annotation_text=f"Threshold {thr:.2f}")
            s_fig.update_layout(
                title=dict(text="📈 Anomaly Score Stream (250 Rows)", font=dict(size=14, color="#0F172A")),
                height=300,
                margin=dict(l=16, r=20, t=42, b=24),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#1E293B"),
                xaxis=dict(title="Sample Index", gridcolor="#E2E8F0"),
                yaxis=dict(title="Score", gridcolor="#E2E8F0"),
            )
            st.plotly_chart(s_fig, width="stretch", config={"displayModeBar": False}, key="sidebar_l3_score_chart")
    else:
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
                        "#059669",
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                    key="sidebar_l3_fi_chart",
                )
        with col_l3_b:
            scores = model_res.get("anomaly_scores", [])
            if task_type == "REGRESSION" and model_res.get("predictions_raw") and model_res.get("target_col") in df.columns:
                t_col = model_res["target_col"]
                y_act = pd.to_numeric(df[t_col], errors="coerce").iloc[:250].tolist()
                y_prd = list(model_res["predictions_raw"][:250])
                r_fig = go.Figure()
                r_fig.add_trace(go.Scatter(y=y_act, mode="lines", name="Actual", line=dict(color="#0284C7", width=2)))
                r_fig.add_trace(go.Scatter(y=y_prd, mode="lines", name="Predicted", line=dict(color="#059669", width=2, dash="dot")))
                r_fig.update_layout(
                    title=dict(text=f"📈 Actual vs Predicted ({t_col}, First 250 Rows)", font=dict(size=14, color="#0F172A")),
                    height=310,
                    margin=dict(l=10, r=16, t=42, b=24),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font=dict(color="#1E293B"),
                    xaxis=dict(title="Sample Index", gridcolor="#E2E8F0"),
                    yaxis=dict(title=str(t_col), gridcolor="#E2E8F0"),
                )
                st.plotly_chart(r_fig, width="stretch", config={"displayModeBar": False}, key="sidebar_l3_reg_chart")
            elif scores:
                s_fig = go.Figure()
                s_fig.add_trace(
                    go.Scatter(
                        y=list(scores[:250]),
                        mode="lines",
                        name="Anomaly Score",
                        line=dict(color="#4F46E5", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(79,70,229,0.10)",
                    )
                )
                thr = float(model_res.get("threshold", state.get("threshold", 0.5)))
                s_fig.add_hline(y=thr, line_dash="dash", line_color="#DC2626", annotation_text=f"Threshold {thr:.2f}")
                s_fig.update_layout(
                    title=dict(text="📈 Anomaly Score Stream (250 Rows)", font=dict(size=14, color="#0F172A")),
                    height=310,
                    margin=dict(l=10, r=16, t=42, b=24),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font=dict(color="#1E293B"),
                    xaxis=dict(title="Sample Index", gridcolor="#E2E8F0"),
                    yaxis=dict(title="Score", gridcolor="#E2E8F0"),
                )
                st.plotly_chart(s_fig, width="stretch", config={"displayModeBar": False}, key="sidebar_l3_score_chart")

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
            csv_df = preview_df.head(100_000) if len(preview_df) > 100_000 else preview_df
            btn_lbl = "📥 Download Scored Dataset (Top 100k .csv)" if len(preview_df) > 100_000 else "📥 Download Scored Dataset (.csv)"
            st.download_button(
                btn_lbl,
                data=csv_df.to_csv(index=False).encode("utf-8"),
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
    _inject_agent_ui_css()
    rep_out = state.get("reporting_result") or {}
    if not rep_out:
        st.info("Reporting skipped.")
        return

    model_res = state.get("pipeline_result") or {}
    scores = model_res.get("scores", model_res.get("anomaly_scores", [])) or []
    thr = float(model_res.get("threshold", state.get("threshold", 0.5)))
    total_recs = len(scores)
    flagged_cnt = sum(1 for s in scores if float(s) > thr)
    anom_rate = (flagged_cnt / total_recs * 100.0) if total_recs else 0.0
    risk_sev = "HIGH" if anom_rate >= 10.0 else ("MODERATE" if anom_rate >= 3.0 else "LOW")

    _render_metric_tiles(
        [
            ("Total Records", f"{total_recs:,}" if total_recs else "-", "Evaluated scope"),
            ("Flagged Anomalies", f"{flagged_cnt:,}", f"Threshold > {thr:.2f}"),
            ("Anomaly Rate", f"{anom_rate:.2f}%", "Residual / outlier ratio"),
            ("Risk Severity", risk_sev, "Executive rating"),
        ],
        min_width=175,
    )

    rep_sum = rep_out.get("summary")
    if isinstance(rep_sum, dict):
        _render_callout(
            str(rep_sum.get("headline") or "AI / Code-Verified Executive Summary"),
            str(rep_sum.get("narrative") or ""),
            tone="info",
        )
    elif rep_sum:
        _render_callout("AI / Code-Verified Summary", str(rep_sum), tone="info")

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
    _inject_agent_ui_css()
    l5_sum = state.get("layer5_summary") or {}
    drift_rep = state.get("drift_report") or {}
    drift_adv = state.get("drift_action_plan") or {}

    md5_str = str(l5_sum.get("dataset_md5", "-"))
    md5_short = md5_str[:12] + "…" if len(md5_str) > 12 else md5_str
    sev_label = str(drift_adv.get("severity") or ("HIGH" if drift_rep.get("overall_drift_detected") else "STABLE")).upper()

    _render_metric_tiles(
        [
            ("Dataset MD5", md5_short, "Reproducibility hash"),
            ("Masked PII Cols", str(len(l5_sum.get("masked_columns", []))), "Zero-PII log guard"),
            ("Locked Checkpoints", str(len(l5_sum.get("completed_stages", []))), "Crash-safe stages"),
            ("Drift Status", sev_label, "70% Old vs 30% New"),
        ],
        min_width=175,
    )

    tab_drift, tab_sec = st.tabs(["📉 Data Drift Monitor (Old vs New 70/30)", "🔒 Security, Checkpoints & Feature Store"])

    with tab_drift:
        if drift_rep and drift_rep.get("feature_results"):
            st.markdown(f"**Drift Check (70/30 Split) — Overall Drift Detected: `{drift_rep.get('overall_drift_detected')}`**")
            if drift_adv:
                _render_callout(
                    f"Drift Advisor · {drift_adv.get('severity', 'INFO')}",
                    f"{drift_adv.get('recommended_action')} — {drift_adv.get('explanation')}",
                    tone="warning" if drift_rep.get("overall_drift_detected") else "success",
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
                    config={"displayModeBar": False},
                    key="sidebar_l5_psi_chart",
                )
        else:
            st.info("No numeric feature drift analysis was available for this dataset.")

    with tab_sec:
        st.markdown(f"**Full MD5 Fingerprint:** `{md5_str}`")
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
                        "Scaling": (scale_r.get("strategy") or scale_r.get("method", "-")) if isinstance(scale_r, dict) else str(scale_r),
                    }
                )
            st.dataframe(pd.DataFrame(clean_reg), width="stretch", hide_index=True)


def render_agent_orchestrator_ui(df: pd.DataFrame, session: Any) -> None:
    """Render the Split Studio Light-Theme Workbench for the Autonomous 5-Layer Agent."""
    _inject_agent_ui_css()
    orchestrator = get_cached_orchestrator()

    # ── Top 2-Column Split Studio: Left = Stepper & Status, Right = Launch Panel ──
    col_studio_left, col_studio_right = st.columns([1.62, 1.0])

    with col_studio_right:
        with st.container(border=True):
            st.markdown("**🚀 Pipeline Launch Panel**")
            st.caption("Configure AI mode, domain & target column, then execute all 5 layers automatically.")
            agent_choice = st.selectbox(
                "AI Reasoning Mode",
                [
                    "Deterministic Rule Agent (Instant)",
                    "Local LLM (Ollama)",
                    "Google Gemini LLM",
                ],
                help="Instant Rule Agent requires no API key; Ollama/Gemini enable LLM-assisted reasoning.",
                key="agent_brain_choice",
            )
            domain_opts = ["auto", "general", "finance_fraud", "iot_streaming"]
            domain_labels = {
                "auto": "Auto-Detect Domain",
                "general": "General Tabular",
                "finance_fraud": "Finance & Fraud",
                "iot_streaming": "IoT & Sensor Telemetry",
            }
            cur_dom = session.get("domain", "auto")
            domain = st.selectbox(
                "Problem Domain",
                domain_opts,
                format_func=lambda d: domain_labels.get(d, d),
                index=domain_opts.index(cur_dom) if cur_dom in domain_opts else 0,
                key="agent_domain_choice",
            )
            if domain != "auto":
                session["domain"] = domain

            llm_model: str | None = None
            api_key: str | None = None
            if agent_choice == "Local LLM (Ollama)":
                agent_mode = "ollama"
                llm_model = st.text_input("Ollama Model Name", value="llama3.2", key="agent_ollama_model")
            elif agent_choice == "Google Gemini LLM":
                agent_mode = "gemini"
                llm_model = st.text_input("Gemini Model", value="gemini-2.5-flash", key="agent_gemini_model")
                api_key = st.text_input(
                    "Gemini API Key",
                    type="password",
                    value=os.environ.get("GEMINI_API_KEY", ""),
                    help="Get a free Gemini API key from Google AI Studio (aistudio.google.com/apikey).",
                    key="agent_gemini_key",
                )
            else:
                agent_mode = "rule_based"

            target_mode_choice = st.selectbox(
                "Target Column Mode",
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

            with st.expander("Advanced Execution Options", expanded=False):
                use_streaming = st.checkbox(
                    "Streaming Mode (Low Latency)",
                    value=bool(session.get("use_streaming", False)),
                    key="agent_streaming_chk",
                )
                session["use_streaming"] = use_streaming
                simulate_bad_feature = st.checkbox(
                    "🧪 Demo Gate Self-Repair",
                    value=False,
                    help="Injects a leaked/bad feature in Layer 2 to demo Verification Gate self-repair.",
                    key="agent_sim_bad_feat",
                )

            run_clicked = st.button(
                "🚀 Run Autonomous 5-Layer Pipeline",
                type="primary",
                key="btn_run_autonomous_agent",
                width="stretch",
            )

    with col_studio_left:
        _render_hero_header(df, domain, agent_choice)
        banner_placeholder = st.empty()
        cards_placeholder = st.empty()

    # Immediate 4-Card Headline KPIs visible right below Split Studio
    headline_kpi_placeholder = st.empty()

    # Clean 3 Pill Tabs below
    tab_flow, tab_trace, tab_summary = st.tabs(
        ["🗺️ Workflow Flowchart", "⏱️ Latency & Agent Log", "📋 Full Summary & Data Preview"]
    )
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
    with tab_summary:
        summary_placeholder = st.empty()

    preview_head, detected_pii = mask_dataframe_pii(df.head(8))

    if run_clicked:
        valid_df_cols = set(map(str, df.columns))
        if target_mode_choice == "Auto-Detect (Agent Decides)":
            if session.get("l1_manual_override_active"):
                cand_tcol = session.get("target_col")
                resolved_target_arg = cand_tcol if cand_tcol in valid_df_cols else None
                cand_tcols = [c for c in (session.get("target_cols") or []) if c in valid_df_cols]
                resolved_target_cols = cand_tcols or None
                is_unsup = bool(session.get("unsupervised_mode", False))
            else:
                resolved_target_arg = None
                resolved_target_cols = None
                is_unsup = False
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
            _render_executive_stepper_html(initial_state.get("node_statuses"), []),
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
            config={"displayModeBar": False},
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
                _render_executive_stepper_html(statuses, decisions),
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
                config={"displayModeBar": False},
                key=f"live_latency_step_{step_counter}",
            )
            feed_placeholder.markdown(
                _render_decision_feed_html(decisions),
                unsafe_allow_html=True,
            )

        banner_placeholder.markdown(_render_execution_banner(final_state, is_running=False), unsafe_allow_html=True)
        session["agent_final_state"] = final_state
        session["l1_manual_override_active"] = False
        _sync_session_from_agent(final_state, session)
        nav_fn = session.get("_render_top_navbar_fn")
        nav_ph = session.get("_navbar_placeholder")
        if callable(nav_fn) and nav_ph is not None:
            nav_fn(session.get("selected_layer", "🤖 Autonomous Agent (All 5 Layers)"), df, nav_ph)
        with headline_kpi_placeholder.container():
            _render_headline_kpis(final_state)
        with summary_placeholder.container():
            _render_kpi_strip(final_state)
            if detected_pii:
                st.caption(f"🔒 Auto-masked PII in preview: {', '.join(detected_pii)}")
            st.markdown("**📋 Active Dataset Preview (Top 8 Rows)**")
            st.dataframe(preview_head, width="stretch", hide_index=True)
        if final_state.get("stopped_early"):
            st.error("Pipeline halted cleanly at Layer 1 Validation Gate.")
        else:
            st.success("✅ Autonomous 5-Layer Agent completed all layers!")
        # Rerun so the sidebar PIPELINE HEALTH pills and stage bar reflect the
        # just-finished run instead of staying on their pre-run "pending" state.
        st.rerun()
    else:
        existing = session.get("agent_final_state")
        if existing:
            decisions = existing.get("agent_decisions", [])
            statuses = existing.get("node_statuses")
            banner_placeholder.markdown(_render_execution_banner(existing, is_running=False), unsafe_allow_html=True)
            cards_placeholder.markdown(_render_executive_stepper_html(statuses, decisions), unsafe_allow_html=True)
            with headline_kpi_placeholder.container():
                _render_headline_kpis(existing)
                st.markdown(
                    '<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#64748B;margin:2px 0 6px 0;">QUICK EXPLORE LAYERS</div>',
                    unsafe_allow_html=True,
                )
                q_cols = st.columns(5)
                quick_targets = [
                    ("Layer 1: Validation", "🔍 L1 Data", "quick_jump_l1"),
                    ("Layer 2: Analysis", "💬 L2 EDA", "quick_jump_l2"),
                    ("Layer 3: Modelling", "🏆 L3 Arena", "quick_jump_l3"),
                    ("Layer 4: Reporting", "📄 L4 Brief", "quick_jump_l4"),
                    ("Layer 5: Versioning", "📉 L5 Drift", "quick_jump_l5"),
                ]
                for qc, (qlayer, qlabel, qkey) in zip(q_cols, quick_targets):
                    qc.button(
                        qlabel,
                        key=qkey,
                        width="stretch",
                        on_click=_jump_to_layer_cb,
                        args=(qlayer,),
                    )
            graph_placeholder.graphviz_chart(
                build_pipeline_graphviz(
                    statuses,
                    existing.get("modelling_decision"),
                    int(existing.get("gate_attempts", 0)),
                ),
                width="stretch",
                height=360,
            )
            latency_placeholder.plotly_chart(_build_latency_chart(decisions), width="stretch", config={"displayModeBar": False}, key="idle_latency_existing")
            feed_placeholder.markdown(_render_decision_feed_html(decisions), unsafe_allow_html=True)
            with summary_placeholder.container():
                _render_kpi_strip(existing)
                if detected_pii:
                    st.caption(f"🔒 Auto-masked PII in preview: {', '.join(detected_pii)}")
                st.markdown("**📋 Active Dataset Preview (Top 8 Rows)**")
                st.dataframe(preview_head, width="stretch", hide_index=True)
        else:
            banner_placeholder.markdown(_render_execution_banner(None, is_running=False), unsafe_allow_html=True)
            cards_placeholder.markdown(_render_executive_stepper_html(), unsafe_allow_html=True)
            with headline_kpi_placeholder.container():
                _render_headline_kpis(None)
            graph_placeholder.graphviz_chart(build_pipeline_graphviz(), width="stretch", height=360)
            latency_placeholder.plotly_chart(_build_latency_chart([]), width="stretch", config={"displayModeBar": False}, key="idle_latency_empty")
            feed_placeholder.markdown(_render_decision_feed_html([]), unsafe_allow_html=True)
            with summary_placeholder.container():
                _render_callout(
                    "Ready to Launch",
                    "Click Launch Autonomous 5-Layer Agent in the right panel to populate full 6-card telemetry.",
                    tone="info",
                )
                if detected_pii:
                    st.caption(f"🔒 Auto-masked PII in preview: {', '.join(detected_pii)}")
                st.markdown("**📋 Active Dataset Preview (Top 8 Rows)**")
                st.dataframe(preview_head, width="stretch", hide_index=True)
