# Anomaly Agentic AI Framework (5-Layer Predictive Analysis)

An autonomous, end-to-end **5-Layer Anomaly Detection & Predictive Analysis Framework** orchestrated by a **LangGraph Supervisor Agent** (`AgentOrchestrator`) with a rich interactive **Streamlit** dashboard.

Upload any `.csv` or `.parquet` dataset (labeled, unlabeled, dirty with `NaN`/`inf` + PII, financial, or IoT streaming) and the framework automatically validates, profiles, engineers & self-repairs features, routes and evaluates ML models, generates explainable HTML reports, and locks MLOps lineage & drift baselines.

---

## Key Capabilities & What Was Built

### 1. Autonomous LangGraph Supervisor (`agent_orchestrator.py`)
- **Hybrid `AgentBrain`:** Supports **Deterministic Rule Agent** (100% offline & free, zero API key required), **Google Gemini LLM** (`gemini-2.5-flash` via Google AI Studio free tier), and **Local Ollama** (`llama3.2`).
- **Conditional Gates & Self-Repair Cycles:**
  - `planner` (DKB policy + schema role mapping + MD5 + PII masking) → `layer1_validation`
  - Automatic routing to `auto_remediate` when `NaN`/`inf` or schema warnings are detected (or safe halt on `FAIL`)
  - `layer2_analysis` → `feature_gate` ⇄ `repair_features` loopback cycle to catch and drop leaked, infinite, constant, or duplicate engineered features
  - `layer3_modelling` → `layer4_reporting` → `layer5_versioning`

### 2. Rich Visual Dashboard (`app.py`, `agent_ui.py`)
- **Live Telemetry & Animated Pipeline Cards:** Real-time execution progress banner and a balanced 9-node animated stage card grid (`Supervisor`, `Layer 1`, `Auto-Clean`, `Layer 2`, `Verify Gate`, `Self-Repair`, `Layer 3`, `Layer 4`, `Layer 5`) with per-node latency badges.
- **Full-Width Workflow Flowchart & Live Latency Chart:** Large 2-row Graphviz DAG (`build_pipeline_graphviz`) paired with a live Plotly execution latency bar chart and scrollable styled decision timeline.
- **Zero-JSON Clean Explorer Tabs:** Structured tables and interactive Plotly charts across Layers 1–5, PII-masked dataset preview, dataset auto-reset on upload switch, and **Scored Dataset `.csv` Download**.

### 3. Layer-by-Layer Architecture

- **Layer 1 — Validation (`layer1_validation/`):**
  - Schema validation, quality checks, missing/infinite detection, and smart target/timestamp/group role resolution (`binary`, `multi-class`, or `unsupervised`).
- **Layer 2 — EDA, Feature Gate & PandasAI Copilot (`layer2_analysis/`):**
  - Statistical profiling, target/pairwise correlations, IQR outlier detection, and verification gate checks.
  - **PandasAI-Style EDA Copilot (`layer2_analysis/blocks/pandas_ai_eda.py`):** `SmartEDACopilot` (`copilot.chat(query)`) lets users ask natural-language questions (e.g., *"Which columns have outliers?"*, *"Plot feature_1 vs feature_2"*) with AST-sandboxed pandas execution, interactive Plotly charts, quick prompt buttons, and offline deterministic fallback.
- **Layer 3 — Modelling (`layer3_modelling/`):**
  - **Block 1 (`block1_cv_selector.py`):** Strictly disjoint 80/20 blind holdout split (chronological for timestamps, stratified for binary, random for unsupervised) and dynamic CV strategy selection (`TimeSeriesSplit`, `GroupKFold`, `StratifiedKFold`, `KFold`).
  - **Block 2 (`block2_tabpfn_zeroshot.py`):** TabPFN zero-shot predictor (or balanced `HistGradientBoostingClassifier` fallback) with K-fold CV and blind holdout evaluation.
  - **Block 3 (`block3_decision_engine.py`):** Volume/Velocity/Variety + DKB routing (`ab_champion`, `autogluon_only`, `baseline_only`, `unsupervised_baseline`).
  - **Block 4 (`block4_adaptive_baseline.py`):** Multi-feature rolling Z-score, rolling IQR deviation, and `IsolationForest` ensemble normalized to `[0, 1]`.
  - **Block 5 (`block5_autogluon_ensemble.py`):** AutoGluon / `HistGradientBoostingClassifier` / `IsolationForest` (unsupervised) with clean numeric/boolean/string binary label encoding and permutation feature importance.
  - **Block 6 (`block6_unified_summary.py`):** Real holdout metrics (`roc_auc`, `pr_auc`, `f1`, `macro_f1`, `precision`, `recall`) or `silhouette_score` for unsupervised runs, A/B champion selection, and full-dataset anomaly scoring.
- **Layer 4 — Reporting (`layer4_reporting/`):**
  - Model feature attribution (`SHAPExplainer` + trained model importances), verified natural-language narrative (`StorytellingAgent`), and downloadable standalone `HTMLReportBuilder` report.
- **Layer 5 — Versioning, Security & Drift (`layer5_versioning/`):**
  - **Local Security:** MD5 integrity hashing, PII masking (names, emails, phones, SSNs), and OS-level read-only locks.
  - **Structured Logging:** JSON logs (`layer5.jsonl`) with agent context and execution timers.
  - **Checkpoints & Feature Registry:** Atomic Parquet/joblib stage checkpoints with crash-resume and YAML feature store catalog with serving replay.
  - **MLflow & Drift Detection:** Local SQLite experiment tracking, CV mean/std logging, KS / Chi-Square / PSI tests, Evidently AI HTML drift reports, and Drift Action Advisor.

---

## Directory Structure

```text
Predictive-Analysis-Framework/
├── app.py                              # Main Streamlit frontend & 5-layer navigation
├── agent_orchestrator.py               # LangGraph Supervisor Agent & Hybrid AgentBrain
├── agent_ui.py                         # Rich visual dashboard, live charts & EDA Copilot UI
├── requirements.txt                    # Core Python dependencies
├── dkb/                                # Domain Knowledge Base (domain_rules.yaml, loader.py)
│   ├── __init__.py
│   ├── domain_rules.yaml
│   └── loader.py
├── layer1_validation/                  # Layer 1: Ingestion & validation
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── data_ingestion.py
│       └── validation_agent.py
├── layer2_analysis/                    # Layer 2: EDA, PandasAI Copilot & verification gate
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── eda_agent.py
│       ├── pandas_ai_eda.py
│       ├── feature_engineering_agent.py
│       └── verification_gate.py
├── layer3_modelling/                   # Layer 3: 6-block ML & anomaly routing pipeline
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── block1_cv_selector.py
│       ├── block2_tabpfn_zeroshot.py
│       ├── block3_decision_engine.py
│       ├── block4_adaptive_baseline.py
│       ├── block5_autogluon_ensemble.py
│       └── block6_unified_summary.py
├── layer4_reporting/                   # Layer 4: Explanations, narrative & HTML reports
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── html_report_builder.py
│       ├── pipeline.py
│       ├── shap_explainer.py
│       └── storytelling_agent.py
└── layer5_versioning/                  # Layer 5: Security, logging, checkpoints, MLflow & drift
    ├── __init__.py
    ├── pipeline.py
    ├── ui.py
    ├── blocks/
    │   ├── checkpoint_manager.py
    │   ├── drift_detector.py
    │   ├── feature_registry.py
    │   ├── mlflow_tracker.py
    │   ├── security.py
    │   └── structured_logger.py
    └── tests/
        └── test_layer5.py
```

---

## Quick Start

1. **Run the Streamlit Dashboard:**
   ```powershell
   streamlit run app.py
   ```
2. **Select Data & Run:**
   - Choose the **Built-in Synthetic Anomaly Dataset** or upload your own `.csv` / `.parquet` file in the sidebar.
   - Select **Deterministic Rule Agent (Instant)** (works offline with zero API key), **Local LLM (Ollama)**, or **Google Gemini LLM** (free API key from Google AI Studio: `https://aistudio.google.com/apikey`).
   - Click **🤖 Run Autonomous 5-Layer Agent**.
3. **Run Layer 5 Unit Tests:**
   ```powershell
   pytest layer5_versioning/tests/test_layer5.py -v
   ```

## Domain Rules (`dkb/domain_rules.yaml`)

Pre-configured domain policies for `general`, `finance_fraud`, and `iot_streaming` controlling anomaly thresholds, TabPFN row limits, CV strategy, and rolling window sizes.
