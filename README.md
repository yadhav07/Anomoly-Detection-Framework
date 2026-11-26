# Anomaly Agentic AI Framework

## Project Overview

This project implements a modular 5-layer Anomaly Detection Agentic AI Framework with a Streamlit frontend. Each layer serves a specific purpose in the anomaly detection pipeline:

- **Layer 1: Validation** - Data ingestion and validation (Teammate 1)
- **Layer 2: Analysis** - EDA, feature engineering, verification (Teammate 2)
- **Layer 3: Modelling** - Complete with 6 blocks for CV selection, TabPFN, decision engine, adaptive baselines, AutoGluon ensembling, and unified summary (Implemented)
- **Layer 4: Reporting** - SHAP explanations, storytelling, HTML reports (Teammate 3)
- **Layer 5: Versioning** - MLflow tracking, checkpoints, drift detection, logging, feature registry (Teammate 4)

## Git Setup & Collaboration Guide

### Initialization

```bash
# 1. Initialize the repo
git init
git add .
git commit -m "Initial project structure"

# 2. Push to GitHub
git remote add origin https://github.com/yadhav07/Predictive-Analysis-Framework.git
git branch -M main
git push -u origin main

# 3. Invite teammates as collaborators
# Go to GitHub Settings > Collaborators and add:
# - teammate1 for Layer 1 (validation)
# - teammate2 for Layer 2 (analysis)
# - teammate3 for Layer 4 (reporting)
# - teammate4 for Layer 5 (versioning)

# 4. Branching guide for teammates
# Each teammate should work on their own branch:
#   feature/layer1-validation   (Teammate 1)
#   feature/layer2-analysis     (Teammate 2)
#   feature/layer4-reporting    (Teammate 3)
#   feature/layer5-versioning   (Teammate 4)

# Workflow:
# 1. git checkout -b feature/layer1-validation main
# 2. Implement the blank layer files
# 3. git add .
# 4. git commit -m "Layer 1: Implement validation pipeline"
# 5. git push -u origin feature/layer1-validation
# 6. Open Pull Request against main
# 7. Wait for review and merge
```

## Directory Structure

```
anomaly-agentic-ai/
├── app.py                      # Streamlit Frontend (Implemented)
├── requirements.txt            # Dependencies
├── .gitignore                 # Git ignore rules
├── README.md                  # Project overview + Git guide
│
├── dkb/                       # Domain Knowledge Provider (Implemented)
│   ├── __init__.py
│   ├── domain_rules.yaml
│   └── loader.py
│
├── layer1_validation/         # BLANK - Teammate 1
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── __init__.py
│       ├── data_ingestion.py
│       └── validation_agent.py
│
├── layer2_analysis/           # BLANK - Teammate 2
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── __init__.py
│       ├── eda_agent.py
│       ├── feature_engineering_agent.py
│       └── verification_gate.py
│
├── layer3_modelling/          # FULLY IMPLEMENTED - My Layer
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── __init__.py
│       ├── block1_cv_selector.py
│       ├── block2_tabpfn_zeroshot.py
│       ├── block3_decision_engine.py
│       ├── block4_adaptive_baseline.py
│       ├── block5_autogluon_ensemble.py
│       └── block6_unified_summary.py
│
├── layer4_reporting/          # BLANK - Teammate 3
│   ├── __init__.py
│   ├── pipeline.py
│   └── blocks/
│       ├── __init__.py
│       ├── shap_explainer.py
│       ├── storytelling_agent.py
│       └── html_report_builder.py
│
└── layer5_versioning/         # BLANK - Teammate 4
    ├── __init__.py
    ├── pipeline.py
    └── blocks/
        ├── __init__.py
        ├── mlflow_tracker.py
        ├── checkpoint_manager.py
        ├── drift_detector.py
        ├── structured_logger.py
        └── feature_registry.py
```

## Domain Rules (dkb/domain_rules.yaml)

Configuration file for anomaly detection thresholds, time limits, and metric priorities per domain (general, finance_fraud, iot_streaming).