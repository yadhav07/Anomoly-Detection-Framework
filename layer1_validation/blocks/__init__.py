"""Layer 1: Validation Blocks.

Public API for Layer 1 data ingestion, LLM-driven validation, target configuration,
and approval-based cleaning.
"""

from __future__ import annotations

from .checks import (
    apply_approved_cleaning,
    configure_targets,
    run_deterministic_checks,
)
from .data_ingestion import (
    build_llm_dataset_context,
    compute_dataset_metadata,
    ingest_dataset,
)
from .llm_client import Layer1LLMClient, probe_ollama_models, resolve_ollama_model
from .validation_agent import (
    clean_data,
    identify_targets_with_llm,
    understand_dataset_with_llm,
    validate_data_schema,
    validate_with_llm,
)


def get_validation_module_info() -> dict:
    """Return module information for Layer 1."""
    return {
        "name": "LLM-Driven Data Validation",
        "version": "2.0.0",
        "description": (
            "Ingests datasets, builds compact profiles, uses LLM reasoning for dataset "
            "understanding, multi-target identification, validation explanations, and "
            "approval-gated cleaning."
        ),
        "functions": [
            "ingest_dataset",
            "validate_data_schema",
            "configure_targets",
            "apply_approved_cleaning",
            "clean_data",
        ],
    }


__all__ = [
    "ingest_dataset",
    "compute_dataset_metadata",
    "build_llm_dataset_context",
    "Layer1LLMClient",
    "probe_ollama_models",
    "resolve_ollama_model",
    "validate_data_schema",
    "clean_data",
    "understand_dataset_with_llm",
    "identify_targets_with_llm",
    "validate_with_llm",
    "configure_targets",
    "apply_approved_cleaning",
    "run_deterministic_checks",
    "get_validation_module_info",
]