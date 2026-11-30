"""Layer 5: Versioning and Concerns.

Exposes the Layer 5 orchestrator, its five core components plus local
security utilities, and module metadata via ``get_module_info``.
"""

from __future__ import annotations

from .blocks import (
    CheckpointManager,
    ContextAndMaskingFilter,
    DataIntegrityError,
    DriftDetector,
    ExperimentTracker,
    FeatureRegistry,
    FeatureRegistryClient,
    Layer5JsonFormatter,
    agent_context,
    compute_md5_dataframe,
    compute_md5_file,
    compute_psi,
    configure_logger,
    detect_pii_columns,
    get_logger,
    install_exception_hook,
    is_readonly,
    lock_file_readonly,
    log_unhandled_exception,
    mask_dataframe_pii,
    mask_pii_text,
    mask_pii_value,
    reset_agent_context,
    set_agent_context,
    timed_block,
    timer,
    unlock_file_writable,
    verify_dataframe_integrity,
    verify_file_integrity,
)
from .pipeline import Layer5Pipeline, VersioningAndConcernsPipeline


def get_module_info() -> dict:
    """Get module information for Layer 5."""
    return {
        "name": "Versioning and Concerns",
        "version": "1.0.0",
        "description": "Handles model versioning, experiment tracking, and deployment artifacts",
        "components": [
            "Checkpoint Manager",
            "Drift Detector",
            "Feature Registry",
            "Security Audit",
            "Structured Logger",
        ],
        "layers": [
            "checkpoints",
            "drift",
            "registry",
            "security",
            "structured_logging",
        ],
    }


__all__ = [
    "CheckpointManager",
    "ContextAndMaskingFilter",
    "DataIntegrityError",
    "DriftDetector",
    "ExperimentTracker",
    "FeatureRegistry",
    "FeatureRegistryClient",
    "Layer5JsonFormatter",
    "Layer5Pipeline",
    "VersioningAndConcernsPipeline",
    "agent_context",
    "compute_md5_dataframe",
    "compute_md5_file",
    "compute_psi",
    "configure_logger",
    "detect_pii_columns",
    "get_logger",
    "get_module_info",
    "install_exception_hook",
    "is_readonly",
    "lock_file_readonly",
    "log_unhandled_exception",
    "mask_dataframe_pii",
    "mask_pii_text",
    "mask_pii_value",
    "reset_agent_context",
    "set_agent_context",
    "timed_block",
    "timer",
    "unlock_file_writable",
    "verify_dataframe_integrity",
    "verify_file_integrity",
]
