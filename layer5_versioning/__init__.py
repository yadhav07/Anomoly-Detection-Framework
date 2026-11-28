"""Layer 5: Versioning and Concerns.

Exposes the Layer 5 orchestrator and its five core components plus local
security utilities.

Layers:
- checkpoints: Model checkpoint management and versioning
- drift: Data drift detection and monitoring
- registry: Feature registry and model version tracking
- security: Access control and audit logging
- structured_logging: Performance monitoring and logging

Core Exposures:
- CheckpointManager: Save/load model states with version tags
- DriftDetector: Statistical drift detection (PSI, KS test)
- FeatureRegistry: Register and track feature versions
- SecurityAudit: Access logging and permission tracking
- PerfLogger: Execution timing and resource usage tracking

Returns a versioning orchestrator dict with keys:
- checkpoints: CheckpointManager instance
- drift: DriftDetector instance
- registry: FeatureRegistry instance
- security: SecurityAudit instance
- logging: PerfLogger instance
- status: overall system status

Functions:
- get_module_info: Get module information for Layer 5
"""

from __future__ import annotations

import os


def get_module_info() -> dict:
    """Get module information for Layer 5."""
    return {
        "name": "Versioning and Concerns",
        "version": "1.0.0",
        "description": "Handles model versioning, experiment tracking, and deployment artifacts",
        "components": ["Checkpoint Manager", "Drift Detector", "Feature Registry", "Security Audit", "Structured Logger"],
        "layers": ["checkpoints", "drift", "registry", "security", "structured_logging"],
    }