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
"""