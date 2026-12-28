"""Distribution system state estimation: constraints, observability, the dense WLS estimator,
and pseudo-measurement priors.

The research solvers are imported from their modules: the sparse Gauss-Newton estimator from
:mod:`~gridfm_datakit_distr.state_estimation.sparse`, bad-data detection from
:mod:`~gridfm_datakit_distr.state_estimation.robust`.
"""

from __future__ import annotations

from gridfm_datakit_distr.state_estimation.constraints import (
    AmbiguousReferenceError,
    ConstraintError,
    ConstraintSizeLimitError,
    LinearConstraints,
    Reference,
    UnsupportedNetworkError,
    linear_constraints,
    model_from_measurement_data,
)
from gridfm_datakit_distr.state_estimation.observability import (
    ObservabilityReport,
    diagnose_observability,
)
from gridfm_datakit_distr.state_estimation.priors import (
    PseudoMeasurementModel,
    augment_with_priors,
    fit_service_priors,
)
from gridfm_datakit_distr.state_estimation.temporal import (
    CausalRollingEstimator,
    CausalSnapshotEstimator,
    RollingAssimilationInfo,
    RollingEstimatorConfig,
    RollingMemory,
    TemporalSolverKind,
    TemporalStepEstimate,
    build_rolling_observation,
    build_snapshot_observation,
)
from gridfm_datakit_distr.state_estimation.wls import (
    WLSConfig,
    WLSResult,
    WLSStatus,
    solve_wls_dense,
)

__all__ = [
    "AmbiguousReferenceError",
    "CausalRollingEstimator",
    "CausalSnapshotEstimator",
    "ConstraintError",
    "ConstraintSizeLimitError",
    "LinearConstraints",
    "ObservabilityReport",
    "PseudoMeasurementModel",
    "Reference",
    "RollingAssimilationInfo",
    "RollingEstimatorConfig",
    "RollingMemory",
    "TemporalSolverKind",
    "TemporalStepEstimate",
    "UnsupportedNetworkError",
    "WLSConfig",
    "WLSResult",
    "WLSStatus",
    "augment_with_priors",
    "build_rolling_observation",
    "build_snapshot_observation",
    "diagnose_observability",
    "fit_service_priors",
    "linear_constraints",
    "model_from_measurement_data",
    "solve_wls_dense",
]
