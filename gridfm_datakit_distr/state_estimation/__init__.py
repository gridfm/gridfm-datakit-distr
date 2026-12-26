"""Distribution system state estimation: constraints, observability, WLS solvers, and priors."""

from __future__ import annotations

from gridfm_datakit_distr.state_estimation.constraints import (
    AmbiguousReferenceError,
    ConstraintError,
    ConstraintResidual,
    ConstraintSizeLimitError,
    LinearConstraints,
    Reference,
    StateCoordinates,
    UnsupportedNetworkError,
    constraint_residual,
    linear_constraints,
    model_from_measurement_data,
)
from gridfm_datakit_distr.state_estimation.observability import (
    ObservabilityReport,
    diagnose_observability,
)
from gridfm_datakit_distr.state_estimation.priors import (
    FallbackPolicy,
    PriorAugmentationResult,
    PriorProvenance,
    PseudoMeasurementModel,
    ServicePrior,
    augment_with_priors,
    fit_service_priors,
    fit_service_priors_from_samples,
)
from gridfm_datakit_distr.state_estimation.robust import (
    CalibratedThreshold,
    RobustWLSConfig,
    RobustWLSResult,
    calibrate_bad_data_threshold,
    flag_bad_data,
    precision_recall_f1,
    score_bad_data_detection,
    solve_robust_wls,
)
from gridfm_datakit_distr.state_estimation.sparse import (
    SparseWLSConfig,
    SparseWLSResult,
    solve_wls_sparse,
)
from gridfm_datakit_distr.state_estimation.wls import (
    WLSConfig,
    WLSResult,
    WLSStatus,
    solve_wls_dense,
)

__all__ = [
    "AmbiguousReferenceError",
    "CalibratedThreshold",
    "ConstraintError",
    "ConstraintResidual",
    "ConstraintSizeLimitError",
    "FallbackPolicy",
    "LinearConstraints",
    "ObservabilityReport",
    "PriorAugmentationResult",
    "PriorProvenance",
    "PseudoMeasurementModel",
    "Reference",
    "RobustWLSConfig",
    "RobustWLSResult",
    "ServicePrior",
    "SparseWLSConfig",
    "SparseWLSResult",
    "StateCoordinates",
    "UnsupportedNetworkError",
    "WLSConfig",
    "WLSResult",
    "WLSStatus",
    "augment_with_priors",
    "calibrate_bad_data_threshold",
    "constraint_residual",
    "diagnose_observability",
    "fit_service_priors",
    "fit_service_priors_from_samples",
    "flag_bad_data",
    "linear_constraints",
    "model_from_measurement_data",
    "precision_recall_f1",
    "score_bad_data_detection",
    "solve_robust_wls",
    "solve_wls_dense",
    "solve_wls_sparse",
]
