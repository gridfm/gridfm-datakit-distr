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
from gridfm_datakit_distr.state_estimation.wls import (
    WLSConfig,
    WLSResult,
    WLSStatus,
    solve_wls_dense,
)

__all__ = [
    "AmbiguousReferenceError",
    "ConstraintError",
    "ConstraintSizeLimitError",
    "LinearConstraints",
    "ObservabilityReport",
    "PseudoMeasurementModel",
    "Reference",
    "UnsupportedNetworkError",
    "WLSConfig",
    "WLSResult",
    "WLSStatus",
    "augment_with_priors",
    "diagnose_observability",
    "fit_service_priors",
    "linear_constraints",
    "model_from_measurement_data",
    "solve_wls_dense",
]
