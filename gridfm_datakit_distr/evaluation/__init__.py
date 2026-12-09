"""Evaluation protocol: benchmark splits and metrics of predictions against a dataset's labels.

Importing this package imports neither the engine nor CasADi.
"""

from gridfm_datakit_distr.evaluation.metrics import (
    ConfusionCounts,
    ErrorSummary,
    PFMetrics,
    PFScenarioEvaluation,
    ValueSummary,
    aggregate_pf,
    evaluate_pf_scenario,
)
from gridfm_datakit_distr.evaluation.opf import (
    DispatchError,
    OPFDispatch,
    OPFMetrics,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    aggregate_opf,
    dispatch_error,
    evaluate_opf_dispatch,
    evaluate_opf_scenario,
)
from gridfm_datakit_distr.evaluation.splits import (
    OPF_LABEL_STATUSES,
    SPLIT_SCHEMA,
    SplitRegime,
    make_splits,
    read_splits,
    split_counts,
    write_splits,
)

__all__ = [
    "OPF_LABEL_STATUSES",
    "SPLIT_SCHEMA",
    "ConfusionCounts",
    "DispatchError",
    "ErrorSummary",
    "OPFDispatch",
    "OPFMetrics",
    "OPFScenarioEvaluation",
    "OPFScenarioSpec",
    "PFMetrics",
    "PFScenarioEvaluation",
    "SplitRegime",
    "ValueSummary",
    "aggregate_opf",
    "aggregate_pf",
    "dispatch_error",
    "evaluate_opf_dispatch",
    "evaluate_opf_scenario",
    "evaluate_pf_scenario",
    "make_splits",
    "read_splits",
    "split_counts",
    "write_splits",
]
