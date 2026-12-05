"""Evaluation protocol: benchmark splits and metrics of predictions against a dataset's labels.

Importing this package imports neither the engine nor CasADi.
"""

from gridfm_datakit_distr.evaluation.metrics import (
    ConfusionCounts,
    ErrorSummary,
    PFMetrics,
    PFScenarioEvaluation,
    aggregate_pf,
    evaluate_pf_scenario,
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
    "ErrorSummary",
    "PFMetrics",
    "PFScenarioEvaluation",
    "SplitRegime",
    "aggregate_pf",
    "evaluate_pf_scenario",
    "make_splits",
    "read_splits",
    "split_counts",
    "write_splits",
]
