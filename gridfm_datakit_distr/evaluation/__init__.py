"""Evaluation protocol: benchmark splits and metrics of predictions against a dataset's labels;
:func:`evaluate_predictions` scores a Parquet file of them (``gridfm_datakit_distr evaluate``).

Importing this package imports neither the engine nor CasADi.
"""

from gridfm_datakit_distr.evaluation.factor_graph import (
    denormalize_opf_dispatch,
    evaluate_opf,
    evaluate_pf,
)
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
from gridfm_datakit_distr.evaluation.runner import (
    PREDICTION_COLUMNS,
    EvaluationResult,
    evaluate_predictions,
)
from gridfm_datakit_distr.evaluation.splits import (
    OPF_LABEL_STATUSES,
    SPLIT_SCHEMA,
    TEMPORAL_REGIMES,
    SplitRegime,
    TemporalRegime,
    TemporalSplitReport,
    make_splits,
    make_temporal_splits,
    read_splits,
    split_counts,
    write_splits,
)

__all__ = [
    "OPF_LABEL_STATUSES",
    "PREDICTION_COLUMNS",
    "SPLIT_SCHEMA",
    "TEMPORAL_REGIMES",
    "ConfusionCounts",
    "DispatchError",
    "ErrorSummary",
    "EvaluationResult",
    "OPFDispatch",
    "OPFMetrics",
    "OPFScenarioEvaluation",
    "OPFScenarioSpec",
    "PFMetrics",
    "PFScenarioEvaluation",
    "SplitRegime",
    "TemporalRegime",
    "TemporalSplitReport",
    "ValueSummary",
    "aggregate_opf",
    "aggregate_pf",
    "denormalize_opf_dispatch",
    "dispatch_error",
    "evaluate_opf",
    "evaluate_opf_dispatch",
    "evaluate_opf_scenario",
    "evaluate_pf",
    "evaluate_pf_scenario",
    "evaluate_predictions",
    "make_splits",
    "make_temporal_splits",
    "read_splits",
    "split_counts",
    "write_splits",
]
