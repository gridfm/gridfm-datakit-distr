"""Evaluation protocol: benchmark splits and metrics of predictions against a dataset's labels;
:func:`evaluate_predictions` scores a Parquet file of them (``gridfm_datakit_distr evaluate``),
:func:`evaluate_dsse` state estimates against the references of
:func:`iter_reference_samples` (``gridfm_datakit_distr dsse-evaluate``).

Importing this package imports neither the engine nor CasADi.
"""

from gridfm_datakit_distr.evaluation.dsse_dataset import iter_reference_samples, reference_sample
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
from gridfm_datakit_distr.evaluation.state_estimation import (
    DSSEEvaluationReport,
    EstimateRecord,
    EstimateStatus,
    PairedComparison,
    ReferenceSample,
    StatusCounts,
    align_reference_frame,
    alignment_reference,
    compare_dsse_reports,
    evaluate_dsse,
    evaluate_flat_baseline,
    nominal_flat_voltage,
)

__all__ = [
    "OPF_LABEL_STATUSES",
    "PREDICTION_COLUMNS",
    "SPLIT_SCHEMA",
    "TEMPORAL_REGIMES",
    "ConfusionCounts",
    "DSSEEvaluationReport",
    "DispatchError",
    "ErrorSummary",
    "EstimateRecord",
    "EstimateStatus",
    "EvaluationResult",
    "OPFDispatch",
    "OPFMetrics",
    "OPFScenarioEvaluation",
    "OPFScenarioSpec",
    "PFMetrics",
    "PFScenarioEvaluation",
    "PairedComparison",
    "ReferenceSample",
    "SplitRegime",
    "StatusCounts",
    "TemporalRegime",
    "TemporalSplitReport",
    "ValueSummary",
    "aggregate_opf",
    "aggregate_pf",
    "align_reference_frame",
    "alignment_reference",
    "compare_dsse_reports",
    "denormalize_opf_dispatch",
    "dispatch_error",
    "evaluate_dsse",
    "evaluate_flat_baseline",
    "evaluate_opf",
    "evaluate_opf_dispatch",
    "evaluate_opf_scenario",
    "evaluate_pf",
    "evaluate_pf_scenario",
    "evaluate_predictions",
    "iter_reference_samples",
    "make_splits",
    "make_temporal_splits",
    "nominal_flat_voltage",
    "read_splits",
    "reference_sample",
    "split_counts",
    "write_splits",
]
