"""Score a Parquet file of predictions against a dataset's labels: power flow (node voltages,
:func:`~gridfm_datakit_distr.evaluation.metrics.evaluate_pf_scenario`) or OPF (the dispatch,
:func:`~gridfm_datakit_distr.evaluation.opf.evaluate_opf_scenario`), over the scenarios of a split
or every scenario predicted.

Predictions have the columns of the dataset's own label tables, so those score themselves
without error; other columns are ignored:

- ``pf``: ``scenario_id`` (int64), ``node_idx`` (int32 or int64), ``v_re``, ``v_im`` (float32 or
  float64, V), one row per node of the scenario's variant: ``scenarios/node_results``;
- ``opf``: ``scenario_id``, ``element_idx``, ``p_w``, ``q_var`` (W, var), one row per PV unit,
  wind unit and dispatchable generator of the scenario's label: ``opf/opf_der``. A scenario
  without such units has no rows; it is scored (the power flow at its stored set-points) when a
  split selects it.

Imports neither the engine nor CasADi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.metrics import (
    PFMetrics,
    PFScenarioEvaluation,
    aggregate_pf,
    evaluate_pf_scenario,
    to_plain,
)
from gridfm_datakit_distr.evaluation.opf import (
    OPFDispatch,
    OPFMetrics,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    aggregate_opf,
    evaluate_opf_scenario,
)
from gridfm_datakit_distr.evaluation.splits import (
    PF_LABEL_STATUS,
    SPLIT_SCHEMA,
    SPLITS,
    make_splits,
    read_splits,
)
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.schema import check_schema
from gridfm_datakit_distr.opf.support import LABEL_STATUSES, TOLERANCE_PU

Task = Literal["pf", "opf"]
IntArray = NDArray[np.int64]
PREDICTION_COLUMNS: dict[str, tuple[str, str, str, str]] = {
    "pf": ("scenario_id", "node_idx", "v_re", "v_im"),
    "opf": ("scenario_id", "element_idx", "p_w", "q_var"),
}
"""Per task: the scenario, the node or unit, and the two values of each row."""
_TYPES: tuple[tuple[pa.DataType, ...], ...] = (
    (pa.int64(),), (pa.int32(), pa.int64()), (pa.float32(), pa.float64()),
    (pa.float32(), pa.float64()),
)  # fmt: skip
"""The types allowed in each of :data:`PREDICTION_COLUMNS`; the last is the one read."""
BATCH_SIZE = 256
"""Scenarios read and scored at a time."""


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """The metrics of a file of predictions, and what they were computed on."""

    dataset: str
    predictions: str
    task: str
    split: str | None
    """The split scored; None: every scenario of the split table, or every one predicted."""
    n_scenarios: int
    voltage_limits_pu: tuple[float, float]
    """``networks.voltage_limits`` of the dataset: ``vmin_pu``, ``vmax_pu``."""
    metrics: PFMetrics | OPFMetrics

    def to_dict(self) -> dict[str, Any]:
        """Plain Python values (``json.dumps`` writes them; NaN where undefined)."""
        out = to_plain(self)
        assert isinstance(out, dict)
        return out


def evaluate_predictions(
    dataset: Path,
    predictions: Path,
    task: Task = "pf",
    *,
    splits: Path | pa.Table | None = None,
    split: str | None = None,
    tol_pu: float = TOLERANCE_PU,
) -> EvaluationResult:
    """Score ``predictions`` (a Parquet file or a directory of ``*.parquet`` parts; module
    docstring) against the labels of ``dataset`` for ``task``.

    Scenarios, as :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraphDataset` selects
    them: the rows of ``splits`` (a :data:`~gridfm_datakit_distr.evaluation.splits.SPLIT_SCHEMA`
    table or the path of one), those of ``split`` if given; with ``split`` alone, that split of
    ``make_splits(dataset, task=task)`` (``in_distribution``); with neither, every scenario
    predicted. Predicted scenarios outside the selection are ignored. Each is scored at the
    model of its network state (``DatasetReader.state_model``), against the voltage limits of
    the dataset's manifest; ``tol_pu`` is the OPF's feasibility tolerance.

    ``ValueError`` on an invalid argument or schema, a selected scenario without a label of
    ``task``, an empty selection, a duplicate row, and a selected scenario whose rows miss a node
    or unit of its label or name one it does not have."""
    if task not in PREDICTION_COLUMNS:
        raise ValueError(f"task must be 'pf' or 'opf', not {task!r}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    rows = _predictions(predictions, PREDICTION_COLUMNS[task])
    reader = DatasetReader(dataset)
    labelled = _labelled(reader, task)
    ids = rows.to_table(columns=["scenario_id"])
    if ids.column("scenario_id").null_count:
        raise ValueError(f"{predictions}: null values in scenario_id")
    predicted = np.unique(_column(ids, "scenario_id"))
    if splits is None and split is None:
        chosen = predicted
    else:
        if isinstance(splits, pa.Table):
            check_schema(splits, SPLIT_SCHEMA, "splits")
            table = splits
        elif splits is not None:
            table = read_splits(Path(splits))
        else:
            table = make_splits(dataset, task=task)
        if split is not None:
            table = table.filter(pc.equal(table["split"], pa.scalar(split)))
        chosen = np.unique(_column(table, "scenario_id"))
    unlabelled = np.setdiff1d(chosen, labelled)
    if unlabelled.size:
        raise ValueError(f"{dataset}: no {task} label for scenarios {unlabelled[:5].tolist()}"
                         f"{' ...' if unlabelled.size > 5 else ''} (splits made with "
                         f"task={task!r} select the labelled ones)")  # fmt: skip
    if chosen.size == 0:
        raise ValueError(f"{predictions}: no scenario to evaluate")
    needed = chosen  # opf: the scenarios with units; one without has no rows
    if task == "opf":
        needed = np.unique(_column(reader.rows("opf/opf_der", chosen.tolist(), ["scenario_id"]),
                                   "scenario_id"))  # fmt: skip
    missing = np.setdiff1d(needed, predicted)
    if missing.size:
        raise ValueError(f"{predictions}: no predictions for scenarios {missing[:5].tolist()}"
                         f"{' ...' if missing.size > 5 else ''} ({missing.size} of "
                         f"{needed.size})")  # fmt: skip
    limits = reader.manifest.config["networks"]["voltage_limits"]
    vmin, vmax = float(limits["vmin_pu"]), float(limits["vmax_pu"])
    pf: list[PFScenarioEvaluation] = []
    opf: list[OPFScenarioEvaluation] = []
    for a in range(0, chosen.size, BATCH_SIZE):
        batch = chosen[a : a + BATCH_SIZE].tolist()
        found = _batch(rows, batch, PREDICTION_COLUMNS[task], predictions)
        if task == "pf":
            pf.extend(_pf(reader, batch, found, vmin, vmax))
        else:
            opf.extend(_opf(reader, batch, found, tol_pu))
    metrics = aggregate_pf(pf) if task == "pf" else aggregate_opf(opf)
    return EvaluationResult(
        str(dataset), str(predictions), task, split, metrics.n_scenarios, (vmin, vmax), metrics
    )


def _predictions(path: Path, columns: tuple[str, ...]) -> ds.Dataset:
    """The prediction rows at ``path``, ``columns`` alone at their widest type, each file's
    schema checked (``ValueError``)."""
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"{path}: no *.parquet file")
    for f in files:
        schema = pq.read_schema(f)
        for name, types in zip(columns, _TYPES, strict=True):
            if name not in schema.names:
                raise ValueError(f"{f}: no column {name!r} (needs {', '.join(columns)})")
            if schema.field(name).type not in types:
                raise ValueError(f"{f}: column {name!r} is {schema.field(name).type}, not "
                                 f"{' or '.join(map(str, types))}")  # fmt: skip
    widest = pa.schema([(name, types[-1]) for name, types in zip(columns, _TYPES, strict=True)])
    return ds.dataset([str(f) for f in files], format="parquet", schema=widest)


def _column(table: pa.Table, name: str) -> IntArray:
    return np.asarray(table.column(name).to_numpy(), dtype=np.int64)


def _labelled(reader: DatasetReader, task: str) -> IntArray:
    """The scenarios with a label of ``task``."""
    meta = reader.meta
    if task == "pf":
        done = meta.filter(pc.equal(meta["pf_status"], pa.scalar(PF_LABEL_STATUS)))
        return _column(done, "scenario_id")
    try:
        opf = read_table(reader.root / "opf" / "opf_meta", columns=["scenario_id", "opf_status"])
    except FileNotFoundError:
        raise ValueError(f"{reader.root}: no OPF labels (no opf/opf_meta)") from None
    return _column(opf.filter(pc.is_in(opf["opf_status"], pa.array(sorted(LABEL_STATUSES)))),
                   "scenario_id")  # fmt: skip


@dataclass(frozen=True, slots=True)
class _Rows:
    """A batch's prediction rows sorted by scenario and key; each scenario's slice."""

    key: IntArray
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    spans: dict[int, slice]

    def of(self, sid: int) -> slice:
        return self.spans.get(sid, slice(0, 0))


def _batch(rows: ds.Dataset, batch: list[int], columns: tuple[str, ...], where: Path) -> _Rows:
    """The rows of the scenarios ``batch``: ``ValueError`` on a null or a duplicate."""
    sid_name, key_name, x_name, y_name = columns
    table = rows.to_table(filter=pc.field(sid_name).isin(batch))
    nulls = [name for name in columns if table.column(name).null_count]
    if nulls:
        raise ValueError(f"{where}: null values in {', '.join(nulls)}")
    table = table.sort_by([(sid_name, "ascending"), (key_name, "ascending")])
    sids, key = _column(table, sid_name), _column(table, key_name)
    dup = np.flatnonzero((sids[1:] == sids[:-1]) & (key[1:] == key[:-1]))
    if dup.size:
        pairs = [(int(sids[i]), int(key[i])) for i in dup[:5]]
        raise ValueError(f"{where}: duplicate rows for ({sid_name}, {key_name}) {pairs}")
    found, starts = np.unique(sids, return_index=True)
    bounds = np.append(starts, sids.size).tolist()  # no rows: no scenario (units none)
    spans = {
        s: slice(a, b) for s, a, b in zip(found.tolist(), bounds[:-1], bounds[1:], strict=True)
    }
    x = np.asarray(table.column(x_name).to_numpy(), dtype=np.float64)
    y = np.asarray(table.column(y_name).to_numpy(), dtype=np.float64)
    return _Rows(key, x, y, spans)


def _check_keys(sid: int, found: IntArray, expected: IntArray, name: str) -> None:
    """``ValueError`` unless the predicted ``found`` (no duplicates) are ``expected``."""
    missing, unknown = np.setdiff1d(expected, found), np.setdiff1d(found, expected)
    problems = [f"{what} {name} {ids[:5].tolist()}"
                for what, ids in (("no prediction for", missing), ("unknown", unknown))
                if ids.size]  # fmt: skip
    if problems:
        raise ValueError(f"scenario {sid}: {'; '.join(problems)}")


def _pf(
    reader: DatasetReader, batch: list[int], rows: _Rows, vmin: float, vmax: float
) -> list[PFScenarioEvaluation]:
    out = []
    for sc in reader.scenarios(batch):
        assert sc.v is not None  # labelled
        span = rows.of(sc.scenario_id)
        _check_keys(sc.scenario_id, rows.key[span], np.arange(sc.v.size), "node_idx")
        v = rows.x[span] + 1j * rows.y[span]  # sorted, complete: node order
        model = reader.state_model(sc)
        out.append(evaluate_pf_scenario(sc, v, vmin, vmax, model_at_state=model))
    return out


def _opf(
    reader: DatasetReader, batch: list[int], rows: _Rows, tol_pu: float
) -> list[OPFScenarioEvaluation]:
    specs = OPFScenarioSpec.from_dataset(reader, batch)
    out = []
    for sc in reader.scenarios(batch):
        spec, model = specs[sc.scenario_id], reader.state_model(sc)
        idx = {e.name: e.idx for e in model.elements}
        expected = np.array([idx[name] for name in spec.names], dtype=np.int64)
        span = rows.of(sc.scenario_id)
        key = rows.key[span]
        _check_keys(sc.scenario_id, key, expected, "element_idx")
        order = np.searchsorted(key, expected)  # key sorted: the spec's order (PV, wind, DG)
        p, q = rows.x[span][order], rows.y[span][order]
        a, b = len(spec.pv_names), len(spec.pv_names) + len(spec.wind_names)
        dispatch = OPFDispatch(
            pv_p_w=p[:a], pv_q_var=q[:a], wind_p_w=p[a:b], wind_q_var=q[a:b],
            dg_p_w=p[b:], dg_q_var=q[b:],
        )  # fmt: skip
        out.append(evaluate_opf_scenario(sc, spec, dispatch, model_at_state=model, tol_pu=tol_pu))
    return out
