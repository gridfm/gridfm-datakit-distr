"""Voltage-row integrity: every expected PF or OPF voltage label has exactly one row per node.

A converged power flow (``scenarios/node_results``) and a verified OPF label
(``opf/opf_node_results``, :func:`~gridfm_datakit_distr.opf.support.is_opf_label`) are read only
when they hold one row per node ``0..n_nodes-1`` of the scenario's variant, placed by
``node_idx``: a missing block or part, a missing or extra row, a duplicate keeping the same
total, a null, or a negative or out-of-range ``node_idx`` is a ``ValueError`` naming the table
and the scenario. The expected node count is the variant's ``variants/variants.n_nodes`` (read
once per part), never inferred from the observed rows, and only the requested batch is
inspected. Rows of scenarios without the label are ignored: a class-C OPF label without a
converged power flow, an unlabelled power flow, an earlier version's unverified dispatch. Valid
shuffled rows and repeated requested ids read as they are. The factor graph shares the check
(:func:`~gridfm_datakit_distr.io.reader.voltage_block`).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import OPF_TABLES, DatasetReader
from gridfm_datakit_distr.io.writer import part_key
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.opf.support import is_opf_label
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from tests.test_executor import catalog, config

PF_NODES = "scenarios/node_results"
OPF_NODES = "opf/opf_node_results"
OPF_META = "opf/opf_meta"
LABEL_STATUSES = ("Solve_Succeeded", "fixed_feasible")
CONTROL_KINDS = ("pv", "wind", "bess", "dg")

Row = dict[str, Any]
Change = Callable[[list[Row], Path], None]
Mutation = Callable[[int, int], Change]


# ----------------------------------------------------------------------------- the fixtures


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The small generated dataset of the reader tests: two networks, two variants each, five
    scenarios per variant, chunk size 2."""
    root = tmp_path_factory.mktemp("voltage_integrity")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


@pytest.fixture(scope="module")
def opf_dataset(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The dataset with OPF tables written by hand (no OPF solve), one part per chunk as the
    generator writes them. Every scenario has an ``opf/opf_meta`` row, cycling over four cases:
    two verified labels (``Solve_Succeeded``, ``fixed_feasible``), an infeasible solve with
    stray node rows, and an unverified ``Solve_Succeeded`` with corrupt stray rows (an earlier
    version's dispatch) — the last two are no label and their rows are ignored. A label's
    ``opf/opf_der`` rows are its control units (from ``scenarios/der``) and its node rows cover
    every node of its variant, in reverse node order for one label in two."""
    root = tmp_path_factory.mktemp("voltage_opf") / "d"
    shutil.copytree(dataset, root)
    reader = DatasetReader(root)
    counts = node_counts(root)
    ids = [int(s) for s in reader.meta.column("scenario_id").to_pylist()]
    meta = {int(r["scenario_id"]): r for r in reader.meta.to_pylist()}
    controls: dict[int, list[int]] = {}
    der = reader.rows("scenarios/der", ids, ["scenario_id", "element_idx", "der_type"]).to_pylist()
    for r in der:
        if r["der_type"] in CONTROL_KINDS:
            controls.setdefault(int(r["scenario_id"]), []).append(int(r["element_idx"]))
    parts: dict[str, dict[str, list[Row]]] = {}
    for n, sid in enumerate(ids):
        i, k, s = split_scenario_id(sid)
        rows = parts.setdefault(part_key(i, k, s // reader.chunk_size), {t: [] for t in OPF_TABLES})
        case = n % 4
        status = (LABEL_STATUSES[0], LABEL_STATUSES[1], "Infeasible_Problem_Detected",
                  LABEL_STATUSES[0])[case]  # fmt: skip
        label = case < 2
        rows[OPF_META].append(
            {
                "scenario_id": sid,
                "opf_status": status,
                "opf_class": "AB"[n % 2],
                "cost_preset": "economic",
                "source_c1": 1.0 + n,
                "source_c2": 0.5,
                "objective": 10.0 * n if label else None,
                "source_p_w": -2.0 * n if label else None,
                "verified": True if label else (False if case == 3 else None),
            }
        )
        n_nodes = counts[str(meta[sid]["variant_id"])]
        if label:
            for j, idx in enumerate(controls.get(sid, [])):
                rows["opf/opf_der"].append(
                    {
                        "scenario_id": sid,
                        "element_idx": idx,
                        "p_w": 100.0 * n + j,
                        "q_var": -0.5 * j,
                        "q_max_var": 4.0 + j,
                        "c1": 0.1 * j,
                        "c2": 0.01 * n,
                    }
                )
            nodes = list(range(n_nodes))
            if case == 1:
                nodes.reverse()  # valid shuffled rows, placed by node_idx
            for node in nodes:
                rows[OPF_NODES].append(
                    {
                        "scenario_id": sid,
                        "node_idx": node,
                        "v_re": 230.0 + n + node,
                        "v_im": -float(node),
                    }
                )
        elif case == 2:  # no label, but full rows: ignored
            for node in range(n_nodes):
                rows[OPF_NODES].append(
                    {
                        "scenario_id": sid,
                        "node_idx": node,
                        "v_re": 1.0,
                        "v_im": 0.0,
                    }
                )
        else:  # no label (unverified), corrupt stray rows: ignored
            for node in (-1, 10**6):
                rows[OPF_NODES].append(
                    {
                        "scenario_id": sid,
                        "node_idx": node,
                        "v_re": 1.0,
                        "v_im": 0.0,
                    }
                )
    for key, tables in parts.items():
        for name, rows_ in tables.items():
            if rows_:  # a chunk without rows of a table writes none
                (root / name).mkdir(parents=True, exist_ok=True)
                table = pa.Table.from_pylist(rows_, schema=schema.SCENARIO_TABLES[name])
                pq.write_table(table, root / name / f"part-{key}.parquet")
    return root


# -------------------------------------------------------------------------------- helpers


def node_counts(root: Path) -> dict[str, int]:
    """variant_id -> node count, from the ``variants/variants`` parts (the reader's metadata)."""
    counts: dict[str, int] = {}
    for path in sorted((root / "variants" / "variants").glob("part-*.parquet")):
        part = pq.read_table(path, columns=["variant_id", "n_nodes"])
        counts.update(
            zip(part["variant_id"].to_pylist(), part["n_nodes"].to_pylist(), strict=False)
        )
    return counts


def rewrite(root: Path, table: str, change: Change, *, keep_schema: bool = True) -> None:
    """Apply ``change`` to the rows of each part of ``table`` and write the part back, with its
    own schema unless ``keep_schema`` is false (a ``seed`` fingerprint is a full-range uint64,
    not inferred back; a null goes into an inferred, nullable column). A part left without rows
    is removed, as a chunk without rows of a table writes none)."""
    for path in sorted((root / table).glob("part-*.parquet")):
        part = pq.read_table(path)
        rows = part.to_pylist()
        change(rows, path)
        if rows:
            written = pa.Table.from_pylist(rows, schema=part.schema if keep_schema else None)
            pq.write_table(written, path)
        else:
            path.unlink()


def converged_ids(reader: DatasetReader) -> list[int]:
    """The scenarios with a converged power flow."""
    return [int(r["scenario_id"]) for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]


def opf_meta_rows(reader: DatasetReader) -> list[Row]:
    ids = [int(s) for s in reader.meta.column("scenario_id").to_pylist()]
    return reader.rows(OPF_META, ids, ["scenario_id", "opf_status", "verified"]).to_pylist()


def labelled_ids(reader: DatasetReader) -> list[int]:
    """The scenarios with a verified OPF label."""
    return [
        int(r["scenario_id"])
        for r in opf_meta_rows(reader)
        if is_opf_label(r["opf_status"], r["verified"])
    ]


def variant_of(reader: DatasetReader) -> dict[int, str]:
    return {int(r["scenario_id"]): str(r["variant_id"]) for r in reader.meta.to_pylist()}


def drop_rows(sid: int) -> Change:
    """Remove every row of ``sid``."""

    def change(rows: list[Row], path: Path) -> None:
        rows[:] = [r for r in rows if r["scenario_id"] != sid]

    return change


def set_pf_status(sid: int, status: str) -> Change:
    """Set the ``pf_status`` of ``sid``'s ``scenarios/scenario_meta`` row."""

    def change(rows: list[Row], path: Path) -> None:
        for r in rows:
            if r["scenario_id"] == sid:
                r["pf_status"] = status
                return

    return change


def corrupt_row(sid: int, change: Callable[[Row], None]) -> Change:
    """Apply ``change`` to the first row of ``sid``."""

    def apply(rows: list[Row], path: Path) -> None:
        for r in rows:
            if r["scenario_id"] == sid:
                change(r)
                return

    return apply


def copy_of(root: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "d"
    shutil.copytree(root, copy)
    return copy


def first_with_label(reader: DatasetReader, table: str) -> int:
    """The first scenario id with the table's label — a converged power flow for
    ``scenarios/node_results``, a verified OPF label for ``opf/opf_node_results`` — that the
    factor graph loads (a network state and a source voltage), so the refusal is asserted
    through both public routes."""
    meta = {int(r["scenario_id"]): r for r in reader.meta.to_pylist()}
    ids = converged_ids(reader) if table == PF_NODES else labelled_ids(reader)
    for sid in ids:
        if meta[sid]["state_id"] is not None and meta[sid]["source_v_pu"] is not None:
            return sid
    raise AssertionError(f"no {table} label the factor graph loads")


# --------------------------------------------- one row per node, through both public routes


def drop_one(sid: int, n_nodes: int) -> Change:
    """Remove the first row of ``sid``: one node without a row."""

    def change(rows: list[Row], path: Path) -> None:
        for n, r in enumerate(rows):
            if r["scenario_id"] == sid:
                del rows[n]
                return

    return change


def drop_all(sid: int, n_nodes: int) -> Change:
    """Remove every row of ``sid``: its whole block lost."""
    return drop_rows(sid)


def duplicate(sid: int, n_nodes: int) -> Change:
    """Renumber node 1's row to node 0: as many rows as nodes, one node twice, another none."""

    def change(rows: list[Row], path: Path) -> None:
        for r in rows:
            if r["scenario_id"] == sid and r["node_idx"] == 1:
                r["node_idx"] = 0
                return

    return change


def extra_row(sid: int, n_nodes: int) -> Change:
    """Insert a copy of the first row of ``sid``: one row too many."""

    def change(rows: list[Row], path: Path) -> None:
        for n, r in enumerate(rows):
            if r["scenario_id"] == sid:
                rows.insert(n + 1, dict(r))
                return

    return change


def negative_idx(sid: int, n_nodes: int) -> Change:
    """A negative ``node_idx``."""
    return corrupt_row(sid, lambda r: r.update(node_idx=-1))


def idx_at_count(sid: int, n_nodes: int) -> Change:
    """A ``node_idx`` equal to the node count, outside ``0..n_nodes-1``."""
    return corrupt_row(sid, lambda r: r.update(node_idx=n_nodes))


def null_value(sid: int, n_nodes: int) -> Change:
    """A null ``v_re``, written into an inferred, nullable column."""
    return corrupt_row(sid, lambda r: r.update(v_re=None))


@pytest.mark.parametrize("table", [PF_NODES, OPF_NODES])
@pytest.mark.parametrize(
    ("mutation", "detail", "keep_schema"),
    [
        (drop_one, "{m} rows for {n} nodes", True),
        (drop_all, "no row", True),
        (duplicate, r"nodes \[1\] without a row, nodes \[0\] with several", True),
        (extra_row, "{p} rows for {n} nodes", True),
        (negative_idx, r"node_idx \[-1\] outside", True),
        (idx_at_count, r"node_idx \[{n}\] outside", True),
        (null_value, "a null v_re", False),
    ],
)
def test_a_label_without_one_row_per_node_is_refused(
    table: str,
    mutation: Mutation,
    detail: str,
    keep_schema: bool,
    dataset: Path,
    opf_dataset: Path,
    tmp_path: Path,
) -> None:
    """A label without exactly one row per node is a ``ValueError`` naming the table and the
    scenario, through the reader and the factor graph alike: a row dropped, the whole block
    lost, a duplicate keeping the count, an extra row, a negative ``node_idx``, one equal to
    the node count, a null."""
    root = dataset if table == PF_NODES else opf_dataset
    reader = DatasetReader(root)
    sid = first_with_label(reader, table)
    n_nodes = node_counts(root)[variant_of(reader)[sid]]
    copy = copy_of(root, tmp_path)
    rewrite(copy, table, mutation(sid, n_nodes), keep_schema=keep_schema)
    expected = detail.format(n=n_nodes, m=n_nodes - 1, p=n_nodes + 1)
    match = rf"{table}: scenario {sid}: {expected}"
    copied = DatasetReader(copy)
    with pytest.raises(ValueError, match=match):
        list((copied.scenarios if table == PF_NODES else copied.opf_scenarios)([sid]))
    task = "pf" if table == PF_NODES else "opf"
    with pytest.raises(ValueError, match=match):
        FactorGraphDataset(copy, task=task, scenario_ids=[sid]).load([sid])


# ------------------------------------------------------------------- PF labels, the reader


def test_pf_rows_read_in_node_order_shuffled_and_repeated(dataset: Path, tmp_path: Path) -> None:
    """Valid rows read in node order whatever their stored order, and repeated requested ids
    repeat the scenario."""
    reader = DatasetReader(dataset)
    ids = converged_ids(reader)
    assert ids
    counts, variants = node_counts(dataset), variant_of(reader)
    baseline = {sc.scenario_id: sc.v for sc in reader.scenarios(ids)}
    assert all(v is not None for v in baseline.values())
    copy = copy_of(dataset, tmp_path)

    def shuffle(rows: list[Row], path: Path) -> None:
        rows.reverse()

    rewrite(copy, PF_NODES, shuffle)
    asked = [ids[0], ids[0], ids[-1]]
    got = list(DatasetReader(copy).scenarios(asked))
    assert [sc.scenario_id for sc in got] == asked
    for sc in got:
        assert sc.v is not None
        assert sc.v.size == counts[variants[sc.scenario_id]]
        np.testing.assert_array_equal(sc.v, baseline[sc.scenario_id])


def test_pf_rows_without_a_converged_power_flow_are_ignored(dataset: Path, tmp_path: Path) -> None:
    """A scenario without a converged power flow keeps no label: its node rows, missing or
    corrupt, are ignored, and its converged neighbours read."""
    reader = DatasetReader(dataset)
    ids = converged_ids(reader)
    assert len(ids) >= 3
    copy = copy_of(dataset, tmp_path)
    lost, corrupt = ids[0], ids[1]
    rewrite(copy, "scenarios/scenario_meta", set_pf_status(lost, "not_converged"))
    rewrite(copy, "scenarios/scenario_meta", set_pf_status(corrupt, "not_converged"))
    rewrite(copy, PF_NODES, drop_rows(lost))
    rewrite(copy, PF_NODES, corrupt_row(corrupt, lambda r: r.update(node_idx=-1)))
    reader = DatasetReader(copy)
    for sid in (lost, corrupt):
        (sc,) = reader.scenarios([sid])
        assert sc.v is None
    (sc,) = reader.scenarios([ids[2]])
    assert sc.v is not None


# ------------------------------------------------------------------ OPF labels, the reader


def test_opf_labels_read_in_node_order_shuffled_and_repeated(opf_dataset: Path) -> None:
    """A verified label's rows read in node order whatever their stored order; scenarios
    without a label read none, their stray rows ignored; repeated ids repeat the label."""
    reader = DatasetReader(opf_dataset)
    ids = [int(s) for s in reader.meta.column("scenario_id").to_pylist()]
    counts, variants = node_counts(opf_dataset), variant_of(reader)
    asked = [ids[0], ids[0], *ids[1:]]
    got = list(reader.opf_scenarios(asked))
    assert [o.scenario_id for o in got] == asked
    for o in got:
        n = ids.index(o.scenario_id)
        if is_opf_label(o.opf_status, o.verified):
            assert o.v is not None
            assert o.v.size == counts[variants[o.scenario_id]]
            expected = [complex(230.0 + n + node, -float(node)) for node in range(o.v.size)]
            assert o.v.tolist() == expected
        else:
            assert o.v is None


def test_opf_rows_without_a_verified_label_are_ignored(opf_dataset: Path) -> None:
    """The stray rows of an infeasible solve and the corrupt rows of an unverified dispatch
    (an earlier version's) are ignored: no label, no error."""
    reader = DatasetReader(opf_dataset)
    unlabelled = [
        int(r["scenario_id"])
        for r in opf_meta_rows(reader)
        if not is_opf_label(r["opf_status"], r["verified"])
    ]
    assert unlabelled
    for o in reader.opf_scenarios(unlabelled):
        assert o.v is None
        assert o.der_p_w.size == 0


def test_class_c_opf_label_without_a_power_flow(opf_dataset: Path, tmp_path: Path) -> None:
    """A verified OPF label without a converged power flow: the OPF rows are checked and read,
    the PF rows are not expected — independently."""
    reader = DatasetReader(opf_dataset)
    sid = labelled_ids(reader)[0]
    n_nodes = node_counts(opf_dataset)[variant_of(reader)[sid]]
    copy = copy_of(opf_dataset, tmp_path)
    rewrite(copy, "scenarios/scenario_meta", set_pf_status(sid, "not_converged"))
    rewrite(copy, PF_NODES, drop_rows(sid))
    reader = DatasetReader(copy)
    (sc,) = reader.scenarios([sid])
    assert sc.v is None
    (o,) = reader.opf_scenarios([sid])
    assert o.v is not None
    assert o.v.size == n_nodes
    # and the other way: a converged power flow whose OPF rows are corrupt still reads
    other = next(s for s in labelled_ids(reader) if s != sid)
    rewrite(copy, OPF_NODES, corrupt_row(other, lambda r: r.update(node_idx=-1)))
    (sc,) = DatasetReader(copy).scenarios([other])
    assert sc.v is not None
    with pytest.raises(ValueError, match=rf"opf/opf_node_results: scenario {other}: node_idx"):
        list(DatasetReader(copy).opf_scenarios([other]))


def test_a_verified_label_without_opf_der_rows_is_refused(
    opf_dataset: Path, tmp_path: Path
) -> None:
    """A verified label whose ``opf/opf_der`` rows are gone (a lost chunk part) must not read
    silently as units drawing nothing: ``opf_scenarios`` refuses, naming the scenario; the other
    labels read as before."""
    reader = DatasetReader(opf_dataset)
    sid = labelled_ids(reader)[0]
    copy = copy_of(opf_dataset, tmp_path)
    rewrite(copy, "opf/opf_der", drop_rows(sid))
    with pytest.raises(
        ValueError, match=rf"scenario {sid} has a verified OPF label but no opf/opf_der row"
    ):
        list(DatasetReader(copy).opf_scenarios([sid]))
    rest = [s for s in labelled_ids(reader) if s != sid]
    assert rest
    for o in DatasetReader(copy).opf_scenarios(rest):
        assert o.der_p_w.size


def test_node_voltages_refuses_nulls_and_duplicate_blocks() -> None:
    """``node_voltages`` refuses a null voltage and two blocks of one scenario: a duplicated
    block would otherwise read as two scenarios sharing one id."""
    from gridfm_datakit_distr.io.reader import node_voltages

    def block(sid: int) -> list[Row]:
        return [
            {"scenario_id": sid, "node_idx": node, "v_re": 1.0, "v_im": 0.0} for node in range(2)
        ]

    sids, v = node_voltages(pa.Table.from_pylist(block(1) + block(2)), 2, "where")
    assert sids.tolist() == [1, 2]
    assert v.shape == (2, 2)
    null_v = pa.Table.from_pylist([{**block(1)[0], "v_re": None}, block(1)[1], *block(2)])
    with pytest.raises(ValueError, match="where: a null v_re"):
        node_voltages(null_v, 2, "where")
    with pytest.raises(ValueError, match="where: two blocks of one scenario"):
        node_voltages(pa.Table.from_pylist(block(1) + block(1)), 2, "where")
