"""Reference loader and closed loop: the stored tables determine the stored voltages."""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation.splits import make_splits
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.model_parquet import with_zip_columns
from gridfm_datakit_distr.io.reader import (
    META_COLUMNS,
    OPF_DER_COLUMNS,
    OPF_META_COLUMNS,
    OPF_TABLES,
    DatasetReader,
    VariantTables,
)
from gridfm_datakit_distr.io.writer import STATE_TABLES, DatasetWriter, parse_part_key, part_key
from gridfm_datakit_distr.model.ids import split_scenario_id, split_variant_id
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.stats.physics import physics
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from gridfm_datakit_distr.views.posseq_export import export_posseq
from gridfm_datakit_distr.views.stored import PosSeqSettings, VariantStore
from tests.test_executor import catalog, config


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("reader")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def test_the_source_is_in_the_variant_row(dataset: Path) -> None:
    """One ``variants/variants`` row per variant, its source as typed lists (no JSON)."""
    variants = pq.read_table(dataset / "variants" / "variants")
    schema.check_schema(variants, schema.VARIANTS, "variants/variants")
    assert variants.num_rows == len(set(variants["variant_id"].to_pylist())) == 4
    for row in variants.to_pylist():  # three conductors at 1 pu of the source's base voltage
        assert row["source_positions"] == [0, 1, 2]
        e = np.array(row["source_e_re"]) + 1j * np.array(row["source_e_im"])
        assert np.allclose(e[1:] / e[:-1], np.exp(-2j * np.pi / 3))
        assert {len(row[f"source_yprim_{c}"]) for c in ("row", "col", "g", "b")} == {9}


def test_the_closed_loop_reproduces_the_stored_voltages(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    meta = reader.meta.to_pylist()
    ids = [r["scenario_id"] for r in meta if r["pf_status"] == "converged"]
    assert len(ids) >= len(meta) // 2
    for sc in reader.scenarios(ids):
        result = closed_loop(sc)
        assert result.max_dv_pu <= 1e-6, (sc.variant.variant_id, result)


def test_a_unit_without_voltage_across_it_is_named(dataset: Path) -> None:
    """A unit drawing power across zero voltage (0/0) is reported as such, not as a power flow
    that does not settle."""
    reader = DatasetReader(dataset)
    sid = next(r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged")
    (sc,) = reader.scenarios([sid])
    idx = next(iter(sc.s_drawn))
    x = sc.variant.branches[idx][0][0]
    shorted = replace(sc.variant, branches={**sc.variant.branches, idx: [(x, x)]})
    with pytest.raises(ValueError, match="no voltage across"):
        closed_loop(replace(sc, variant=shorted))
    # a unit at zero power draws no current, whatever its voltage (a PV unit at night on a dead
    # section): no 0/0
    idle = replace(sc, variant=shorted, s_drawn={**sc.s_drawn, idx: 0j})
    assert np.isfinite(closed_loop(idle).max_dv_pu)


def test_the_reader_imports_no_engine() -> None:
    code = (
        "import sys, gridfm_datakit_distr.io.reader, gridfm_datakit_distr.validate.closed_loop\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('opendssdirect', 'dss', 'casadi')"
        " or m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _read_back(root: Path, cfg: GenerationConfig) -> dict[str, Any]:
    """What the reader, the statistics and the stored view make of a dataset."""
    reader = DatasetReader(root)
    ids = reader.meta.column("scenario_id").to_pylist()
    y = {
        sc.scenario_id: sc.y_state.toarray()
        for sc in reader.scenarios(ids)
        if sc.y_state is not None
    }
    stats = {
        nid: (s.summary(), {k: h.counts.tolist() for k, h in s.histograms.items()})
        for nid, s in physics(root, 0.95, 1.05).items()
    }
    currents = {}
    for i, k in itertools.product((0, 1), (0, 1)):
        for _, scenarios in VariantStore(root, i, k, PosSeqSettings.from_config(cfg)).chunks():
            currents.update({o.scenario_id: o.i_pd for o in scenarios})
    return {"y": y, "stats": stats, "currents": currents}


def test_an_unfinished_dataset_reads_as_the_finished_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before its state parts are merged a state can sit in several parts (every chunk that met
    it): read as merged, by the same rule. Two layouts: parts only (a run killed before
    finalisation) and a merged file plus newer parts (a resumed run killed again)."""
    cfg, cat = config(), catalog(tmp_path)
    parts = tmp_path / "parts"
    with monkeypatch.context() as m:
        m.setattr(DatasetWriter, "consolidate_states", lambda self: None)
        generate(cfg, parts, catalog=cat, root=tmp_path)
    for t in STATE_TABLES:  # a later chunk of t/reg that met the states of its first chunk
        for p in (parts / t).glob("part-00001-0000-00000.parquet"):
            shutil.copy(p, p.with_name("part-00001-0000-00009.parquet"))
    holders = Counter(
        s
        for p in (parts / "states" / "states").glob("part-*.parquet")
        for s in set(pq.read_table(p, columns=["state_id"]).column("state_id").to_pylist())
    )
    assert max(holders.values()) > 1
    finished = tmp_path / "finished"
    shutil.copytree(parts, finished)
    DatasetWriter(finished).consolidate_states()
    mixed, held = tmp_path / "mixed", tmp_path / "held"
    shutil.copytree(parts, mixed)
    later = [
        p
        for t in STATE_TABLES
        for p in (mixed / t).glob("part-*.parquet")
        if p.stem[-5:] != "00000"
    ]
    assert later
    for p in later:
        (held / p.relative_to(mixed)).parent.mkdir(parents=True, exist_ok=True)
        p.rename(held / p.relative_to(mixed))
    DatasetWriter(mixed).consolidate_states()  # chunk 0's states only
    for p in later:
        p.parent.mkdir(parents=True, exist_ok=True)
        (held / p.relative_to(mixed)).rename(p)
    expected = _read_back(finished, cfg)
    assert expected["y"]
    assert expected["currents"]
    for root in (parts, mixed):
        got = _read_back(root, cfg)
        assert got["stats"] == expected["stats"], root.name
        for name in ("y", "currents"):
            assert got[name].keys() == expected[name].keys(), (root.name, name)
            for sid, value in expected[name].items():
                assert np.array_equal(got[name][sid], value), (root.name, name, sid)


def test_the_state_admittance_is_assembled_from_its_yprims(dataset: Path) -> None:
    """Y_state is the matrix of the model at the scenario's state (the variant's tap-independent
    Yprims, the state's tap-dependent ones), assembled once per state: the scenarios of a state
    share it. t/reg's settled taps give states of different matrices."""
    reader = DatasetReader(dataset)
    held: dict[str, Any] = {}
    reg: dict[str, Any] = {}
    for sc in reader.scenarios(reader.meta.column("scenario_id").to_pylist()):
        if sc.state_id is None:
            assert sc.y_state is None
            continue
        assert sc.y_state is held.setdefault(sc.state_id, sc.y_state)
        i, k, _ = split_scenario_id(sc.scenario_id)
        stored = VariantTables(dataset, part_key(i, k))
        assert stored.variant_id == sc.variant.variant_id
        assert (sc.y_state != stored.model(sc.state_id).ybus()).nnz == 0, sc.state_id
        if sc.variant.variant_id == "t/reg/v0000":
            reg[sc.state_id] = sc.y_state
    first, *others = reg.values()
    assert any((first != y).nnz for y in others)


def test_a_variant_is_read_once_for_its_states(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``variant`` then ``state_model`` of its scenarios: one ``VariantTables`` and one read of
    ``variants/nodes`` per variant, and the same models as a new ``VariantTables``."""
    from gridfm_datakit_distr.io import reader as reader_module

    built: Counter[str] = Counter()
    nodes: Counter[str] = Counter()
    real_init, real_part = reader_module.VariantTables.__init__, reader_module._part

    def init(self: VariantTables, root: Path, key: str, version: str | None = None) -> None:
        built[key] += 1
        real_init(self, root, key, version)

    def part(root: Path, table: str, key: str) -> Any:
        nodes[key] += table == "variants/nodes"
        return real_part(root, table, key)

    monkeypatch.setattr(reader_module.VariantTables, "__init__", init)
    monkeypatch.setattr(reader_module, "_part", part)
    reader = DatasetReader(dataset)
    scenarios = [sc for sc in reader.scenarios(reader.meta.column("scenario_id").to_pylist())
                 if sc.state_id is not None]  # fmt: skip
    for sc in scenarios:
        model = reader.state_model(sc)
        assert model is reader.state_model(sc)
    variants = {sc.variant.part_key for sc in scenarios}
    assert len(variants) >= 2
    assert dict(built) == dict.fromkeys(variants, 1)
    assert sorted(nodes.values()) == [1] * len(variants)
    monkeypatch.undo()
    for sc in scenarios:
        expected = VariantTables(dataset, sc.variant.part_key)
        assert (reader.state_model(sc).ybus() != expected.model(sc.state_id).ybus()).nnz == 0


def test_a_dataset_of_another_major_schema_is_refused(dataset: Path, tmp_path: Path) -> None:
    """A 1.x dataset stores other tables: the reader and the dataset commands name its version."""
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = "1.0.0"
    (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"schema 1\.0\.0.*reads schema 2\."):
        DatasetReader(copy)
    result = CliRunner().invoke(app, ["stats", str(copy)])
    assert result.exit_code == 2
    assert "dataset of schema 1.0.0" in result.output


def with_manifest_version(root: Path, version: str) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = version
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def rewrite_elements(root: Path, change: Any) -> None:
    parts = sorted((root / "variants" / "elements").rglob("*.parquet"))
    assert parts
    for part in parts:
        pq.write_table(change(pq.read_table(part)), part)


@pytest.mark.parametrize(
    ("version", "dropped"),
    [
        ("2.0.0", (*schema.ZIP_COLUMNS, *schema.CONNECTION_COLUMNS, *schema.WINDING_COLUMNS)),
        ("2.1.0", (*schema.CONNECTION_COLUMNS, *schema.WINDING_COLUMNS)),
        ("2.2.0", schema.WINDING_COLUMNS),
        ("2.3.0", ()),
    ],
)
def test_a_dataset_of_an_earlier_minor_schema_reads(
    dataset: Path, tmp_path: Path, version: str, dropped: tuple[str, ...]
) -> None:
    """Schema 2.1.0 added nullable ZIP columns to ``variants/elements``, 2.2.0 the phases and
    connection of loads and generators, 2.3.0 the ratings of each transformer winding, 2.4.0 the
    phases and connection of PV systems and storage units (no column: none in these networks).
    An earlier dataset, without them, opens with every load at constant power (2.0.0), its
    units' branches read from their nodes, as before, every winding of a transformer at its
    ``rating_va`` with the rated current that gives at the nominal voltage, and passes the closed
    loop."""
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    rewrite_elements(copy, lambda t: t.drop_columns(list(dropped)))
    with_manifest_version(copy, version)
    reader, current = DatasetReader(copy), DatasetReader(dataset)
    meta = reader.meta.to_pylist()
    ids = [r["scenario_id"] for r in meta if r["pf_status"] == "converged"]
    assert len(ids) >= len(meta) // 2
    for sc, now in zip(reader.scenarios(ids), current.scenarios(ids), strict=True):
        if version in ("2.0.0", "2.1.0"):
            assert all(e.n_phases is None and e.is_delta is None for e in sc.variant.model.elements)
        rated = [(e, n) for e, n in zip(sc.variant.model.elements, now.variant.model.elements,
                                        strict=True) if e.element_class == "transformer"
                 and e.rating_va]  # fmt: skip
        assert rated
        for e, n in rated:
            assert e.winding_rating_va == (e.rating_va,) * e.n_terminals
            assert n.winding_rating_va == e.winding_rating_va  # the network's windings are equal
            # the nominal coil voltage from the buses' nominal voltages, not the winding's kV
            assert e.winding_rating_a == pytest.approx(n.winding_rating_a, rel=1e-4)
        assert sc.variant.branches == now.variant.branches  # no two phases on three conductors
        if version == "2.0.0":
            assert sc.variant.zip == {}
            assert all(e.zip is None for e in sc.variant.model.elements)
        assert closed_loop(sc).max_dv_pu <= 1e-6


def test_a_dataset_of_the_published_2_4_0_reads(dataset: Path, tmp_path: Path) -> None:
    """2.4.0, the last published release, wrote schema 2.4.0: ``scenarios/scenario_meta`` without
    the temporal columns of 2.5.0. The generator version is part of a dataset's identity, not of
    its readability: the reader checks the schema's major version only and reads the temporal
    columns as nulls. The dataset reads and every converged scenario solves back to its stored
    voltages. A resume under this build and a merge with its datasets are refused
    (tests/test_executor.py, tests/test_merge.py)."""
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    for part in (copy / "scenarios" / "scenario_meta").glob("*.parquet"):
        pq.write_table(pq.read_table(part).drop_columns(list(schema.TEMPORAL_COLUMNS)), part)
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.4.0"
    manifest["versions"]["generator"] = "2.4.0"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    reader = DatasetReader(copy)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    assert ids
    meta = reader.rows("scenarios/scenario_meta", ids)
    assert all(meta[c].null_count == len(ids) for c in schema.TEMPORAL_COLUMNS)
    for sc in reader.scenarios(ids):
        assert closed_loop(sc).max_dv_pu <= 1e-6


def _null_connection(t: pa.Table) -> pa.Table:
    unit = pc.equal(t["element_class"], "load")
    for name in schema.CONNECTION_COLUMNS:
        field = schema.ELEMENTS.field(name)
        column = pc.if_else(unit, pa.scalar(None, field.type), t[name])
        t = t.set_column(t.schema.get_field_index(name), field, column)
    return t


def _wrong_phases(t: pa.Table) -> pa.Table:
    unit = pc.equal(t["element_class"], "load")
    wrong = pc.cast(pc.add(t["n_conductors"], 1), pa.int8())  # no connection has that many
    column = pc.if_else(unit, wrong, t["n_phases"])
    return t.set_column(t.schema.get_field_index("n_phases"), schema.ELEMENTS.field("n_phases"),
                        column)  # fmt: skip


def _wrong_conductors(t: pa.Table) -> pa.Table:
    field = t.schema.field("n_conductors")  # its type and nullability kept: the schema check passes
    unit = pc.equal(t["element_class"], "load")
    more = pc.cast(pc.add(t["n_conductors"], 1), field.type)
    column = pc.if_else(unit, more, t["n_conductors"])
    return t.set_column(t.schema.get_field_index("n_conductors"), field, column)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda t: t.drop_columns(list(schema.CONNECTION_COLUMNS)), "no phases and connection"),
        (_null_connection, "no phases and connection"),
        (lambda t: t.drop_columns(["is_delta"]), "does not match its schema"),
        (_wrong_phases, "conductors"),
        (_wrong_conductors, r"of n_conductors \d+, its terminal rows have \[\d+\]"),
    ],
)
def test_a_dataset_with_a_damaged_connection_is_refused(
    dataset: Path, tmp_path: Path, change: Any, match: str
) -> None:
    """A dataset of schema 2.2.0 whose loads lost their phases and connection, or whose phases
    contradict their conductors, is refused by the reader and by the stored views (export,
    statistics): not read from the nodes, where an open delta would become a closed one."""
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    rewrite_elements(copy, change)
    reader = DatasetReader(copy)
    ids = reader.meta.column("scenario_id").to_pylist()[:1]
    with pytest.raises(ValueError, match=match):
        list(reader.scenarios(ids))
    settings = PosSeqSettings.from_manifest(reader.manifest.config)
    with pytest.raises(ValueError, match=match):
        VariantStore(copy, 0, 0, settings).variant()
    with pytest.raises(ValueError, match=match):
        physics(copy, 0.95, 1.05)


def test_a_complete_variant_needs_no_manifest(dataset: Path, tmp_path: Path) -> None:
    """The schema version is read only for a unit without its connection: a variant of 2.2.0
    rebuilds without the manifest, one that lost the connection needs it."""
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    (copy / "manifest.json").unlink()
    assert VariantTables(copy, part_key(0, 0)).model().elements
    rewrite_elements(copy, lambda t: t.drop_columns(list(schema.CONNECTION_COLUMNS)))
    with pytest.raises(FileNotFoundError):
        VariantTables(copy, part_key(0, 0)).model()


def test_with_zip_columns_adds_the_zip_columns_alone(dataset: Path) -> None:
    """Release 2.2.0's ``with_zip_columns``: null ZIP columns for a table without them, nothing
    else; a table with them as it is."""
    t = pq.read_table(next((dataset / "variants" / "elements").glob("*.parquet")))
    bare = t.drop_columns([*schema.ZIP_COLUMNS, *schema.CONNECTION_COLUMNS])
    added = with_zip_columns(bare)
    assert added.column_names == [*bare.column_names, *schema.ZIP_COLUMNS]
    assert added.column("zip_zp").null_count == t.num_rows
    assert with_zip_columns(t) is t


def _failed_power_flow(root: Path, ids: list[int]) -> None:
    """Mark ``ids`` as failed power flows and drop their ``scenarios/node_results`` rows: no
    label expects voltages for them. The parts keep their stored schema (``seed`` included)."""
    wanted = pa.array([int(i) for i in ids], type=pa.int64())
    for part in sorted((root / "scenarios" / "scenario_meta").glob("part-*.parquet")):
        meta = pq.read_table(part)
        failed = pc.is_in(meta["scenario_id"], wanted)
        if pc.any(failed).as_py():
            status = pc.if_else(failed, pa.scalar("not_converged"), meta["pf_status"])
            at = meta.schema.get_field_index("pf_status")
            pq.write_table(meta.set_column(at, meta.schema.field(at), status), part)
    for part in sorted((root / "scenarios" / "node_results").glob("part-*.parquet")):
        nodes = pq.read_table(part)
        kept = nodes.filter(pc.invert(pc.is_in(nodes["scenario_id"], wanted)))
        pq.write_table(kept, part)


def test_a_batch_without_stored_voltages_reads(dataset: Path, tmp_path: Path) -> None:
    """No ids, or only ids without node results (failed power flows): no voltages, no error."""
    assert list(DatasetReader(dataset).scenarios([])) == []
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    ids = DatasetReader(copy).meta.column("scenario_id").to_pylist()[:2]
    _failed_power_flow(copy, ids)
    assert [s.v for s in DatasetReader(copy).scenarios(ids)] == [None, None]


def scattered(reader: DatasetReader) -> list[int]:
    """Every scenario id, out of order: across chunks, variants and networks."""
    ids = reader.meta.column("scenario_id").to_pylist()
    return ids[1::2][::-1] + ids[::2]


def test_the_scenarios_hold_their_stored_rows(dataset: Path) -> None:
    """Each scenario its meta row, the draws of its loads then of its DER units (negative), each
    in stored order, and its node voltages in node order."""
    reader = DatasetReader(dataset)
    ids = scattered(reader)
    meta = {r["scenario_id"]: r for r in reader.meta.to_pylist()}
    loads = pq.read_table(dataset / "scenarios" / "loads").to_pylist()
    der = pq.read_table(dataset / "scenarios" / "der").to_pylist()
    nodes = pq.read_table(dataset / "scenarios" / "node_results").to_pylist()
    assert der
    got = list(reader.scenarios(ids))
    assert [sc.scenario_id for sc in got] == ids
    for sc in got:
        m = meta[sc.scenario_id]
        assert sc.variant.variant_id == m["variant_id"]
        fields = [c for c in META_COLUMNS if c not in ("scenario_id", "variant_id")]
        assert [getattr(sc, c) for c in fields] == [m[c] for c in fields]
        drawn = {r["element_idx"]: complex(r["p_w"], r["q_var"])
                 for r in loads if r["scenario_id"] == sc.scenario_id}  # fmt: skip
        drawn.update({r["element_idx"]: -complex(r["p_w"], r["q_var"])
                      for r in der if r["scenario_id"] == sc.scenario_id})  # fmt: skip
        assert list(sc.s_drawn.items()) == list(drawn.items())
        v = sorted((r["node_idx"], complex(r["v_re"], r["v_im"]))
                   for r in nodes if r["scenario_id"] == sc.scenario_id)  # fmt: skip
        assert (sc.v is None) == (not v)
        assert sc.v is None or sc.v.tolist() == [x for _, x in v]


@pytest.mark.parametrize(("table", "unit"), [("loads", "load"), ("der", "generator")])
def test_a_scenario_without_the_rows_of_its_units_is_refused(
    dataset: Path, tmp_path: Path, table: str, unit: str
) -> None:
    """A ``scenarios/loads`` or ``scenarios/der`` part whose rows were lost would read as units
    drawing nothing: the reader, the factor graph and the positive-sequence export name the first
    scenario with draws that lacks a row of a unit its variant has, and the unit's class; the
    other parts read as before (a missing part file is refused earlier by ``lost_part``)."""
    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset

    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    lost = sorted((copy / "scenarios" / table).glob("*.parquet"))[0]
    pq.write_table(pq.read_table(lost).slice(0, 0), lost)
    reader = DatasetReader(copy)
    i, k, _ = parse_part_key(lost)
    store = VariantStore(copy, i, k, PosSeqSettings.from_manifest(reader.manifest.config))
    with pytest.raises(ValueError, match=rf"has no scenarios/{table} row for \d+ {unit} unit"):
        list(store.chunks())

    def in_lost(sid: int) -> bool:
        i, k, s = split_scenario_id(sid)
        return f"part-{part_key(i, k, s // reader.chunk_size)}.parquet" == lost.name

    labelled = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    hit = [sid for sid in labelled if in_lost(sid)]
    rest = [sid for sid in labelled if not in_lost(sid)]
    assert hit
    assert rest
    match = rf"scenario {hit[0]} has no scenarios/{table} row for \d+ {unit} unit"
    with pytest.raises(ValueError, match=match):
        list(reader.scenarios(hit))
    with pytest.raises(ValueError, match=match):
        FactorGraphDataset(copy, scenario_ids=hit).load(hit)
    for sc in reader.scenarios(rest):
        assert closed_loop(sc).max_dv_pu <= 1e-6
    assert len(FactorGraphDataset(copy, scenario_ids=rest).load(rest)) == len(rest)


LABELS = ("Solve_Succeeded", "fixed_feasible")
OPF_STATUSES = (*LABELS, "Infeasible_Problem_Detected")


def node_counts(root: Path) -> dict[str, int]:
    """variant_id -> its node count, from the ``variants/variants`` parts (``n_nodes``)."""
    counts: dict[str, int] = {}
    for part in sorted((root / "variants" / "variants").glob("part-*.parquet")):
        t = pq.read_table(part, columns=["variant_id", "n_nodes"])
        counts.update(zip(t["variant_id"].to_pylist(), t["n_nodes"].to_pylist(), strict=True))
    return counts


@pytest.fixture(scope="module")
def opf_dataset(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The dataset with OPF tables written by hand, one part per chunk, as the generator does:
    statuses cycling over the two labels and an infeasible scenario; a label's units out of
    element order, its node rows in reverse node order (every node of its variant); every other
    row without the columns of schema 2.3.0 (null), the others with an export price and a state
    of their own."""
    root = tmp_path_factory.mktemp("opf") / "d"
    shutil.copytree(dataset, root)
    reader = DatasetReader(root)
    counts = node_counts(root)
    variant = dict(
        zip(
            reader.meta["scenario_id"].to_pylist(),
            reader.meta["variant_id"].to_pylist(),
            strict=True,
        )
    )
    parts: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for n, sid in enumerate(reader.meta.column("scenario_id").to_pylist()):
        i, k, s = split_scenario_id(sid)
        rows = parts.setdefault(part_key(i, k, s // reader.chunk_size), {t: [] for t in OPF_TABLES})
        status = OPF_STATUSES[n % 3]
        label = status in LABELS
        rows["opf/opf_meta"].append({
            "scenario_id": sid, "opf_status": status, "opf_class": "AB"[n % 2],
            "cost_preset": "economic", "source_c1": 1.0 + n, "source_c2": 0.5,
            "objective": 10.0 * n if label else None, "source_p_w": -2.0 * n if label else None,
            "curtailment_w": 0.25 * n if label else None, "verified": True if label else None,
            "controls_hold": n % 2 == 0 if label else None,
            **({"source_c1_export": 0.5, "source_c2_export": 0.0, "opf_state_id": f"s{n}"}
               if n % 2 else {}),
        })  # fmt: skip
        if label:
            for j, idx in enumerate((n + 7, n + 2, n + 5)):
                rows["opf/opf_der"].append({
                    "scenario_id": sid, "element_idx": idx, "p_w": 100.0 * n + j,
                    "q_var": -j - 0.5, "q_max_var": 4.0 + j, "c1": 0.1 * j, "c2": 0.01 * n,
                })  # fmt: skip
            for node in range(counts[variant[sid]] - 1, -1, -1):  # reverse node order
                rows["opf/opf_node_results"].append(
                    {
                        "scenario_id": sid,
                        "node_idx": node,
                        "v_re": 230.0 + n,
                        "v_im": -float(node),
                    }
                )
    for key, tables in parts.items():
        for name, rows_ in tables.items():
            if rows_:  # a chunk without rows of a table writes none
                (root / name).mkdir(parents=True, exist_ok=True)
                table = pa.Table.from_pylist(rows_, schema=schema.SCENARIO_TABLES[name])
                pq.write_table(table, root / name / f"part-{key}.parquet")
    return root


def test_the_opf_labels_of_each_scenario(opf_dataset: Path) -> None:
    """``opf_scenarios`` in the order asked, labelled or not: the tables of ``opf`` per scenario,
    the units in stored order, the voltages in node order."""
    reader = DatasetReader(opf_dataset)
    ids = scattered(reader)
    counts = node_counts(opf_dataset)
    variant = dict(
        zip(
            reader.meta["scenario_id"].to_pylist(),
            reader.meta["variant_id"].to_pylist(),
            strict=True,
        )
    )
    tables = reader.opf(ids)
    meta = {r["scenario_id"]: r for r in tables["opf/opf_meta"].to_pylist()}
    der = tables["opf/opf_der"].to_pylist()
    nodes = tables["opf/opf_node_results"].to_pylist()
    got = list(reader.opf_scenarios(ids))
    assert [o.scenario_id for o in got] == ids
    assert {o.opf_status for o in got} == set(OPF_STATUSES)
    state = dict(zip(reader.meta["scenario_id"].to_pylist(), reader.meta["state_id"].to_pylist(),
                     strict=True))  # fmt: skip
    own = [c for c in OPF_META_COLUMNS if c not in schema.OPF_META_COLUMNS_2_3]
    assert {o.opf_state_id is not None for o in got} == {True}
    for o in got:
        m = meta[o.scenario_id]
        assert [getattr(o, c) for c in own] == [m[c] for c in own]
        # without the columns of schema 2.3.0: the source's import price, the scenario's state
        assert o.source_c1_export == (m["source_c1_export"] or m["source_c1"])
        assert o.source_c2_export == (0.0 if m["source_c1_export"] else m["source_c2"])
        assert o.opf_state_id == (m["opf_state_id"] or state[o.scenario_id])
        units = [r for r in der if r["scenario_id"] == o.scenario_id]
        assert o.der_element_idx.dtype == np.int64
        assert o.der_element_idx.tolist() == [r["element_idx"] for r in units]
        for c in OPF_DER_COLUMNS[1:]:
            assert getattr(o, f"der_{c}").dtype == np.float64
            assert getattr(o, f"der_{c}").tolist() == [r[c] for r in units]
        v = sorted((r["node_idx"], complex(r["v_re"], r["v_im"]))
                   for r in nodes if r["scenario_id"] == o.scenario_id)  # fmt: skip
        if o.opf_status in LABELS:
            assert len(units) == 3
            assert o.der_element_idx[0] > o.der_element_idx[1]  # stored order, not element order
            assert o.v is not None
            n_nodes = counts[variant[o.scenario_id]]
            assert [node for node, _ in v] == list(range(n_nodes))  # every node, once
            assert o.v.tolist() == [x for _, x in v]  # stored in reverse, read in node order
        else:
            assert not units
            assert o.der_p_w.size == 0
            assert o.v is None
    assert list(reader.opf_scenarios([])) == []
    (one,) = reader.opf_scenarios(ids[-1:])
    assert one.scenario_id == ids[-1]


def test_a_scenario_without_an_opf_row_is_refused(dataset: Path, opf_dataset: Path) -> None:
    reader = DatasetReader(opf_dataset)
    unknown = max(reader.meta.column("scenario_id").to_pylist()) + 1
    with pytest.raises(ValueError, match=rf"no opf/opf_meta row for scenarios \[{unknown}\]"):
        list(reader.opf_scenarios([unknown]))
    pf_only = DatasetReader(dataset)  # no opf tables
    with pytest.raises(ValueError, match="no opf/opf_meta row"):
        list(pf_only.opf_scenarios(pf_only.meta.column("scenario_id").to_pylist()[:1]))


def test_an_unknown_variant_id_is_a_key_error(dataset: Path) -> None:
    """``variant`` names the unknown id (a ``KeyError``), not an index into an empty selection."""
    reader = DatasetReader(dataset)
    with pytest.raises(KeyError, match="no scenario of variant"):
        reader.variant("t/feeder/v9999")


def test_rows_by_key_refuses_a_null_key() -> None:
    """A null key would upcast an integer column to float64 on ``to_numpy()`` and lose int64
    precision (keys of 2**53 and above), so it is refused."""
    from gridfm_datakit_distr.io.reader import rows_by_key

    table = pa.table({"scenario_id": pa.array([1, None, 2], pa.int64()), "v": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="a null scenario_id"):
        rows_by_key(table, "scenario_id")
    assert set(rows_by_key(pa.table({"scenario_id": [1, 2], "v": [1.0, 2.0]}), "scenario_id")) == {
        1,
        2,
    }


def test_labelled_ids_selects_the_labelled_scenarios(dataset: Path, opf_dataset: Path) -> None:
    """``DatasetReader.labelled_ids``: the converged scenarios for ``pf``, the verified OPF
    labels for ``opf``, and with ``require_controls_hold`` not the labels whose controls would
    move; a dataset without ``opf/opf_meta`` is a ``ValueError``."""
    reader = DatasetReader(dataset)
    meta = reader.meta.to_pylist()
    converged = sorted(r["scenario_id"] for r in meta if r["pf_status"] == "converged")
    assert reader.labelled_ids("pf").tolist() == converged
    assert reader.labelled_ids("pf", only_labelled=False).tolist() == sorted(
        r["scenario_id"] for r in meta
    )
    with pytest.raises(ValueError, match="require_controls_hold"):
        reader.labelled_ids("pf", require_controls_hold=True)
    with pytest.raises(ValueError, match="no OPF labels"):
        reader.labelled_ids("opf")  # this dataset has no opf tables
    opf = DatasetReader(opf_dataset)
    rows = pq.read_table(opf_dataset / "opf" / "opf_meta").to_pylist()
    labelled = sorted(
        r["scenario_id"] for r in rows if r["opf_status"] in LABELS and r["verified"] is True
    )
    held = sorted(
        r["scenario_id"]
        for r in rows
        if r["opf_status"] in LABELS and r["verified"] is True and r["controls_hold"] is not False
    )
    assert opf.labelled_ids("opf").tolist() == labelled
    assert opf.labelled_ids("opf", require_controls_hold=True).tolist() == held
    assert 0 < len(held) < len(labelled)  # the fixture writes controls_hold False on half


def test_meta_rows_indexes_the_meta_table(dataset: Path) -> None:
    """``meta_rows`` maps scenario ids to their rows of ``meta`` in the order asked, by binary
    search on the index built at init, and refuses an id that is no scenario of the dataset."""
    reader = DatasetReader(dataset)
    sids = reader.meta.column("scenario_id").to_pylist()
    requested = [*reversed(sids), sids[0]]
    rows = reader.meta_rows(requested)
    assert reader.meta.take(rows).column("scenario_id").to_pylist() == requested
    assert reader.meta_rows([]).size == 0
    with pytest.raises(KeyError, match="not scenarios of the dataset"):
        reader.meta_rows([sids[0], max(sids) + 1])


def test_the_variant_lookup_resolves_the_part_key_from_the_id(dataset: Path) -> None:
    """``variant`` resolves the part key in O(1) from the manifest's networks and the id's own
    tag: every variant of the meta reads at its part, and an unknown or malformed id is a
    ``KeyError``."""
    reader = DatasetReader(dataset)
    index = {str(n["network_id"]): int(n["network_idx"]) for n in reader.manifest.networks}
    for vid in set(reader.meta.column("variant_id").to_pylist()):
        network_id, tag = split_variant_id(str(vid))
        assert reader.variant(str(vid)).part_key == part_key(index[network_id], int(tag[1:]))
    with pytest.raises(KeyError, match="no scenario of variant"):
        reader.variant("t/feeder/v9999")
    with pytest.raises(KeyError, match="no scenario of variant"):
        reader.variant("not-a-variant-id")


class _MetaSpy:
    """Delegate to the reader's ``meta`` table, counting ``filter`` calls (full-table scans)."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table
        self.scans = 0

    def filter(self, *args: Any, **kwargs: Any) -> pa.Table:
        self.scans += 1
        return self._table.filter(*args, **kwargs)

    def __getitem__(self, key: Any) -> Any:
        return self._table[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._table, name)


def test_the_reader_does_not_scan_the_meta_table_per_call(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``variant`` and ``scenarios`` look the meta rows up in the index built at init: no filter
    of the whole ``meta`` table per call (an O(N) scan per variant or scenario batch)."""
    reader = DatasetReader(dataset)
    sid = int(reader.meta.column("scenario_id")[0].as_py())
    vid = str(reader.meta.column("variant_id")[0].as_py())
    spy = _MetaSpy(reader.meta)
    monkeypatch.setattr(reader, "meta", spy)
    reader.variant(vid)
    list(reader.scenarios([sid]))
    assert spy.scans == 0


def test_a_copy_that_lost_a_part_is_refused_whole(dataset: Path, tmp_path: Path) -> None:
    """A done unit's part missing from a table read whole or found by listing its parts is
    refused, not read as a unit without scenarios; an export of another network reads on, and a
    unit not done has nothing to lose (an unfinished dataset reads as far as it goes)."""
    copy = shutil.copytree(dataset, tmp_path / "d")
    lost = "scenarios/scenario_meta/part-00000-0000-00000.parquet"
    (copy / lost).unlink()
    for read in (DatasetReader, make_splits, FactorGraphDataset,
                 lambda root: export_posseq(root, tmp_path / "all")):  # fmt: skip
        with pytest.raises(ValueError, match=f"incomplete: {lost} is missing"):
            read(copy)
    assert export_posseq(copy, tmp_path / "reg", ["t/reg"])[0].scenarios > 0
    variant = "variants/variants/part-00001-0000.parquet"
    (copy / variant).unlink()
    with pytest.raises(ValueError, match=f"incomplete: {variant} is missing"):
        export_posseq(copy, tmp_path / "reg", ["t/reg"])
    manifest = Manifest.load(copy)
    unit = manifest.units["00000-0000-00000"]
    manifest.units[unit.key] = replace(unit, status="pending")
    manifest.save()
    rows = DatasetReader(dataset).meta.num_rows - (unit.stop - unit.first)
    assert DatasetReader(copy).meta.num_rows == rows
