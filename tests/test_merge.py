"""Tests for ``merge`` (``io/merge.py``): datasets of one config merge into the dataset that
``generate`` writes for the merged config, which every reader reads as generated."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import evaluate_predictions
from gridfm_datakit_distr.evaluation.splits import REGIMES, SPLITS, make_splits, write_splits
from gridfm_datakit_distr.io import merge as merge_module
from gridfm_datakit_distr.io import writer as writer_module
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.writer import DatasetWriter, write_parquet
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.networks.catalog import Catalog, Network
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from tests.circuits import write_circuit
from tests.test_executor import CONFIG, catalog, same_dataset

PF = {  # name -> (networks, variants, scenarios per variant); chunk_size 2
    "a": (["t/reg"], 2, 5),
    "b": (["t/feeder"], 2, 5),
    "full": (["t/feeder", "t/reg"], 2, 5),  # what merging a and b gives
    "y": (["t/feeder", "t/reg"], 2, 8),
    "z": (["t/reg"], 1, 8),
}
CAPACITOR = {  # its only control: the states differ by the capacitor alone
    "master.dss": """\
Clear
New Circuit.cap basekv=12.47 pu=1.0 phases=3 bus1=src angle=0 MVAsc3=200 MVAsc1=200
New Line.l1 bus1=src.1.2.3 bus2=a.1.2.3 phases=3 r1=0.3 x1=0.6 r0=0.6 x0=1.2 c1=10 c0=5
~ length=2 units=km
New Capacitor.c bus1=a.1.2.3 phases=3 kvar=600 kv=12.47
New CapControl.cc capacitor=c element=Line.l1 terminal=1 type=kvar ON=400 OFF=100
New Load.la bus1=a.1.2.3 phases=3 kV=12.47 kW=1500 kvar=600 model=1
New Load.lb bus1=a.2 phases=1 kV=7.2 kW=300 kvar=100 model=1
Set VoltageBases=[12.47]
CalcVoltageBases
""",
}


def generated(
    root: Path, cat: Catalog, name: str, include: list[str], n_variants: int, n_scenarios: int,
    base: dict[str, Any] = CONFIG,
) -> Path:  # fmt: skip
    """A dataset ``root/name``; every residual checked, so that its sample, drawn from the
    scenario id, is the same at every network index."""
    data = copy.deepcopy(base)
    data["dataset_name"] = name
    data["networks"]["include"] = include
    data["variants"]["n_variants"] = n_variants
    data["scenarios"]["n_scenarios_per_variant"] = n_scenarios
    data["settings"]["residual_sample_rate"] = 1.0
    generate(GenerationConfig.model_validate(data), root / name, catalog=cat, root=root)
    return root / name


@pytest.fixture(scope="module")
def pf(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("merge")
    cat = catalog(root)
    return {name: generated(root, cat, name, *spec) for name, spec in PF.items()}


@pytest.fixture(scope="module")
def merged(pf: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("merged") / "full"
    merge([pf["a"], pf["b"]], out)
    return out


@pytest.fixture(scope="module")
def stopped(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Datasets whose run stopped once it had merged the parts of ``states/states``, before those
    of ``states/yprim_state``: ``a`` of :data:`PF`, ``cap`` (:data:`CAPACITOR`) and ``zero``, the
    same circuit with a capacitor of 0 kvar."""
    root = tmp_path_factory.mktemp("stopped")
    cat = catalog(root)
    rated = CAPACITOR["master.dss"]
    unrated = rated.replace("kvar=600 kv=", "kvar=0 kv=")
    assert unrated != rated
    networks = dict(cat.networks)
    for name, master in (("cap", rated), ("zero", unrated)):
        write_circuit(root / "src" / name, {"master.dss": master})
        networks[f"t/{name}"] = Network(id=f"t/{name}", source="src", master=f"{name}/master.dss")
    cat = Catalog(sources=cat.sources, networks=networks)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(writer_module, "STATE_TABLES", ("states/states",))
        return {
            "a": generated(root, cat, "a", *PF["a"]),
            "cap": generated(root, cat, "cap", ["t/cap"], 2, 5),
            "zero": generated(root, cat, "zero", ["t/zero"], 2, 5),
        }


@pytest.fixture(scope="module")
def opf(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Datasets with OPF labels and DG: ``lv`` and ``dg``, a network each, and ``full``, both."""
    pytest.importorskip("casadi")
    from tests.circuits import dg_catalog
    from tests.test_evaluation_opf import STORED

    root = tmp_path_factory.mktemp("merge_opf")
    base = {"dataset_name": "-", **copy.deepcopy(STORED["dg"])}
    cat = dg_catalog(root)
    networks = {"full": ["t/dg", "t/lv"], "lv": ["t/lv"], "dg": ["t/dg"]}
    return {name: generated(root, cat, name, n, 1, 6, base) for name, n in networks.items()}


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def key_of(table: pa.Table) -> dict[tuple[str, int, int], str]:
    return {
        (r["network_id"], r["variant_idx"], r["s"]): r["split"]
        for r in table.select(["network_id", "variant_idx", "s", "split"]).to_pylist()
    }


# ------------------------------------------------------------------------------ disjoint networks


def test_disjoint_networks_merge_into_what_generate_writes(
    pf: dict[str, Path], merged: Path, tmp_path: Path
) -> None:
    """``t/reg``, network 0 alone in ``a``, is network 1 after ``t/feeder``: its parts are renamed
    and the network bits of its scenario ids rewritten, as a run of both networks writes them;
    the inputs are not touched and their order does not matter."""
    before = {name: snapshot(pf[name]) for name in ("a", "b")}
    same_dataset(merged, pf["full"])
    assert merged.stat().st_mode & 0o777 == pf["full"].stat().st_mode & 0o777  # not mkdtemp's
    manifest = Manifest.load(merged)
    assert [(n["network_id"], n["network_idx"]) for n in manifest.networks] == [
        ("t/feeder", 0),
        ("t/reg", 1),
    ]
    assert manifest.config["networks"]["include"] == ["t/feeder", "t/reg"]
    assert manifest.config_hash == Manifest.load(pf["full"]).config_hash
    meta = read_table(merged / "scenarios" / "scenario_meta", columns=["scenario_id", "network_id"])
    index = {"t/feeder": 0, "t/reg": 1}
    for sid, network_id in zip(*meta.to_pydict().values(), strict=True):
        assert split_scenario_id(sid)[0] == index[network_id]
    assert sorted(p.name for p in (merged / "variants" / "variants").iterdir()) == [
        "part-00000-0000.parquet", "part-00000-0001.parquet",
        "part-00001-0000.parquet", "part-00001-0001.parquet",
    ]  # fmt: skip
    again = tmp_path / "full"
    merge([pf["b"], pf["a"]], again)
    same_dataset(again, pf["full"])
    assert {name: snapshot(pf[name]) for name in ("a", "b")} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full"]  # no temporary directory left


def test_a_merged_dataset_reads_as_generated(pf: dict[str, Path], merged: Path) -> None:
    """The reader finds every row in the renamed parts; each scenario solves back to its stored
    voltages (``closed_loop``, with the states of the moved network); the factor graphs of a
    moved scenario are its input's."""
    from gridfm_datakit_distr.io.croissant import write_croissant
    from gridfm_datakit_distr.io.schema import SCENARIO_TABLES
    from gridfm_datakit_distr.stats.compute import summary
    from gridfm_datakit_distr.stats.physics import physics

    reader = DatasetReader(merged)
    ids = reader.meta.column("scenario_id").to_pylist()
    assert len(ids) == len(set(ids)) == 2 * 2 * 5
    for table in SCENARIO_TABLES:
        if (merged / table).is_dir():
            assert reader.rows(table, ids).num_rows == read_table(merged / table).num_rows, table
    checked = 0
    for sc in reader.scenarios(ids):
        if sc.pf_status == "converged":
            assert closed_loop(sc).max_dv_pu < 1e-6
            checked += 1
    assert checked > 0
    assert any(sc.state_id is not None for sc in reader.scenarios(ids))

    inputs = [FactorGraphDataset(pf[name]) for name in ("a", "b")]
    graphs = FactorGraphDataset(merged)
    assert len(graphs) == sum(map(len, inputs))
    moved = {sid + (1 << 47): sid for sid in inputs[0].scenario_ids.tolist()}  # t/reg: 0 -> 1
    assert set(moved) <= set(graphs.scenario_ids.tolist())
    for sid, original in list(moved.items())[:3]:
        [g], [h] = graphs.load([sid]), inputs[0].load([original])
        for name in ("v_pf_pu", "p0_pu", "q0_pu", "e_s_pu"):
            np.testing.assert_array_equal(getattr(g, name), getattr(h, name))

    s = summary(merged)
    expected = summary(pf["a"]).scenarios | summary(pf["b"]).scenarios
    assert s.scenarios == expected
    assert set(physics(merged, 0.9, 1.1)) == {"t/feeder", "t/reg"}
    assert write_croissant(merged).is_file()


def test_splits_keep_every_scenario(pf: dict[str, Path], merged: Path) -> None:
    """Every scenario has the split of every regime it had in its input (one network each: an
    empty part allowed)."""
    extra = {"held_out_source": {"test_source": "src"}}
    for regime in REGIMES:
        options = {"only_labelled": False, "allow_empty": True, **extra.get(regime, {})}
        before = {
            **key_of(make_splits(pf["a"], regime, **options)),
            **key_of(make_splits(pf["b"], regime, **options)),
        }
        assert key_of(make_splits(merged, regime, **options)) == before, regime


LABELS = {"pf": Path("scenarios/node_results"), "opf": Path("opf/opf_der")}
"""The label table of a task: predictions that score without error."""


def refused_by_both_readers(
    root: Path, predictions: Path, splits: pa.Table | Path, match: str, task: Any = "pf"
) -> None:
    """Whatever the split asked for, the whole table is refused."""
    for split in (None, *SPLITS):
        with pytest.raises(ValueError, match=match):
            FactorGraphDataset(root, task=task, splits=splits, split=split)
        with pytest.raises(ValueError, match=match):
            evaluate_predictions(root, predictions, task, splits=splits, split=split)


@pytest.mark.parametrize("form", ["table", "file"])
def test_splits_saved_before_a_merge_do_not_select_another_network(
    pf: dict[str, Path], merged: Path, tmp_path: Path, form: str
) -> None:
    """``t/reg`` is network 0 in ``a`` and 1 in the merged dataset, where 0 is ``t/feeder``: the
    scenario ids of the splits of ``a`` are those of ``t/feeder``, which ``b``'s own labels would
    predict without error."""

    def given(table: pa.Table, name: str) -> pa.Table | Path:
        return table if form == "table" else write_splits(table, tmp_path / f"{name}.parquet")

    a, b = make_splits(pf["a"]), make_splits(pf["b"])
    predictions = pf["b"] / LABELS["pf"]
    again = r"t/reg, 0, \d.*[Mm]ake the splits again"
    refused_by_both_readers(merged, predictions, given(a, "a"), again)
    # the inputs' tables together name each scenario_id twice, once per network
    refused_by_both_readers(merged, predictions, given(pa.concat_tables([b, a]), "ab"), again)
    # t/feeder keeps its index: its scenarios, and no others
    kept = given(b, "b")
    assert set(FactorGraphDataset(merged, splits=kept).scenario_ids) == set(
        b["scenario_id"].to_pylist()
    )
    assert evaluate_predictions(merged, predictions, splits=kept).n_scenarios == b.num_rows
    # scenarios the dataset does not have, the split asked for or not
    more = given(make_splits(pf["y"]), "y")
    refused_by_both_readers(merged, merged / LABELS["pf"], more, "[Mm]ake the splits again")


def test_splits_made_on_the_merged_dataset_select_its_scenarios(
    pf: dict[str, Path], merged: Path, tmp_path: Path
) -> None:
    """Of every regime, each split alone and all of them, as a table and as a file."""
    labels = merged / LABELS["pf"]
    for regime in REGIMES:
        options = {"test_source": "src"} if regime == "held_out_source" else {}
        table = make_splits(merged, regime, allow_empty=True, **options)
        path = write_splits(table, tmp_path / f"{regime}.parquet")
        for split in (None, *SPLITS):
            rows = table if split is None else table.filter(pc.equal(table["split"], split))
            expected = sorted(rows["scenario_id"].to_pylist())
            for splits in (table, path):
                found = FactorGraphDataset(merged, splits=splits, split=split)
                assert found.scenario_ids.tolist() == expected, (regime, split)
            if expected:
                result = evaluate_predictions(merged, labels, splits=path, split=split)
                assert result.n_scenarios == len(expected), (regime, split)
                assert result.metrics.to_dict()["all_vm_pu"]["max"] == 0.0


def test_the_command_refuses_splits_saved_before_a_merge(
    pf: dict[str, Path], merged: Path, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    path = write_splits(make_splits(pf["a"]), tmp_path / "a.parquet")
    args = ["evaluate", merged, pf["b"] / LABELS["pf"], "--splits", path, "--split", "train"]
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 2, result.output
    assert "make the splits again" in result.output.lower()


# --------------------------------------------------------------------------------- same networks


def test_more_variants_and_scenarios_of_the_same_networks(
    pf: dict[str, Path], tmp_path: Path
) -> None:
    """``full`` (5 scenarios per variant, the last chunk [4, 5)), ``z`` (``t/reg`` v0 with 8) and
    ``y`` (8 everywhere) overlap: each variant is taken once, from an input with all 8 of its
    scenarios; the chunks are those of ``y``, each scenario and state once."""
    out = tmp_path / "y"
    manifest = merge([pf["full"], pf["z"], pf["y"]], out)
    same_dataset(out, pf["y"])
    assert manifest.config["variants"]["n_variants"] == 2
    assert manifest.config["scenarios"]["n_scenarios_per_variant"] == 8
    meta = read_table(out / "scenarios" / "scenario_meta", columns=["scenario_id", "state_id"])
    ids = meta.column("scenario_id").to_pylist()
    assert len(ids) == len(set(ids)) == 2 * 2 * 8
    states = read_table(out / "states" / "states").column("state_id").to_pylist()
    assert len(states) == len(set(states))
    assert set(states) == {s for s in meta.column("state_id").to_pylist() if s is not None}
    assert not list((out / "states").rglob("part-*-*-*.parquet"))  # merged per variant
    parts = sorted(p.name for p in (out / "scenarios" / "scenario_meta").iterdir())
    assert parts[:4] == [f"part-00000-0000-{c:05d}.parquet" for c in range(4)]
    for (network_id, k), rows in _by_variant(out).items():
        assert rows == list(range(8)), (network_id, k)


def _by_variant(root: Path) -> dict[tuple[str, int], list[int]]:
    found: dict[tuple[str, int], list[int]] = {}
    meta = read_table(root / "scenarios" / "scenario_meta", columns=["scenario_id", "network_id"])
    for sid, network_id in zip(*meta.to_pydict().values(), strict=True):
        _, k, s = split_scenario_id(sid)
        found.setdefault((network_id, k), []).append(s)
    return {key: sorted(v) for key, v in found.items()}


def test_an_input_whose_states_were_not_merged(pf: dict[str, Path], tmp_path: Path) -> None:
    """An input whose state tables are still in chunk parts (its run stopped before the
    finalisation) gives the states merged per variant."""
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    for path in (a / "states").rglob("part-*.parquet"):
        path.rename(path.with_name(f"{path.stem}-00000.parquet"))
    out = tmp_path / "full"
    merge([a, pf["b"]], out)
    same_dataset(out, pf["full"])


def test_the_plans_of_every_input_are_kept(pf: dict[str, Path], tmp_path: Path) -> None:
    """``t/reg`` is network 0 of ``a`` and 1 of ``full``, both holding its variants: the plans
    of each run on it, whichever input the variant is taken from, and those of ``t/feeder`` are
    renamed with their network and keep every row; a part in both inputs is kept once, and two
    inputs with other rows for one run and trajectory are refused."""
    from gridfm_datakit_distr.io.windows import read_windows, write_window_parts
    from tests.test_plan_windows import concat, same, tables

    a, full = tmp_path / "a", tmp_path / "full"
    shutil.copytree(pf["a"], a)
    shutil.copytree(pf["full"], full)
    reg_a, reg_f = tables("ra", "t/reg", 0, 0), tables("rf", "t/reg", 1, 2)
    feeder, shared = tables("rf", "t/feeder", 1, 0), tables("rs", "t/reg", 0, 1)
    write_window_parts(a, 0, 0, 0, "ra", reg_a)
    write_window_parts(full, 1, 1, 2, "rf", reg_f)
    write_window_parts(full, 0, 1, 0, "rf", feeder)
    for root, i in ((a, 0), (full, 1)):
        write_window_parts(root, i, 0, 1, "rs", shared)
    out = tmp_path / "m"
    merge([a, full], out)
    same(read_windows(out), concat(reg_a, reg_f, feeder, shared))
    assert sorted(p.name for p in (out / "plans" / "windows").iterdir()) == [
        "part-00000-0001-r00000-rf.parquet",
        "part-00001-0000-r00000-ra.parquet",
        "part-00001-0000-r00001-rs.parquet",
        "part-00001-0001-r00002-rf.parquet",
    ]
    write_window_parts(full, 1, 0, 1, "rs", tables("rs", "t/reg", 0, 1, p_w=2e3))
    with pytest.raises(ValueError, match="different plans"):
        merge([a, full], tmp_path / "m2")


# ---------------------------------------------------------------------------------- OPF labels


def as_schema_2_2_0(root: Path, out: Path) -> Path:
    """A copy of ``root`` as schema 2.2.0 wrote it: no winding ratings, export costs or OPF
    state."""
    from gridfm_datakit_distr.io import schema

    shutil.copytree(root, out)
    drops = {
        "variants/elements": schema.WINDING_COLUMNS,
        "opf/opf_meta": schema.OPF_META_COLUMNS_2_3,
    }
    for table, columns in drops.items():
        for part in sorted((out / table).rglob("*.parquet")):
            pq.write_table(pq.read_table(part).drop_columns(list(columns)), part)
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.2.0"
    (out / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return out


def test_datasets_of_schema_2_2_0_merge_as_they_are(opf: dict[str, Path], tmp_path: Path) -> None:
    """Two 2.2.0 datasets with OPF labels merge into a 2.2.0 dataset of their columns, which
    reads with the 2.3.0 reader's fallbacks."""
    lv = as_schema_2_2_0(opf["lv"], tmp_path / "lv")
    dg = as_schema_2_2_0(opf["dg"], tmp_path / "dg")
    out = tmp_path / "merged"
    assert merge([lv, dg], out).schema_version == "2.2.0"
    meta = pq.read_table(next((out / "opf" / "opf_meta").rglob("*.parquet")))
    assert "opf_state_id" not in meta.column_names
    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    states = dict(zip(ids, reader.meta.column("state_id").to_pylist(), strict=True))
    for o in reader.opf_scenarios(ids):
        assert (o.source_c1_export, o.source_c2_export) == (o.source_c1, o.source_c2)
        assert o.opf_state_id == states[o.scenario_id]


def test_datasets_with_opf_labels(opf: dict[str, Path], tmp_path: Path) -> None:
    """With OPF labels (and DG): the OPF tables are moved with their scenarios, the manifest
    keeps each network's ``dg`` and ``opf_not_supported``, and the labels evaluate."""
    from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES
    from gridfm_datakit_distr.stats.compute import summary

    full, lv, dg = opf["full"], opf["lv"], opf["dg"]
    out = tmp_path / "merged" / "full"
    manifest = merge([lv, dg], out)  # t/lv: network 0 -> 1
    same_dataset(out, full)
    assert manifest.networks == Manifest.load(full).networks
    assert {n["dg"]["status"] for n in manifest.networks} == {"ok", "no_site"}

    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    stored = list(reader.opf_scenarios(ids))
    assert [o.scenario_id for o in stored] == ids
    labelled = [o.scenario_id for o in stored if o.opf_status in LABEL_STATUSES]
    assert {split_scenario_id(s)[0] for s in labelled} == {0, 1}
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    for sc in reader.scenarios(labelled):
        spec = specs[sc.scenario_id]
        e = evaluate_opf_scenario(
            sc, spec, spec.label_dispatch, model_at_state=reader.state_model(sc)
        )
        assert e.feasible, sc.scenario_id
    graphs = FactorGraphDataset(out, task="opf")
    assert sorted(graphs.scenario_ids.tolist()) == sorted(labelled)
    assert all(g.opf is not None for g in graphs)
    statuses = summary(out).opf
    assert set(statuses) == {"t/dg", "t/lv"}
    assert statuses["t/lv"].statuses == summary(lv).opf["t/lv"].statuses

    # the splits of t/lv, network 0 before the merge, are not those of t/dg, network 0 after it
    before, after = (make_splits(root, task="opf", allow_empty=True) for root in (lv, out))
    refused_by_both_readers(out, out / LABELS["opf"], before, "[Mm]ake the splits again", "opf")
    assert set(key_of(before).items()) < set(key_of(after).items())
    assert len(FactorGraphDataset(out, task="opf", splits=after)) == after.num_rows
    scored = evaluate_predictions(out, out / LABELS["opf"], "opf", splits=after)
    assert scored.n_scenarios == after.num_rows == len(labelled)


@pytest.mark.parametrize("table", ["opf/opf_meta", "opf/opf_der", "opf/opf_node_results"])
def test_a_dataset_without_one_of_its_opf_parts_is_refused(
    opf: dict[str, Path], tmp_path: Path, table: str
) -> None:
    lv = tmp_path / "lv"
    shutil.copytree(opf["lv"], lv)
    part = max((lv / table).iterdir())
    part.unlink()
    with pytest.raises(ValueError, match=rf"incomplete: .*{table}/{part.name}"):
        merge([lv, opf["dg"]], tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lv"]


# --------------------------------------------------------------------------------------- refusals


def edit_manifest(root: Path, change: Callable[[dict[str, Any]], None]) -> None:
    data = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    change(data)
    (root / MANIFEST).write_text(json.dumps(data), encoding="utf-8")


def first_unit(change: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    return lambda m: change(m["units"][min(m["units"])])


def edit_table(root: Path, table: str, column: str, value: Any) -> None:
    path = min((root / table).glob("*.parquet")) if (root / table).is_dir() else None
    path = path or root / f"{table}.parquet"
    data = pq.read_table(path)
    i = data.schema.get_field_index(column)
    data = data.set_column(i, data.schema.field(i), pa.array([value] * data.num_rows))
    write_parquet(path, data)


def setting(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(m: dict[str, Any]) -> None:
        *parents, leaf = key.split(".")
        node = m["config"]
        for p in parents:
            node = node[p]
        node[leaf] = value

    return change


MANIFEST_CASES: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "failed unit": (first_unit(lambda u: u.update(status="failed")), "incomplete"),
    "pending unit": (first_unit(lambda u: u.update(status="pending")), "incomplete"),
    "missing unit": (lambda m: m["units"].pop(min(m["units"])), "incomplete"),
    "schema": (lambda m: m.update(schema_version="2.0.0"), "schema 2.0.0"),
    "opf": (setting("opf", {}), "OPF labels"),
    "versions": (lambda m: m["versions"].update(generator="0.0.1"), "other versions"),
    "published 2.4.0": (lambda m: m["versions"].update(generator="2.4.0"), "other versions"),
    "seed": (setting("settings.seed", 12), r"settings\.seed differ"),
    "chunk_size": (setting("settings.chunk_size", 3), r"settings\.chunk_size differ"),
    "pv": (setting("pv.penetration", 0.25), r"pv\.penetration differ"),
    "removed key": (setting("labels", {"pf": True}), "labels differ"),
}


@pytest.mark.parametrize("case", MANIFEST_CASES)
def test_incomplete_or_other_datasets_are_refused(
    pf: dict[str, Path], tmp_path: Path, case: str
) -> None:
    change, match = MANIFEST_CASES[case]
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    edit_manifest(a, change)
    with pytest.raises(ValueError, match=match):
        merge([pf["b"], a], tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a"]  # nothing written


@pytest.mark.parametrize(
    "table",
    [
        "scenarios/scenario_meta", "scenarios/node_results", "scenarios/loads", "scenarios/der",
        "variants/variants", "variants/nodes", "variants/elements", "variants/element_terminals",
        "variants/yprim", "states/states", "states/yprim_state",
    ],
)  # fmt: skip
def test_a_dataset_without_one_of_its_parts_is_refused(
    pf: dict[str, Path], tmp_path: Path, table: str
) -> None:
    """Every unit ``done``, a part of one table gone; ``b``, whose network has no tap-dependent
    element, has no ``states/yprim_state`` and is complete."""
    assert not (pf["b"] / "states" / "yprim_state").exists()
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    part = max((a / table).iterdir())
    part.unlink()
    with pytest.raises(ValueError, match=f"{a} is incomplete: .*{table}"):
        merge([a, pf["b"]], tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a"]  # nothing written


@pytest.mark.parametrize("table", ["states/states", "states/yprim_state"])
def test_a_dataset_without_a_chunk_part_of_its_states_is_refused(
    pf: dict[str, Path], tmp_path: Path, table: str
) -> None:
    """States not merged per variant yet, in two parts each: complete, then without one."""
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    for path in sorted((a / "states").rglob("part-*.parquet")):
        data = pq.read_table(path)
        first = pc.equal(data["state_id"], data["state_id"][0])
        assert not pc.all(first).as_py()
        for c, rows in enumerate((first, pc.invert(first))):
            write_parquet(path.with_name(f"{path.stem}-{c:05d}.parquet"), data.filter(rows))
        path.unlink()
    same = tmp_path / "full"
    merge([a, pf["b"]], same)
    same_dataset(same, pf["full"])
    max((a / table).iterdir()).unlink()
    with pytest.raises(ValueError, match=f"incomplete: .*{table}"):
        merge([a, pf["b"]], tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "full"]


def state_ids(part: Path) -> set[str]:
    return set(pq.read_table(part, columns=["state_id"])["state_id"].to_pylist())


def replayed_states(root: Path) -> list[str | None]:
    """The state of each converged scenario, which solves back to its stored voltages."""
    reader = DatasetReader(root)
    ids = reader.meta["scenario_id"].to_pylist()
    solved = [sc for sc in reader.scenarios(ids) if sc.pf_status == "converged"]
    assert all(closed_loop(sc).max_dv_pu < 1e-6 for sc in solved)
    return [sc.state_id for sc in solved]


def test_a_run_stopped_between_its_two_state_tables(
    pf: dict[str, Path], stopped: dict[str, Path], tmp_path: Path
) -> None:
    """``states/states`` merged per variant, ``states/yprim_state`` in chunk parts: merges as it
    is; without a part that holds a state no other does, it is refused."""
    parts = {p: state_ids(p) for p in sorted((stopped["a"] / "states" / "yprim_state").iterdir())}
    assert len(parts) == 2 * 3  # variants x chunks
    assert len(list((stopped["a"] / "states" / "states").iterdir())) == 2  # one per variant
    full = tmp_path / "full"
    merge([stopped["a"], pf["b"]], full)
    same_dataset(full, pf["full"])
    alone = {
        part: ids.difference(*(others for p, others in parts.items() if p != part))
        for part, ids in parts.items()
    }
    assert any(alone.values())
    for part in (p for p, ids in alone.items() if ids):
        a = tmp_path / "a"
        shutil.copytree(stopped["a"], a)
        (a / "states" / "yprim_state" / part.name).unlink()
        with pytest.raises(ValueError, match=f"{a} is incomplete: .*yprim_state") as refusal:
            merge([a, pf["b"]], tmp_path / "out")
        assert any(state in str(refusal.value) for state in alone[part])
        shutil.rmtree(a)
    assert list(tmp_path.iterdir()) == [full]


def test_merged_yprims_without_those_of_a_state_are_refused(
    pf: dict[str, Path], tmp_path: Path
) -> None:
    """Both state tables merged per variant, one without a state of the other: a second run
    stopped between them and lost its chunk part."""
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    part = min((a / "states" / "yprim_state").iterdir())
    data = pq.read_table(part)
    lost = data["state_id"][0]
    write_parquet(part, data.filter(pc.not_equal(data["state_id"], lost)))
    with pytest.raises(ValueError, match=f"incomplete: .*yprim_state.*{lost}"):
        merge([a, pf["b"]], tmp_path / "out")
    assert list(tmp_path.iterdir()) == [a]


def test_a_state_whose_yprims_are_all_zero_is_not_lost(
    pf: dict[str, Path], stopped: dict[str, Path], tmp_path: Path
) -> None:
    """An open capacitor has no entries: the parts of its state are there without rows, and the
    state reads back as zero. Without the part of a closed one the dataset would read too, with
    the capacitor open, and without any part of a variant not at all: both are refused."""
    cap = tmp_path / "cap"
    shutil.copytree(stopped["cap"], cap)
    steps = {
        r["state_id"]: json.loads(r["capacitor_states"])["c"]
        for r in read_table(cap / "states" / "states").to_pylist()
    }
    parts = {p.name: state_ids(p) for p in sorted((cap / "states" / "yprim_state").iterdir())}
    stored = set[str]().union(*parts.values())
    assert stored == {state for state, s in steps.items() if s == [1]} != set(steps)
    assert len(parts) < 2 * 3  # a chunk whose controls never settled has no state, so no part

    def same_labels(out: Path) -> None:
        merge([cap, pf["b"]], out)
        assert set(replayed_states(out)) >= set(steps)

    same_labels(tmp_path / "x")
    # a disabled capacitor with a control: in the states, closed, and not an element
    for path in (cap / "states" / "states").iterdir():
        data = pq.read_table(path)
        both = [
            json.dumps(json.loads(c) | {"off": [1]}) for c in data["capacitor_states"].to_pylist()
        ]
        i = data.schema.get_field_index("capacitor_states")
        write_parquet(path, data.set_column(i, data.schema.field(i), pa.array(both)))
    same_labels(tmp_path / "off")
    # v0001 is in one state, open, in its every chunk: another part of it is enough
    name = "part-00000-0001-00000.parquet"
    assert parts[name] == set()
    (cap / "states" / "yprim_state" / name).unlink()
    same_labels(tmp_path / "y")
    [closed] = [name for name, ids in parts.items() if ids]
    for lost in ([closed], [name for name in parts if name.startswith("part-00000-0001")]):
        shutil.rmtree(cap)
        shutil.copytree(stopped["cap"], cap)
        for name in lost:
            (cap / "states" / "yprim_state" / name).unlink()
        with pytest.raises(ValueError, match=r"incomplete: .*yprim_state of state "):
            merge([cap, pf["b"]], tmp_path / "z")
    assert not (tmp_path / "z").exists()
    # the closed capacitor not enabled in the model: no Yprim to miss, as for the reader
    shutil.rmtree(cap)
    shutil.copytree(stopped["cap"], cap)
    (cap / "states" / "yprim_state" / closed).unlink()
    assert closed.startswith("part-00000-0000")
    edit_table(cap, "variants/elements", "enabled", False)  # of v0000
    merge([cap, pf["b"]], tmp_path / "z")


def test_a_closed_capacitor_of_0_kvar_has_no_yprims_to_lose(
    pf: dict[str, Path], stopped: dict[str, Path], tmp_path: Path
) -> None:
    """Closed or not it has no entries: the parts that would hold them are there without rows, per
    chunk and then merged per variant. One part of a chunk in a state is enough for it."""
    zero = tmp_path / "zero"
    shutil.copytree(stopped["zero"], zero)
    states = read_table(zero / "states" / "states").to_pylist()
    closed = {r["state_id"] for r in states if json.loads(r["capacitor_states"])["c"] == [1]}
    yprims = zero / "states" / "yprim_state"
    assert len(closed) == 2  # one per variant
    assert not any(map(state_ids, yprims.iterdir()))
    merge([zero, pf["b"]], tmp_path / "chunks")
    of_first = sorted(yprims.glob("part-00000-0000-*.parquet"))
    for path in of_first[1:]:
        path.unlink()
    merge([zero, pf["b"]], tmp_path / "one")
    DatasetWriter(zero).consolidate_states()
    assert len(list(yprims.iterdir())) == 2
    merge([zero, pf["b"]], tmp_path / "merged")
    for name in ("chunks", "one", "merged"):
        found = replayed_states(tmp_path / name)
        assert len(found) == 2 * 2 * 5
        assert closed < set(found)
    min(yprims.iterdir()).unlink()
    with pytest.raises(ValueError, match=r"incomplete: .*yprim_state of state "):
        merge([zero, pf["b"]], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_run_stopped_with_the_yprims_merged_before_the_states(
    tmp_path: Path, pf: dict[str, Path]
) -> None:
    """The mirror of :func:`test_a_run_stopped_between_its_two_state_tables`:
    ``states/yprim_state`` merged per variant while ``states/states`` is still in chunk parts.
    The completeness check reads the tables as they lie — the old code read the missing merged
    ``states/states`` part and crashed with ``FileNotFoundError`` — and the merge succeeds."""
    root = tmp_path / "root"
    cat = catalog(root)
    write_circuit(root / "src" / "cap", {"master.dss": CAPACITOR["master.dss"]})
    networks = dict(cat.networks)
    networks["t/cap"] = Network(id="t/cap", source="src", master="cap/master.dss")
    cat = Catalog(sources=cat.sources, networks=networks)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(writer_module, "STATE_TABLES", ("states/yprim_state",))
        cap = generated(root, cat, "cap", ["t/cap"], 2, 5)
    assert len(list((cap / "states" / "yprim_state").iterdir())) == 2  # merged, one per variant
    assert len(list((cap / "states" / "states").iterdir())) == 5  # still chunk parts
    manifest = merge([cap, pf["b"]], tmp_path / "out")
    assert {u.status for u in manifest.units.values()} == {"done"}
    reader = DatasetReader(tmp_path / "out")
    assert reader.meta.num_rows == 2 * 5 + 2 * 5  # cap (1 network) + b (1 network) scenarios


def test_a_lost_chunk_part_beside_a_merged_one_is_refused(
    pf: dict[str, Path], stopped: dict[str, Path], tmp_path: Path
) -> None:
    """A finished dataset, resumed for a chunk and stopped before it merged the new states: the
    merged part does not cover the state of that chunk, whose capacitor is closed."""
    cap = tmp_path / "cap"
    shutil.copytree(stopped["cap"], cap)
    states, yprims = cap / "states" / "states", cap / "states" / "yprim_state"
    [late] = [p for p in yprims.iterdir() if state_ids(p)]
    merged = "part-00000-0000.parquet"
    data = pq.read_table(states / merged)
    new = pc.is_in(data["state_id"], pa.array(sorted(state_ids(late))))
    write_parquet(states / late.name, data.filter(new))
    write_parquet(states / merged, data.filter(pc.invert(new)))
    (yprims / "part-00000-0000-00000.parquet").rename(yprims / merged)
    merge([cap, pf["b"]], tmp_path / "whole")
    late.unlink()
    with pytest.raises(ValueError, match=r"incomplete: .*yprim_state of state "):
        merge([cap, pf["b"]], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_output_that_lost_a_part_is_not_published(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An input part that vanishes while it is copied."""
    copy_variant = merge_module._copy_variant

    def lose(src: Path, dst: Path, *key: int) -> None:
        copy_variant(src, dst, *key)
        max((dst / "scenarios" / "loads").iterdir()).unlink()

    monkeypatch.setattr(merge_module, "_copy_variant", lose)
    with pytest.raises(ValueError, match=r"incomplete: .*scenarios/loads/part-"):
        merge([pf["a"], pf["b"]], tmp_path / "out")
    assert list(tmp_path.iterdir()) == []


def test_other_copies_of_a_network_or_variant_are_refused(
    pf: dict[str, Path], tmp_path: Path
) -> None:
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    edit_table(a, "variants/variants", "perturbation", "{}")
    with pytest.raises(ValueError, match=r"t/reg/v0000 differs .*not the same variant"):
        merge([pf["full"], a], tmp_path / "out")
    shutil.rmtree(a)
    shutil.copytree(pf["a"], a)
    edit_table(a, "states/states", "taps", "{}")
    with pytest.raises(ValueError, match=r"t/reg/v0000: a network state differs"):
        merge([pf["full"], a], tmp_path / "out")
    shutil.rmtree(a)
    shutil.copytree(pf["a"], a)
    edit_table(a, "catalog/networks", "source_sha256", "0" * 64)
    with pytest.raises(ValueError, match=r"t/reg differs .*not the same network"):
        merge([a, pf["full"]], tmp_path / "out")
    b = tmp_path / "b"
    shutil.copytree(pf["b"], b)
    for root, master in ((a, "/x.dss"), (b, "/y.dss")):
        shutil.rmtree(root)
        shutil.copytree(pf[root.name], root)
        edit_manifest(root, setting("networks.custom", [{"id": "c", "master": master}]))
    with pytest.raises(ValueError, match=r"networks\.custom 'c'"):
        merge([a, b], tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("names", "match"),
    [
        (["z", "b"], r"t/reg has 1 variant\(s\)"),  # a network with fewer variants
        (["a", "z"], r"t/reg/v0001 has 5 scenario\(s\)"),  # a variant with fewer scenarios
        (["a"], "two datasets or more"),
        (["a", "a"], "given twice"),
    ],
)
def test_merges_that_are_not_one_generation_are_refused(
    pf: dict[str, Path], tmp_path: Path, names: list[str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        merge([pf[n] for n in names], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_output_directory(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New or empty; a dataset only with ``overwrite``; never anything else, nor an input, a
    directory inside one or one holding one. A failure keeps the dataset it would replace."""
    inputs = [pf["a"], pf["b"]]
    with pytest.raises(ValueError, match="not a dataset"):
        merge([tmp_path / "none", pf["b"]], tmp_path / "out")
    for out in (pf["a"], pf["a"] / "sub", pf["a"].parent):
        with pytest.raises(ValueError, match="overlaps the input"):
            merge(inputs, out, overwrite=True)
    with pytest.raises(ValueError, match="'a b' is not a dataset name"):
        merge(inputs, tmp_path / "a b")
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not a dataset"):
        merge(inputs, other, overwrite=True)
    assert (other / "keep.txt").read_text() == "x"

    out = tmp_path / "full"
    out.mkdir()  # empty: written
    merge(inputs, out)
    with pytest.raises(ValueError, match="holds a dataset"):
        merge(inputs, out)
    before = snapshot(out)

    def fail(*_: Any) -> None:
        raise RuntimeError("stop")

    with monkeypatch.context() as m:
        m.setattr(merge_module, "write_card", fail)
        with pytest.raises(RuntimeError, match="stop"):
            merge(inputs, out, overwrite=True)
    assert snapshot(out) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full", "other"]
    # replaced, though of a release that hashed its config otherwise and had no ``citation``
    edit_manifest(out, lambda m: m.update(schema_version="1.0.0", config_hash="0" * 64))
    networks = out / "catalog" / "networks.parquet"
    write_parquet(networks, pq.read_table(networks).drop_columns(["citation"]))
    merge([pf["full"], pf["z"], pf["y"]], out, overwrite=True)
    assert Manifest.load(out).config["scenarios"]["n_scenarios_per_variant"] == 8
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full", "other"]
    unnamed = merge(inputs, tmp_path / "other" / ".." / "named")  # named as resolved
    assert unnamed.root == tmp_path.resolve() / "named"
    assert unnamed.config["dataset_name"] == "named"


FOREIGN = {
    "other program": b'{"application": "unrelated"}',
    "its own keys": b'{"schema_version": "1", "config": {}, "config_hash": "", "versions": {},'
    b' "networks": [], "units": {}}',
    "its own generator": b'{"schema_version": "1", "config": {}, "config_hash": "",'
    b' "versions": {"generator": "otherapp"}, "networks": [], "units": {}}',
    "its own networks": b'{"schema_version": "1", "config": {}, "config_hash": "",'
    b' "versions": {"generator": "otherapp"}, "networks": [{"name": "lan"}], "units": {}}',
    "its list of networks": b'{"schema_version": "1", "config": {}, "config_hash": "",'
    b' "versions": {"generator": "otherapp"}, "networks": ["lan"], "units": {}}',
    "a list": b"[1]",
    "not JSON": b"cache",
    "not text": b"\xff\xfe",
}


def refused_as_no_dataset(folder: Path, dataset: Path, other: Path) -> None:
    """``folder`` is neither replaced by the merge of the other two, nor merged; its files stay."""
    before = snapshot(folder)
    for overwrite in (True, False):
        with pytest.raises(ValueError, match=rf"{folder} is not a dataset .*not touched"):
            merge([dataset, other], folder, overwrite=overwrite)
    with pytest.raises(ValueError, match=f"{folder} is not a dataset"):
        merge([dataset, folder], folder.parent / "out")
    assert snapshot(folder) == before
    assert list(folder.parent.iterdir()) == [folder]


@pytest.mark.parametrize("catalog_of", ["text", "a dataset", "no network"])
@pytest.mark.parametrize("case", FOREIGN)
def test_a_folder_with_the_manifest_of_another_program_is_refused(
    pf: dict[str, Path], tmp_path: Path, case: str, catalog_of: str
) -> None:
    folder = tmp_path / "other"
    (folder / "catalog").mkdir(parents=True)
    (folder / MANIFEST).write_bytes(FOREIGN[case])
    path, ours = folder / "catalog" / "networks.parquet", pf["a"] / "catalog" / "networks.parquet"
    if catalog_of == "text":
        path.write_text("x")
    else:
        rows = 0 if catalog_of == "no network" else None
        write_parquet(path, pq.read_table(ours).slice(0, rows))
    refused_as_no_dataset(folder, pf["a"], pf["b"])


@pytest.mark.parametrize(
    "case",
    ["none", "a directory", "text", "empty", "cut short", "other columns", "other networks",
     "another index", "fewer networks"],
)  # fmt: skip
def test_a_folder_with_a_copied_manifest_is_refused(
    pf: dict[str, Path], tmp_path: Path, case: str
) -> None:
    """The manifest of ``full``, without its ``catalog/networks``."""
    folder = tmp_path / "other"
    (folder / "catalog").mkdir(parents=True)
    (folder / "keep.txt").write_text("x")
    shutil.copyfile(pf["full"] / MANIFEST, folder / MANIFEST)
    path, ours = (p / "catalog" / "networks.parquet" for p in (folder, pf["full"]))
    table = pq.read_table(ours)
    index = table.schema.get_field_index("network_idx")
    if case == "a directory":
        path.mkdir()
        shutil.copyfile(ours, path / "part-0.parquet")
    elif case in ("text", "empty", "cut short"):
        data = ours.read_bytes()
        path.write_bytes({"text": b"x", "empty": b"", "cut short": data[: len(data) // 2]}[case])
    elif case != "none":
        write_parquet(
            path,
            {
                "other columns": table.select(["source", "license"]),
                "other networks": pq.read_table(pf["a"] / "catalog" / "networks.parquet"),
                "another index": table.set_column(
                    index, table.schema.field(index), pa.array([1, 0], pa.int32())
                ),
                "fewer networks": table.slice(0, 1),
            }[case],
        )
    refused_as_no_dataset(folder, pf["a"], pf["b"])


@pytest.mark.parametrize("part", ["none", "text", "another network's", "not planned"])
def test_copies_of_a_manifest_and_its_catalog_are_not_replaced(
    pf: dict[str, Path], tmp_path: Path, part: str
) -> None:
    """They name a dataset but hold none of its data."""
    folder = tmp_path / "other"
    (folder / "catalog").mkdir(parents=True)
    (folder / "keep.txt").write_text("x")
    for rel in (MANIFEST, "catalog/networks.parquet"):
        shutil.copyfile(pf["a"] / rel, folder / rel)
    variants = folder / "variants" / "variants"
    if part != "none":
        variants.mkdir(parents=True)
        first = "part-00000-0000.parquet"
        if part == "text":
            (variants / first).write_text("x")
        else:
            source = pf["b" if part == "another network's" else "a"] / "variants" / "variants"
            name = first if part == "another network's" else "part-00000-0007.parquet"
            shutil.copyfile(source / first, variants / name)
    before = snapshot(folder)
    for overwrite in (True, False):
        with pytest.raises(ValueError, match=rf"{folder} is not a dataset .*not touched"):
            merge([pf["a"], pf["b"]], folder, overwrite=overwrite)
    assert snapshot(folder) == before
    assert list(tmp_path.iterdir()) == [folder]


def test_a_dataset_whose_first_variant_failed_is_replaced(
    pf: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "full"
    shutil.copytree(pf["a"], out)
    for path in out.rglob("part-00000-0000*.parquet"):
        path.unlink()
    merge([pf["a"], pf["b"]], out, overwrite=True)
    same_dataset(out, pf["full"])


def replace_fails(monkeypatch: pytest.MonkeyPatch, out: Path, times: int) -> None:
    """The next ``times`` renames to ``out`` fail, any other works."""
    replace, left = os.replace, [times]

    def fail(src: Path, dst: Path) -> None:
        if Path(dst) == out and left[0]:
            left[0] -= 1
            raise OSError(f"no rename to {Path(dst).name}")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail)


@pytest.mark.parametrize("held", ["dataset", "nothing", None])
def test_a_failed_final_rename_puts_the_output_back(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str | None
) -> None:
    """The dataset, the empty directory or the absence of one, as before; no other directory
    stays; the merge then works."""
    inputs = [pf["a"], pf["b"]]
    inputs_before = [snapshot(p) for p in inputs]
    out = tmp_path / "full"
    if held == "dataset":
        shutil.copytree(pf["z"], out)
    elif held == "nothing":
        out.mkdir()
    before = snapshot(out)
    with monkeypatch.context() as m:
        replace_fails(m, out, 1)
        with pytest.raises(OSError, match=r"^no rename to full$"):
            merge(inputs, out, overwrite=True)
    assert list(tmp_path.iterdir()) == ([] if held is None else [out])
    assert snapshot(out) == before
    assert [snapshot(p) for p in inputs] == inputs_before
    merge(inputs, out, overwrite=True)
    same_dataset(out, pf["full"])
    assert list(tmp_path.iterdir()) == [out]


def test_a_dataset_that_cannot_be_put_back_is_kept_aside(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "full"
    shutil.copytree(pf["z"], out)
    before = snapshot(out)
    replace_fails(monkeypatch, out, 2)
    with pytest.raises(OSError, match=r"no rename to full.* is kept in ") as failure:
        merge([pf["a"], pf["b"]], out, overwrite=True)
    [kept] = tmp_path.iterdir()  # the merged dataset is not
    assert str(kept) in str(failure.value)
    assert snapshot(kept) == before


def test_a_replaced_dataset_that_cannot_be_deleted_is_reported(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "full"
    shutil.copytree(pf["z"], out)

    def fail(path: Path, **_: Any) -> None:
        raise OSError(f"busy: {path}")

    monkeypatch.setattr(shutil, "rmtree", fail)
    with pytest.warns(UserWarning, match="busy"):
        merge([pf["a"], pf["b"]], out, overwrite=True)
    same_dataset(out, pf["full"])


def test_an_output_written_during_the_merge_is_not_replaced(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "full"
    write_card = merge_module.write_card

    def meanwhile(*args: Any) -> Any:
        out.mkdir()
        (out / "keep.txt").write_text("x")
        return write_card(*args)

    monkeypatch.setattr(merge_module, "write_card", meanwhile)
    with pytest.raises(ValueError, match=r"not a dataset .*not touched"):
        merge([pf["a"], pf["b"]], out)
    assert snapshot(out) == {"keep.txt": b"x"}
    assert list(tmp_path.iterdir()) == [out]


def test_an_input_under_another_name_is_not_replaced(
    pf: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where a file system ignores case, ``A`` is the input ``a`` and the paths do not tell."""
    a = tmp_path / "a"
    shutil.copytree(pf["a"], a)
    before = snapshot(a)
    monkeypatch.setattr(merge_module, "_check_out", lambda *_: None)
    with pytest.raises(ValueError, match="overlaps the input"):
        merge([a, pf["b"]], a, overwrite=True)
    assert snapshot(a) == before
    assert list(tmp_path.iterdir()) == [a]


# ----------------------------------------------------------------------------- command line


def cli(*args: str | Path) -> Any:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    return CliRunner().invoke(app, ["merge", *map(str, args)])


def test_the_command(pf: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "full"
    result = cli(pf["a"], pf["b"], "--out", out)
    assert result.exit_code == 0, result.output
    assert "merged 2 datasets: 2 network(s) x 2 variant(s) x 5 scenarios" in result.output
    assert "scenarios: 20 (converged 20)" in result.output
    assert f"dataset: {out}" in result.output
    same_dataset(out, pf["full"])
    for args, match in (
        ([pf["a"], pf["b"], "--out", out], "holds a dataset"),
        ([pf["a"], "--out", tmp_path / "x"], "two datasets or more"),
        ([pf["z"], pf["b"], "--out", tmp_path / "x"], "would not have"),
        ([pf["a"], tmp_path / "none", "--out", tmp_path / "x"], "not a dataset"),
    ):
        result = cli(*args)
        assert result.exit_code == 2, result.output
        assert match in result.output
    assert cli(pf["a"], pf["b"], "--out", out, "--overwrite").exit_code == 0


def test_the_merge_imports_no_engine() -> None:
    code = (
        "import sys, gridfm_datakit_distr.io.merge\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('opendssdirect', 'dss', 'casadi')"
        " or m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
