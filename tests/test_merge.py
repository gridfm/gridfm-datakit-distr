"""Tests for ``merge`` (``io/merge.py``): datasets of one config merge into the dataset that
``generate`` writes for the merged config, which every reader reads as generated."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation.splits import REGIMES, make_splits
from gridfm_datakit_distr.io import merge as merge_module
from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.writer import write_parquet
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.networks.catalog import Catalog
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import CONFIG, catalog, same_dataset

PF = {  # name -> (networks, variants, scenarios per variant); chunk_size 2
    "a": (["t/reg"], 2, 5),
    "b": (["t/feeder"], 2, 5),
    "full": (["t/feeder", "t/reg"], 2, 5),  # what merging a and b gives
    "y": (["t/feeder", "t/reg"], 2, 8),
    "z": (["t/reg"], 1, 8),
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
    from gridfm_datakit_distr.validate.closed_loop import closed_loop
    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset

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
    """Every scenario has the split of every regime it had in its input."""
    extra = {"held_out_source": {"test_source": "src"}}
    for regime in REGIMES:
        options = {"only_labelled": False, **extra.get(regime, {})}
        before = {
            **key_of(make_splits(pf["a"], regime, **options)),
            **key_of(make_splits(pf["b"], regime, **options)),
        }
        assert key_of(make_splits(merged, regime, **options)) == before, regime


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


# ---------------------------------------------------------------------------------- OPF labels


def test_datasets_with_opf_labels(tmp_path: Path) -> None:
    """With OPF labels (and DG): the OPF tables are moved with their scenarios, the manifest
    keeps each network's ``dg`` and ``opf_not_supported``, and the labels evaluate."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES
    from gridfm_datakit_distr.stats.compute import summary
    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
    from tests.circuits import dg_catalog
    from tests.test_evaluation_opf import STORED

    base = {"dataset_name": "-", **copy.deepcopy(STORED["dg"])}
    cat = dg_catalog(tmp_path)
    full = generated(tmp_path, cat, "full", ["t/dg", "t/lv"], 1, 6, base)
    lv = generated(tmp_path, cat, "lv", ["t/lv"], 1, 6, base)
    dg = generated(tmp_path, cat, "dg", ["t/dg"], 1, 6, base)
    out = tmp_path / "merged" / "full"
    manifest = merge([lv, dg], out)  # t/lv: network 0 -> 1
    same_dataset(out, full)
    assert manifest.networks == Manifest.load(full).networks
    assert {n["dg"]["status"] for n in manifest.networks} == {"ok", "no_site"}

    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    opf = list(reader.opf_scenarios(ids))
    assert [o.scenario_id for o in opf] == ids
    labelled = [o.scenario_id for o in opf if o.opf_status in LABEL_STATUSES]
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
    merge([pf["full"], pf["z"], pf["y"]], out, overwrite=True)  # replaced
    assert Manifest.load(out).config["scenarios"]["n_scenarios_per_variant"] == 8
    unnamed = merge(inputs, tmp_path / "other" / ".." / "named")  # named as resolved
    assert unnamed.root == tmp_path.resolve() / "named"
    assert unnamed.config["dataset_name"] == "named"


# ----------------------------------------------------------------------------- command line


def cli(*args: str | Path) -> Any:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    return CliRunner(env={"NO_COLOR": "1", "TERM": "dumb", "FORCE_COLOR": ""}).invoke(
        app, ["merge", *map(str, args)]
    )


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
