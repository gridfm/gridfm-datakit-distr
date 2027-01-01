"""Tests for the executor: units, processes, manifest, resume."""

from __future__ import annotations

import copy
import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr import __version__
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import datakit_columns as datakit
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.writer import STATE_TABLES
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.networks.fetch import ChecksumError
from gridfm_datakit_distr.solve import executor
from gridfm_datakit_distr.solve.executor import (
    GenerationError,
    generate,
    jobs_of,
    plan_units,
)
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.factor_graph import DEVICE_KINDS, FactorGraphDataset
from gridfm_datakit_distr.views.posseq_export import export_posseq
from gridfm_datakit_distr.views.stored import PosSeqSettings, VariantStore
from tests.balance import power_balance
from tests.circuits import VARIANT_FEEDER, write_circuit

# A regulator bank with controllers (the states vary with tap jitter) and a lateral.
REGULATED = {
    "master.dss": """\
Clear
New Circuit.reg basekv=12.47 pu=1.0 phases=3 bus1=src angle=0 MVAsc3=200 MVAsc1=200
New Transformer.ra phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[500 500] xhl=1 %rs=[0.1 0.1] bank=reg
New Transformer.rb phases=1 windings=2 buses=[src.2 r.2] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[500 500] xhl=1 %rs=[0.1 0.1] bank=reg
New Transformer.rc phases=1 windings=2 buses=[src.3 r.3] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[500 500] xhl=1 %rs=[0.1 0.1] bank=reg
New RegControl.ca transformer=ra winding=2 vreg=122 band=2 ptratio=60
New RegControl.cb transformer=rb winding=2 vreg=122 band=2 ptratio=60
New RegControl.cc transformer=rc winding=2 vreg=122 band=2 ptratio=60
New Line.l1 bus1=r.1.2.3 bus2=a.1.2.3 phases=3 r1=0.3 x1=0.6 r0=0.6 x0=1.2 c1=10 c0=5
~ length=2 units=km
New Line.lat bus1=a.1 bus2=x.1 phases=1 r1=0.4 x1=0.4 r0=0.4 x0=0.4 c1=0 c0=0
~ length=0.5 units=km
New Load.la bus1=a.1.2.3 phases=3 kV=12.47 kW=1500 kvar=500 model=1
New Load.lb bus1=a.2 phases=1 kV=7.2 kW=300 kvar=100 model=1
New Load.lx bus1=x.1 phases=1 kV=7.2 kW=200 kvar=50 model=1
Set VoltageBases=[12.47]
CalcVoltageBases
""",
}

CONFIG: dict[str, Any] = {
    "dataset_name": "d",
    "networks": {"include": ["t/*"]},
    "variants": {"n_variants": 2},
    "pv": {"penetration": 0.5},
    "scenarios": {"n_scenarios_per_variant": 5, "controls": {"tap_jitter_steps": 1}},
    "settings": {"seed": 11, "chunk_size": 2, "num_processes": 1},
}
TIMINGS = {"t_solve_s", "t_extract_s"}


def catalog(root: Path) -> Catalog:
    write_circuit(root / "src" / "feeder", VARIANT_FEEDER)
    write_circuit(root / "src" / "reg", REGULATED)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    networks = {
        "t/feeder": Network(id="t/feeder", source="src", master="feeder/master.dss"),
        "t/reg": Network(id="t/reg", source="src", master="reg/master.dss"),
    }
    return Catalog(sources={"src": source}, networks=networks)


def config(**settings: Any) -> GenerationConfig:
    data = copy.deepcopy(CONFIG)
    data["settings"].update(settings)
    return GenerationConfig.model_validate(data)


def files(root: Path) -> dict[str, Path]:
    return {
        str(p.relative_to(root)): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }


def same_dataset(a: Path, b: Path) -> None:
    """Equal files but for the timing columns (and the manifest's execution settings)."""
    fa, fb = files(a), files(b)
    assert sorted(fa) == sorted(fb)
    for rel, pa_ in fa.items():
        if rel.endswith(".parquet"):
            ta, tb = pq.read_table(pa_), pq.read_table(fb[rel])
            drop = [c for c in ta.column_names if c in TIMINGS]
            assert ta.drop_columns(drop).equals(tb.drop_columns(drop)), rel
        else:
            assert pa_.read_bytes() == fb[rel].read_bytes(), rel
    ma, mb = Manifest.load(a), Manifest.load(b)
    assert ma.config_hash == mb.config_hash
    assert {k: u.status for k, u in ma.units.items()} == {k: u.status for k, u in mb.units.items()}


# ------------------------------------------------------------------------------------- planning


def test_units(tmp_path: Path) -> None:
    cfg = config()
    jobs = jobs_of(cfg, catalog(tmp_path))
    assert [(j.network_idx, j.network.id) for j in jobs] == [(0, "t/feeder"), (1, "t/reg")]
    units = plan_units(cfg, jobs)
    assert len(units) == 2 * 2 * 3  # networks x variants x chunks (2 + 2 + 1 scenarios)
    assert [(u.chunk, u.first, u.stop) for u in units[:3]] == [(0, 0, 2), (1, 2, 4), (2, 4, 5)]


# ----------------------------------------------------------------------------------- generation


def test_a_dataset(tmp_path: Path) -> None:
    out = tmp_path / "out"
    manifest = generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    assert {u.status for u in manifest.units.values()} == {"done"}
    assert all(u.peak_rss_mib is not None and u.peak_rss_mib > 50 for u in manifest.units.values())
    meta = pq.read_table(out / "scenarios" / "scenario_meta")
    ids = meta.column("scenario_id").to_pylist()
    assert len(ids) == len(set(ids)) == 2 * 2 * 5  # networks x variants x scenarios
    # chunk parts merged per variant
    assert sorted(p.name for p in (out / "states" / "states").glob("*.parquet")) == [
        "part-00000-0000.parquet", "part-00000-0001.parquet",
        "part-00001-0000.parquet", "part-00001-0001.parquet",
    ]  # fmt: skip
    states = pq.read_table(out / "states" / "states")
    with_state = {s for s in meta.column("state_id").to_pylist() if s is not None}
    assert set(states.column("state_id").to_pylist()) == with_state
    assert len(set(states.column("state_id").to_pylist())) == states.num_rows
    # the origin is per scenario: scenarios that share a state can reach it by different routes
    assert "origin" not in states.column_names
    rows = meta.select(["network_id", "state_id", "origin"]).to_pylist()
    assert all((r["state_id"] is None) == (r["origin"] is None) for r in rows)
    reg = {r["origin"] for r in rows if r["network_id"] == "t/reg" and r["origin"]}
    feeder = {r["origin"] for r in rows if r["network_id"] == "t/feeder" and r["origin"]}
    assert "static_settle+jitter" in reg
    assert feeder == {"static_settle"}  # no regulator to jitter
    assert not (out / "views").exists()  # the truth only
    assert not (out / "scenarios" / "element_results").exists()  # never stored: Yprim · V
    exports = export_posseq(out, tmp_path / "export", processes=2)
    assert [r.network_id for r in exports] == ["t/feeder", "t/reg"]
    for r in exports:
        raw = r.raw_dir
        assert r.scenarios == 2 * 5
        assert r.statuses == {"converged": 10}
        assert (raw / "n_scenarios.txt").read_text(encoding="utf-8") == "10"
        assert pq.read_table(raw.parent / "posseq_scenarios.parquet").num_rows == 10
        assert pq.read_table(raw.parent / "posseq_mapping.parquet").num_rows > 0
        assert not (raw.parent / ".posseq-work").exists()
        tables = {}
        for kind, name in datakit.FILES.items():
            written = pq.read_table(raw / name / "scenario_partition=0")
            assert written.column_names == ["scenario", *schema.DATAKIT_TABLES[kind].names]
            scenario = written.column("scenario").to_numpy()
            assert scenario.min() == 0  # graphkit's assertion: 0 .. n - 1
            assert scenario.max() == len(np.unique(scenario)) - 1
            tables[kind] = written
        balance = power_balance(tables["bus"], tables["branch"])
        assert balance.max() < 1e-6  # MW: datakit's power balance on the exported tables
    owner = {  # the backbone bus each lateral bus aggregates to: the export's own mapping
        bus: row["backbone_bus"]
        for r in exports
        for row in pq.read_table(r.raw_dir.parent / "posseq_mapping.parquet").to_pylist()
        for bus in json.loads(row["aggregated_buses"])
    }
    assert owner["b4"] == "b2"  # VARIANT_FEEDER's lateral
    assert owner["x"] == "a"  # REGULATED's lateral
    networks = pq.read_table(out / "catalog" / "networks.parquet")
    schema.check_schema(networks, schema.CATALOG_NETWORKS, "catalog/networks")
    assert networks.column("network_id").to_pylist() == ["t/feeder", "t/reg"]
    assert set(networks.column("citation").to_pylist()) == {"-"}  # the test source's
    assert not (out / "catalog" / "passports").exists()
    card = (out / "README.md").read_text(encoding="utf-8")
    assert card.startswith("# d\n")


def test_generation_imports_no_view() -> None:
    """The views are computed from a dataset, after it: generation and the dataset I/O do not
    depend on them."""
    code = (
        "import sys, gridfm_datakit_distr.solve.executor, gridfm_datakit_distr.io.reader\n"
        "bad = [m for m in sys.modules if m.startswith('gridfm_datakit_distr.views')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_same_dataset_with_several_processes(tmp_path: Path) -> None:
    """The same dataset with 1 process and with 4."""
    cat = catalog(tmp_path)
    generate(config(), tmp_path / "a", catalog=cat, root=tmp_path)
    parallel = config(num_processes=4)
    generate(parallel, tmp_path / "b", catalog=cat, root=tmp_path)
    same_dataset(tmp_path / "a", tmp_path / "b")


def test_an_interrupted_run_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No duplicates, and the dataset of an uninterrupted run."""
    cat = catalog(tmp_path)
    generate(config(), tmp_path / "full", catalog=cat, root=tmp_path)
    real = executor.run_unit
    calls: list[str] = []

    def crashing(unit: Any) -> Any:
        if len(calls) == 5:
            raise KeyboardInterrupt
        calls.append(unit.key)
        return real(unit)

    monkeypatch.setattr(executor, "run_unit", crashing)
    out = tmp_path / "resumed"
    with pytest.raises(KeyboardInterrupt):
        generate(config(), out, catalog=cat, root=tmp_path)
    done = {k for k, u in Manifest.load(out).units.items() if u.status == "done"}
    assert done == set(calls)
    monkeypatch.undo()
    rerun: list[str] = []

    def counting(unit: Any) -> Any:
        rerun.append(unit.key)
        return real(unit)

    monkeypatch.setattr(executor, "run_unit", counting)
    generate(config(), out, catalog=cat, root=tmp_path)
    assert set(rerun).isdisjoint(done)  # done units are not run again
    same_dataset(tmp_path / "full", out)


def test_a_crash_with_an_uncompacted_journal_resumes(tmp_path: Path) -> None:
    """A kill between compactions leaves the unit journal behind: ``Manifest.load`` replays it
    (exact unit states, a torn last line ignored) over the stale ``manifest.json``, and a resume
    runs only the pending units, ending with the dataset of an uninterrupted run."""
    from gridfm_datakit_distr.io.manifest import JOURNAL, MANIFEST

    cat = catalog(tmp_path)
    generate(config(), tmp_path / "full", catalog=cat, root=tmp_path)
    out = tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    crashed = Manifest.load(out)
    rewound = [u for u in crashed.units.values() if u.network_id == "t/reg"]
    assert rewound
    for u in rewound:
        crashed.finish(u, "pending")  # journal lines only: below the compaction threshold
    with (out / JOURNAL).open("a", encoding="utf-8") as journal:
        journal.write('{"network_id": "torn')  # a crash mid-write: ignored on replay
    stored = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    assert all(u["status"] == "done" for u in stored["units"].values())  # manifest.json stale
    loaded = Manifest.load(out)  # the journal replayed over it
    assert all(loaded.units[u.key].status == "pending" for u in rewound)
    done = sum(u.status == "done" for u in loaded.units.values())
    assert done == len(loaded.units) - len(rewound)
    manifest = generate(config(), out, catalog=cat, root=tmp_path)
    assert {u.status for u in manifest.units.values()} == {"done"}
    assert not (out / JOURNAL).exists()  # finalisation compacted the journal away
    same_dataset(tmp_path / "full", out)


def test_a_copy_that_lost_parts_is_refused_then_completed_by_a_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A done dataset that lost a scenario part and a variant part: a read refuses it (the
    loads were read as none, zeros beside the stored voltages); a resume runs the two units that
    wrote them again and ends with the dataset of the first run."""
    cat, out = catalog(tmp_path), tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    original = FactorGraphDataset(out)[0]
    loads = original.static.devices.kind == DEVICE_KINDS.index("load")
    assert np.count_nonzero(original.p0_pu[loads])
    shutil.copytree(out, tmp_path / "full")
    lost = "scenarios/loads/part-00000-0000-00000.parquet"
    (out / lost).unlink()
    (out / "variants/nodes/part-00001-0001.parquet").unlink()
    refusal = rf"{out} is incomplete: {lost} is missing"
    with pytest.raises(ValueError, match=refusal):
        FactorGraphDataset(out)[0]
    settings = PosSeqSettings.from_manifest(Manifest.load(out).config)
    with pytest.raises(ValueError, match=refusal):
        VariantStore(out, 0, 0, settings)
    real = executor.run_unit
    rerun: list[str] = []

    def counting(unit: Any) -> Any:
        rerun.append(unit.key)
        return real(unit)

    monkeypatch.setattr(executor, "run_unit", counting)
    generate(config(), out, catalog=cat, root=tmp_path)
    assert rerun == ["00000-0000-00000", "00001-0001-00000"]
    graph = FactorGraphDataset(out)[0]
    np.testing.assert_array_equal(graph.p0_pu, original.p0_pu)
    np.testing.assert_array_equal(graph.v_pf_pu, original.v_pf_pu)
    same_dataset(tmp_path / "full", out)


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Catalog]:
    """A done dataset ``out`` of :func:`config` in the root of its catalog; a new run reads no
    state (``missing_states`` is not called)."""
    root = tmp_path_factory.mktemp("done")
    cat = catalog(root)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(executor, "missing_states", None)
        generate(config(), root / "out", catalog=cat, root=root)
    return root, cat


REG = ["00001-0000-00000", "00001-0000-00001", "00001-0000-00002"]
"""The units of t/reg's first variant, with a regulator: its states have Yprims."""
STATES, YPRIMS = "states/states/part-00001-0000", "states/yprim_state/part-00001-0000"
ELEMENTS = "variants/elements/part-00001-0000"


@pytest.mark.parametrize(
    "lost",
    [
        [STATES],
        [YPRIMS],
        ["scenarios/scenario_meta/part-00001-0000-00001", YPRIMS],
        [ELEMENTS, STATES],
        [ELEMENTS, YPRIMS],
    ],
)
def test_a_resume_runs_again_a_variant_that_lost_states(
    done: tuple[Path, Catalog], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: list[str]
) -> None:
    """A done dataset that lost the merged states of a variant, alone or with a part of a unit:
    a resume runs every unit of the variant again (a unit writes each state it meets), also
    without ``variants/elements``, which tells the Yprims a state needs, and ends with the
    dataset of the first run."""
    root, cat = done
    out = shutil.copytree(root / "out", tmp_path / "out")
    for rel in lost:
        (out / f"{rel}.parquet").unlink()
    real = executor.run_unit
    rerun: list[str] = []

    def counting(unit: Any) -> Any:
        rerun.append(unit.key)
        return real(unit)

    monkeypatch.setattr(executor, "run_unit", counting)
    generate(config(), out, catalog=cat, root=root)
    assert rerun == REG
    same_dataset(root / "out", out)


def test_an_interrupted_pool_stops_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C with several processes: the queued units are cancelled, not run unrecorded."""
    cat = catalog(tmp_path)
    cfg = config(num_processes=2, chunk_size=1)  # 20 units
    real = executor._record

    def interrupted(*args: Any) -> None:
        real(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "_record", interrupted)
    out = tmp_path / "resumed"
    with pytest.raises(KeyboardInterrupt):
        generate(cfg, out, catalog=cat, root=tmp_path)
    ran = list((out / "scenarios" / "scenario_meta").glob("part-*.parquet"))
    assert 1 <= len(ran) < 20
    monkeypatch.undo()
    generate(cfg, out, catalog=cat, root=tmp_path)
    generate(cfg, tmp_path / "full", catalog=cat, root=tmp_path)
    same_dataset(tmp_path / "full", out)


def test_another_config_needs_overwrite(tmp_path: Path) -> None:
    cat = catalog(tmp_path)
    out = tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    with pytest.raises(GenerationError, match="another config"):
        generate(config(seed=12), out, catalog=cat, root=tmp_path)
    manifest = generate(config(seed=12, overwrite=True), out, catalog=cat, root=tmp_path)
    assert manifest.config["settings"]["seed"] == 12
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "notes.txt").write_text("mine")
    with pytest.raises(GenerationError, match="not a dataset"):
        generate(config(), stray, catalog=cat, root=tmp_path)
    assert (stray / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize("earlier", ["2.2.0", "2.4.0"])
def test_a_dataset_of_an_earlier_build_needs_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier: str
) -> None:
    """Same schema version, earlier generator, so its datasets are not resumed. 2.2.0 wrote
    schema 2.2.0 without the network's own generators in ``scenarios/der``. 2.4.0 is the last
    published release, the upgrade case of this release. Refused untouched, replaced with
    overwrite, and the replacement, stopped part-way, resumes."""
    assert __version__ != earlier  # a later build carries its own version
    cat, out = catalog(tmp_path), tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    manifest = Manifest.load(out)
    assert manifest.schema_version == schema.SCHEMA_VERSION
    manifest.versions["generator"] = earlier
    manifest.save()
    with pytest.raises(GenerationError, match="another config or version"):
        generate(config(), out, catalog=cat, root=tmp_path)
    assert Manifest.load(out).versions["generator"] == earlier
    real = executor._record

    def interrupted(*args: Any) -> None:
        real(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        generate(config(overwrite=True), out, catalog=cat, root=tmp_path)
    monkeypatch.undo()
    replaced = Manifest.load(out)
    assert replaced.versions["generator"] == __version__
    assert [u.status for u in replaced.units.values()].count("done") == 1
    generate(config(), out, catalog=cat, root=tmp_path)  # resumes the replacement
    generate(config(), tmp_path / "full", catalog=cat, root=tmp_path)
    same_dataset(tmp_path / "full", out)


def test_the_identity_holds_casadi_only_with_opf_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another CasADi refuses a resume, like another OpenDSS; without OPF labels it is not read."""
    cat = catalog(tmp_path)
    on = GenerationConfig.model_validate({**CONFIG, "opf": {}})
    monkeypatch.setattr(executor, "version", lambda name: "1.0")
    assert executor.versions(on)["casadi"] == "1.0"
    monkeypatch.setattr(executor, "version", lambda name: 1 / 0)  # any read would fail
    assert "casadi" not in executor.versions(config())
    out, jobs = tmp_path / "out", jobs_of(on, cat)
    monkeypatch.setattr(executor, "version", lambda name: "1.0")
    executor._open(on, out, jobs)[0].save()  # generate saves it once its networks load
    assert executor._open(on, out, jobs)[2] is False  # the same versions resume
    monkeypatch.setattr(executor, "version", lambda name: "2.0")
    with pytest.raises(GenerationError, match="another config or version"):
        executor._open(on, out, jobs)


def test_the_first_manifest_written_lists_the_networks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run killed right after the manifest is first written resumes it: it holds its networks."""
    written: list[list[dict[str, Any]]] = []
    real = Manifest.save

    def save(self: Manifest) -> None:
        written.append(list(self.networks))
        real(self)
        raise KeyboardInterrupt  # killed right after

    monkeypatch.setattr(Manifest, "save", save)
    cat, out = catalog(tmp_path), tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        generate(config(), out, catalog=cat, root=tmp_path)
    jobs = jobs_of(config(), cat)
    assert [n["network_id"] for n in written[0]] == [j.network.id for j in jobs]
    assert [n["network_id"] for n in Manifest.load(out).networks] == [j.network.id for j in jobs]
    monkeypatch.undo()
    resumed = generate(config(), out, catalog=cat, root=tmp_path)  # not refused
    assert {u.status for u in resumed.units.values()} == {"done"}


def test_a_slot_serves_one_variant_of_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The units of a variant share its runner; another variant, another run (config hash or
    cache) or the end of ``generate`` drops it."""
    monkeypatch.setattr(executor, "_SLOT", None)
    cfg = config()
    job = jobs_of(cfg, catalog(tmp_path))[0]
    copy_root = tmp_path / "copy"
    catalog(copy_root)
    first = executor._slot(job, 0, cfg, tmp_path, "h")
    assert executor._slot(job, 0, cfg, tmp_path, "h") is first  # the same variant: reused
    for other in ((job, 1, cfg, tmp_path, "h"), (job, 0, cfg, tmp_path, "g"),
                  (job, 0, cfg, copy_root, "h")):  # fmt: skip
        assert executor._slot(*other).variant is not first.variant
    generate(cfg, tmp_path / "out", catalog=catalog(tmp_path), root=tmp_path)
    assert executor._SLOT is None
    assert executor._WORKER is None


def test_each_network_is_prepared_once_for_its_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The perturbation targets travel with the job: no worker compiles the base network again
    to collect them (each variant still compiles its own). Generation runs no diagnosis
    (``catalog/networks`` comes from the loaded network)."""
    from gridfm_datakit_distr.networks import prepare

    def diagnose(*args: Any) -> Any:
        raise AssertionError("generate diagnosed a network")

    monkeypatch.setattr(prepare, "diagnose_network", diagnose)
    calls: list[str] = []

    def counted(name: str) -> Any:
        real = getattr(executor, name)

        def call(network: Network, *args: Any, **kwargs: Any) -> Any:
            calls.append(network.id)
            return real(network, *args, **kwargs)

        return call

    monkeypatch.setattr(executor, "load_network", counted("load_network"))
    generate(config(), tmp_path / "out", catalog=catalog(tmp_path), root=tmp_path)
    assert sorted(calls) == ["t/feeder", "t/reg"]


def test_a_resume_does_not_prepare_a_done_network_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network 0 done, network 1 pending: the resume prepares and sizes the DG of network 1 only,
    reads network 0's row of ``catalog/networks`` back, and ends with the dataset of an
    uninterrupted run."""
    data = copy.deepcopy(CONFIG)
    data["dg"] = {}
    data["variants"]["n_variants"] = 1
    cfg, cat = GenerationConfig.model_validate(data), catalog(tmp_path)
    generate(cfg, tmp_path / "full", catalog=cat, root=tmp_path)
    out = tmp_path / "out"
    generate(cfg, out, catalog=cat, root=tmp_path)
    stopped = Manifest.load(out)
    for u in stopped.units.values():
        if u.network_id == "t/reg":
            stopped.finish(u, "pending")
    prepared: list[str] = []
    real = executor.load_network

    def counted(network: Network, *args: Any, **kwargs: Any) -> Any:
        prepared.append(network.id)
        return real(network, *args, **kwargs)

    monkeypatch.setattr(executor, "load_network", counted)
    manifest = generate(cfg, out, catalog=cat, root=tmp_path)
    assert prepared == ["t/reg"]  # its DG sized from it; the done network's record kept
    assert {u.status for u in manifest.units.values()} == {"done"}
    same_dataset(tmp_path / "full", out)


def test_failed_units_are_recorded_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = executor._unit_tables

    def failing(slot: Any, unit: Any, *args: Any) -> Any:
        if unit.network_id == "t/reg":
            raise RuntimeError("boom")
        return real(slot, unit, *args)

    cat, out = catalog(tmp_path), tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    # t/reg's files are on disk but its units unrecorded: an attempt interrupted before the manifest
    crashed = Manifest.load(out)
    for u in crashed.units.values():
        if u.network_id == "t/reg":
            crashed.finish(u, "pending")
    monkeypatch.setattr(executor, "_unit_tables", failing)
    manifest = generate(config(), out, catalog=cat, root=tmp_path)
    failed = [u for u in manifest.units.values() if u.status == "failed"]
    assert {u.network_id for u in failed} == {"t/reg"}
    assert all("RuntimeError: boom" in (u.message or "") for u in failed)
    # t/reg is network 1: no unit file of any attempt; its states, merged per variant from every
    # chunk by the first run's finalisation, are not one unit's and stay
    left = {p.parent.relative_to(out).as_posix() for p in out.rglob("part-00001-*")}
    assert left <= set(STATE_TABLES)
    assert (out / "README.md").exists()
    with pytest.raises(ValueError, match=r"incomplete.*t/reg"):
        export_posseq(out, tmp_path / "export")
    [result] = export_posseq(out, tmp_path / "export", ["t/feeder"])  # complete: exported
    assert result.statuses == {"converged": 10}


def test_a_network_without_units_is_incomplete(tmp_path: Path) -> None:
    """A run stopped while loading its networks leaves a manifest without their units: the
    export refuses them, and a previous export stays as it was."""
    cat, out = catalog(tmp_path), tmp_path / "out"
    generate(config(), out, catalog=cat, root=tmp_path)
    export_posseq(out, tmp_path / "export")
    before = sorted(p.relative_to(tmp_path) for p in (tmp_path / "export").rglob("*"))
    manifest = Manifest.load(out)
    manifest.units = {k: u for k, u in manifest.units.items() if u.network_id != "t/reg"}
    manifest.save()
    with pytest.raises(ValueError, match=r"incomplete.*t/reg"):
        export_posseq(out, tmp_path / "export")
    assert sorted(p.relative_to(tmp_path) for p in (tmp_path / "export").rglob("*")) == before


def test_a_dataset_of_an_earlier_config_is_exported(tmp_path: Path) -> None:
    """``export-posseq`` reads a manifest that holds keys removed since it was written."""
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/feeder"]
    data["variants"]["n_variants"] = 1
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=catalog(tmp_path), root=tmp_path)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["config"]["labels"] = {"pf": True, "element_currents": True}
    manifest["config"]["normalisation"] = {"loads": {"model": "as_is"}}
    manifest["config"]["settings"]["float_precision"] = "full"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    [result] = export_posseq(out, tmp_path / "export")
    assert result.statuses == {"converged": 5}


def test_a_changed_cached_network_stops_the_generation(tmp_path: Path) -> None:
    """``generate`` re-checks the files that ``fetch`` installed before it writes anything."""
    cat = catalog(tmp_path)
    (tmp_path / "src" / ".fetch.json").write_text("{}")
    # what fetch recorded differs from the file on disk
    (tmp_path / "src" / ".fetch.sha256").write_text(f"{'0' * 64}  feeder/master.dss\n")
    with pytest.raises(ChecksumError, match=r"feeder/master\.dss"):
        generate(config(), tmp_path / "out", catalog=cat, root=tmp_path)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("network_id", ["../decoy", "/abs/decoy", ""])
def test_export_refuses_a_network_id_that_leaves_the_output(
    tmp_path: Path, network_id: str
) -> None:
    """A dataset is outside input: its network ids become folders under ``out``, never outside."""
    manifest = Manifest.create(tmp_path / "dataset", {}, {})
    manifest.networks = [{"network_id": network_id, "network_idx": 0, "representation": None}]
    manifest.save()
    decoy = tmp_path / "decoy" / "raw"
    decoy.mkdir(parents=True)
    with pytest.raises(ValueError, match="unsafe"):
        export_posseq(tmp_path / "dataset", tmp_path / "export")
    assert decoy.exists()


def test_a_configured_power_base_is_the_datasets(tmp_path: Path) -> None:
    """A number for ``networks.s_base_va`` is every network's power base, in
    ``catalog/networks``."""
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/feeder"]
    data["variants"]["n_variants"] = 1
    data["networks"]["s_base_va"] = 2.5e5
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=catalog(tmp_path), root=tmp_path)
    networks = pq.read_table(out / "catalog" / "networks.parquet")
    assert networks.column("s_base_va").to_pylist() == [2.5e5]


def test_a_network_without_a_view_exports_its_errors(tmp_path: Path) -> None:
    """A single-phase network has no three-phase backbone: it generates, and the export records
    the error of every scenario's view."""
    cat = catalog(tmp_path)
    write_circuit(
        tmp_path / "src" / "one",
        {
            "master.dss": "Clear\nNew Circuit.one basekv=12.47 pu=1.0 phases=3 bus1=src\n"
            "New Line.l1 bus1=src.1 bus2=a.1 phases=1 r1=0.3 x1=0.6 r0=0.3 x0=0.6 c1=0 c0=0\n"
            "New Load.ld bus1=a.1 phases=1 kV=7.2 kW=200 kvar=50 model=1\n"
            "Set VoltageBases=[12.47]\nCalcVoltageBases\n"
        },
    )
    cat = Catalog(
        sources=cat.sources,
        networks={"t/one": Network(id="t/one", source="src", master="one/master.dss")},
    )
    out = tmp_path / "out"
    manifest = generate(config(), out, catalog=cat, root=tmp_path)
    assert {u.status for u in manifest.units.values()} == {"done"}
    stale = tmp_path / "export" / "t" / "one" / "raw"
    stale.mkdir(parents=True)  # an earlier export's tables
    [result] = export_posseq(out, tmp_path / "export")
    assert (result.scenarios, result.statuses) == (0, {"error": 10})
    assert not stale.exists()
    status = pq.read_table(tmp_path / "export" / "t" / "one" / "posseq_scenarios.parquet")
    assert all("PosSeqError" in m for m in status.column("view_message").to_pylist())


def test_a_network_draws_the_same_whatever_else_the_dataset_holds(tmp_path: Path) -> None:
    """t/reg alone and after t/feeder: equal tables but for the network bits of ``scenario_id``
    and the part names."""
    both, alone = tmp_path / "both", tmp_path / "alone"
    networks = catalog(tmp_path)
    generate(config(), both, catalog=networks, root=tmp_path)
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/reg"]
    generate(GenerationConfig.model_validate(data), alone, catalog=networks, root=tmp_path)
    mask = (1 << 47) - 1

    def local(table: pa.Table) -> pa.Table:
        drop = [c for c in table.column_names if c in TIMINGS]
        table = table.drop_columns(drop)
        if "scenario_id" in table.column_names:
            sids = table.column("scenario_id").to_pylist()
            ids = pa.array([s & mask for s in sids], pa.int64())
            table = table.set_column(
                table.schema.get_field_index("scenario_id"), "scenario_id", ids
            )
        return table

    parts = sorted(both.rglob("part-00001-*.parquet"))
    checked = {str(p.parent.relative_to(both)) for p in parts}
    assert {"states/states", "states/yprim_state", "scenarios/node_results"} <= checked
    for part in parts:
        rel = part.relative_to(both)
        twin = alone / rel.parent / part.name.replace("part-00001-", "part-00000-")
        assert local(pq.read_table(part)).equals(local(pq.read_table(twin))), rel


def test_the_load_level_scales_each_variant_and_spares_excluded_networks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every load of a variant draws ``L`` times what it draws at ``variant_scale: 1``, one ``L``
    per variant as recorded; a network with catalog ``load_level: false`` draws no ``L``."""
    write_circuit(tmp_path / "src" / "feeder", VARIANT_FEEDER)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    cat = Catalog(sources={"src": source}, networks={
        "t/feeder": Network(id="t/feeder", source="src", master="feeder/master.dss"),
        "t/peak": Network(id="t/peak", source="src", master="feeder/master.dss",
                          load_level=False),
    })  # fmt: skip
    tables = {}
    drawn: dict[str, dict[int, Any]] = {"on": {}, "off": {}}  # the setpoints in float64
    chunk_tables = executor.chunk_tables
    for name, scale in (("on", None), ("off", 1.0)):

        def spy(runner: Any, outcomes: Any, _name: str = name) -> Any:
            for o in outcomes:
                drawn[_name][o.scenario_id] = (o.load_p_w, o.load_q_var)
            return chunk_tables(runner, outcomes)

        monkeypatch.setattr(executor, "chunk_tables", spy)
        data = copy.deepcopy(CONFIG)
        data["variants"]["n_variants"] = 3
        data["scenarios"]["n_scenarios_per_variant"] = 3
        if scale is not None:
            data["loads"] = {"variant_scale": scale}
        out = tmp_path / name
        generate(GenerationConfig.model_validate(data), out, catalog=cat, root=tmp_path)
        names = ("variants/variants", "scenarios/scenario_meta", "scenarios/loads")
        read = {t: pq.read_table(out / t) for t in names}
        drop = TIMINGS
        tables[name] = {t: v.drop_columns([c for c in v.column_names if c in drop])
                        for t, v in read.items()}  # fmt: skip
    levels = {}
    for row in tables["on"]["variants/variants"].to_pylist():
        recorded = json.loads(row["perturbation"]).get("variant_scale")
        if row["network_id"] == "t/peak":
            assert recorded is None
        else:
            levels[row["variant_id"]] = recorded
    assert len(set(levels.values())) == 3  # one per variant, none equal
    for t in ("variants/variants", "scenarios/scenario_meta", "scenarios/loads"):
        on, off = (tables[k][t].to_pylist() for k in ("on", "off"))
        assert len(on) == len(off)
        peak = [r for r in on if r.get("network_id", "t/feeder") == "t/peak"]
        assert peak == [r for r in off if r.get("network_id", "t/feeder") == "t/peak"]
    meta = tables["on"]["scenarios/scenario_meta"].to_pylist()
    variant_of = {r["scenario_id"]: r["variant_id"] for r in meta}
    on, off = (
        tables["on"]["scenarios/loads"].to_pylist(),
        tables["off"]["scenarios/loads"].to_pylist(),
    )
    for a, b in zip(on, off, strict=True):
        assert (a["scenario_id"], a["element_idx"]) == (b["scenario_id"], b["element_idx"])
    seen = set()
    assert drawn["on"].keys() == drawn["off"].keys() == variant_of.keys()
    for sid, (p_on, q_on) in drawn["on"].items():  # the float64 setpoints, before storage
        vid = variant_of[sid]
        level = levels.get(vid, 1.0)
        p_off, q_off = drawn["off"][sid]
        assert p_on == pytest.approx(level * p_off, rel=1e-12)
        assert q_on == pytest.approx(level * q_off, rel=1e-12)
        seen.add(vid)
    assert set(levels) <= seen


def test_storage_and_dg_enter_the_exported_der_columns(tmp_path: Path) -> None:
    """The positive-sequence export reads every ``scenarios/der`` row: storage at its set-point
    in ``x_der_p_mw`` and ``x_der_p_avail_mw``, a DG at its set-point and its capacity; the stored
    tables with storage and DG reproduce the stored voltages (closed loop) and the export keeps
    datakit's power balance."""
    data = copy.deepcopy(CONFIG)
    data["networks"]["include"] = ["t/feeder"]
    data["variants"]["n_variants"] = 1
    data |= {"pv": {"penetration": 1.0}, "storage": {"share": 1.0}, "dg": {}}
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=catalog(tmp_path), root=tmp_path)
    [result] = export_posseq(out, tmp_path / "export")
    raw = result.raw_dir
    tables = {
        kind: pq.read_table(raw / name / "scenario_partition=0")
        for kind, name in datakit.FILES.items()
    }
    assert power_balance(tables["bus"], tables["branch"]).max() < 1e-6  # MW
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    assert len(ids) == 5
    for sc in reader.scenarios(ids):
        assert closed_loop(sc).max_dv_pu <= 1e-6
    der = pq.read_table(out / "scenarios" / "der").to_pylist()
    assert {r["der_type"] for r in der} == {"pv", "bess", "dg"}
    expected: dict[int, list[float]] = {}
    for r in der:
        e = expected.setdefault(r["scenario_id"], [0.0, 0.0])
        e[0] += r["p_w"] / 1e6
        e[1] += r["p_avail_w"] / 1e6
    parts = [
        pq.read_table(p)
        for p in (tmp_path / "export").rglob("*.parquet")
        if p.is_file() and "x_der_p_mw" in pq.read_schema(p).names
    ]
    assert parts
    got: dict[int, list[float]] = {}
    for t in parts:
        for r in t.select(["x_scenario_id", "x_der_p_mw", "x_der_p_avail_mw"]).to_pylist():
            g = got.setdefault(r["x_scenario_id"], [0.0, 0.0])
            g[0] += r["x_der_p_mw"]
            g[1] += r["x_der_p_avail_mw"]
    assert got
    for sid, (p, avail) in got.items():
        assert p == pytest.approx(expected[sid][0], abs=1e-9)
        assert avail == pytest.approx(expected[sid][1], abs=1e-9)


def test_the_peak_memory_is_linux_vmhwm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status = tmp_path / "status"
    status.write_text("VmPeak:\t   9999 kB\nVmHWM:\t    3072 kB\nVmRSS:\t    1024 kB\n")
    monkeypatch.setattr(executor, "Path", lambda _: status)
    assert executor.peak_rss_mib() == 3.0


@pytest.mark.parametrize(
    ("platform", "maxrss", "mib"),
    [("darwin", 3 * 2**20, 3.0), ("linux", 3 * 2**10, 3.0), ("linux", None, None)],
)
def test_the_peak_memory_without_proc_is_ru_maxrss_in_mib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    maxrss: int | None,
    mib: float | None,
) -> None:
    """``ru_maxrss`` is in bytes on macOS, KiB elsewhere; no ``resource`` module gives ``None``."""
    usage = SimpleNamespace(ru_maxrss=maxrss)
    resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: usage) if maxrss else None
    monkeypatch.setattr(executor, "Path", lambda _: tmp_path / "missing")
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "resource", resource)
    assert executor.peak_rss_mib() == mib


def test_the_peak_memory_on_windows_is_the_peak_working_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def memory_info(process: int, counters: Any, cb: int) -> int:
        assert cb == ctypes.sizeof(counters._obj)
        counters._obj.PeakWorkingSetSize = 3 * 2**20
        return 1

    kernel32 = SimpleNamespace(GetCurrentProcess=lambda: 1, K32GetProcessMemoryInfo=memory_info)
    monkeypatch.setattr(executor, "Path", lambda _: tmp_path / "missing")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda _: kernel32, raising=False)
    assert executor.peak_rss_mib() == 3.0


def test_the_executor_imports_without_resource() -> None:
    """Windows has no ``resource`` module."""
    code = "import sys; sys.modules['resource'] = None; import gridfm_datakit_distr.solve.executor"
    subprocess.run([sys.executable, "-c", code], check=True)
