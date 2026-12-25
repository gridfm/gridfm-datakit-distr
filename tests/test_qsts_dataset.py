"""QSTS datasets through ``generate``: keys, temporal columns, path provenance, failure mapping,
trajectory scheduling and consistent publication.

The fixture is a regulated three-phase feeder whose loads follow a one-minute daily shape:
``start_indices=[0, 6], W=1, T=4, C=3`` gives two paths of parts ``3, 1`` (4 parts, 8 outputs),
part ranges ``[0,3) [3,4) [4,7) [7,8)``.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import TIMING_KEYS, Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.solve import executor, qsts_units
from gridfm_datakit_distr.solve.executor import generate, jobs_of, plan_units
from gridfm_datakit_distr.solve.qsts import QstsRunner
from tests.circuits import write_circuit

SHAPE = " ".join(f"{0.4 + 0.05 * (i % 8):.2f}" for i in range(16))
FEEDER = {
    "master.dss": f"""\
Clear
New Circuit.reg basekv=12.47 pu=1.0 phases=3 bus1=src angle=0 MVAsc3=200 MVAsc1=200
New Transformer.ra phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[500 500] xhl=1 %rs=[0.1 0.1]
New RegControl.ca transformer=ra winding=2 vreg=122 band=2 ptratio=60 delay=15
New Line.l1 bus1=r.1 bus2=a.1 phases=1 r1=0.3 x1=0.6 r0=0.6 x0=1.2 c1=0 c0=0
~ length=2 units=km
New Line.l2 bus1=src.2.3 bus2=b.2.3 phases=2 r1=0.3 x1=0.6 r0=0.6 x0=1.2 c1=0 c0=0
~ length=1 units=km
New Loadshape.ls npts=16 sinterval=60 mult=({SHAPE})
New Load.la bus1=a.1 phases=1 kV=7.2 kW=900 kvar=300 model=1 daily=ls
New Load.lb bus1=b.2 phases=1 kV=7.2 kW=300 kvar=100 model=1 daily=ls
New Load.lc bus1=b.3 phases=1 kV=7.2 kW=200 kvar=50 model=1 daily=ls
Set VoltageBases=[12.47]
CalcVoltageBases
""",
}

CONFIG: dict[str, Any] = {
    "dataset_name": "q",
    "networks": {"include": ["t/*"]},
    "variants": {"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0.0},
    "loads": {"provider": "network_loadshapes", "same_timestamp": True},
    "pv": {"penetration": 0.0},
    "scenarios": {
        "mode": "qsts",
        "source_voltage_pu": 1.0,
        "source_unbalance": 0.0,
        "trajectories": {
            "start_indices": [0, 6],
            "warmup_steps": 1,
            "steps": 4,
            "input_step_s": 60,
            "output_step_s": 60,
        },
        "controls": {"mode": "time", "step_s": 10, "adaptive": False},
    },
    "settings": {"seed": 3, "chunk_size": 3, "num_processes": 1, "residual_sample_rate": 1.0},
}
TIMINGS = {"t_solve_s", "t_extract_s"}


def catalog(root: Path) -> Catalog:
    write_circuit(root / "src" / "q", FEEDER)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    return Catalog(
        sources={"src": source},
        networks={"t/q": Network(id="t/q", source="src", master="q/master.dss")},
    )


def config(**settings: Any) -> GenerationConfig:
    data = copy.deepcopy(CONFIG)
    data["settings"].update(settings)
    return GenerationConfig.model_validate(data)


def parquet_files(root: Path) -> dict[str, Path]:
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*.parquet"))}


def same_data(a: Path, b: Path) -> None:
    """Equal Parquet files (timings excepted) and unit statuses."""
    fa, fb = parquet_files(a), parquet_files(b)
    assert sorted(fa) == sorted(fb)
    for rel, path in fa.items():
        ta, tb = pq.read_table(path), pq.read_table(fb[rel])
        drop = [c for c in ta.column_names if c in TIMINGS]
        assert ta.drop_columns(drop).equals(tb.drop_columns(drop)), rel
    ma, mb = Manifest.load(a), Manifest.load(b)
    assert {k: u.status for k, u in ma.units.items()} == {k: u.status for k, u in mb.units.items()}


def meta_of(root: Path) -> list[dict[str, Any]]:
    meta = read_table(root / "scenarios" / "scenario_meta")
    return sorted(meta.to_pylist(), key=lambda r: r["scenario_id"])


def paths_of(root: Path) -> list[dict[str, Any]]:
    paths = read_table(root / "trajectories" / "paths").to_pylist()
    return sorted(paths, key=lambda r: r["trajectory_id"])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("qsts")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


# ----------------------------------------------------------------------------- B01 · planning


def test_units_are_the_trajectory_plans_parts(tmp_path: Path) -> None:
    cfg = config()
    units = plan_units(cfg, jobs_of(cfg, catalog(tmp_path)))
    assert [(u.chunk, u.first, u.stop) for u in units] == [(0, 0, 3), (1, 3, 4), (2, 4, 7),
                                                           (3, 7, 8)]  # fmt: skip


# ------------------------------------------------------------------- B02-B03 · rows and schema


def test_a_complete_qsts_dataset(dataset: Path) -> None:
    manifest = Manifest.load(dataset)
    assert manifest.schema_version == schema.SCHEMA_VERSION == "2.5.0"
    assert {u.status for u in manifest.units.values()} == {"done"}
    meta = meta_of(dataset)
    assert [r["scenario_id"] for r in meta] == [scenario_id(0, 0, s) for s in range(8)]
    for r in meta:
        s = r["scenario_id"] & ((1 << 31) - 1)
        path, j = divmod(s, 4)
        assert (r["trajectory_id"], r["step_idx"]) == (path, j)
        assert r["elapsed_s"] == (j + 1) * 60
        assert r["duration_s"] == 60
        assert r["profile_time_s"] == ([0, 6][path] + 1 + j + 1) * 60  # (i + 1) * d
        assert r["transition_status"] == "ok"
        assert r["origin"] == "qsts"
        assert r["pf_status"] == "converged"
        assert r["energy_source_j"] > r["energy_losses_j"] > 0  # the feeder imports
    # one part per unit, keyed by the plan's chunks; a paths row in each path's first chunk
    names = sorted(p.name for p in (dataset / "scenarios" / "scenario_meta").glob("*.parquet"))
    assert names == [f"part-00000-0000-{c:05d}.parquet" for c in range(4)]
    paths_parts = sorted(p.name for p in (dataset / "trajectories" / "paths").glob("*"))
    assert paths_parts == ["part-00000-0000-00000.parquet", "part-00000-0000-00002.parquet"]
    loads = read_table(dataset / "scenarios" / "loads")
    assert loads.num_rows == 8 * 3
    nodes = read_table(dataset / "scenarios" / "node_results")
    assert len(pc.unique(nodes["scenario_id"])) == 8
    # every state referenced is stored once, consolidated
    states = read_table(dataset / "states" / "states")
    assert {r["state_id"] for r in meta} <= set(states["state_id"].to_pylist())
    assert len(pc.unique(states["state_id"])) == states.num_rows
    assert not list((dataset / "states" / "states").glob("part-*-*-*.parquet"))


def test_path_provenance(dataset: Path) -> None:
    paths = paths_of(dataset)
    assert [p["trajectory_id"] for p in paths] == [0, 1]
    for p, start in zip(paths, (0, 6), strict=True):
        assert p["variant_id"] == "t/q/v0000"
        assert p["start_index"] == start
        assert (p["warmup_steps"], p["steps"]) == (1, 4)
        assert (p["input_step_s"], p["output_step_s"], p["control_step_s"]) == (60, 60, 10)
        assert p["calendar_origin"] is None
        assert len(p["source_digest"]) == len(p["mapping_digest"]) == 64
        assert p["init_method"] == "compiled_state"
        assert (p["n_converged"], p["n_failed"], p["n_unreachable"]) == (4, 0, 0)
        assert p["first_failed_step"] is None
        assert p["failure_reason"] is None
    assert paths[0]["source_digest"] != paths[1]["source_digest"]  # other rows consumed
    assert paths[0]["mapping_digest"] == paths[1]["mapping_digest"]
    assert paths[0]["seed_fingerprint"] != paths[1]["seed_fingerprint"]
    meta = meta_of(dataset)
    assert [r["seed"] for r in meta] == [paths[s // 4]["seed_fingerprint"] for s in range(8)]


def test_events_explain_every_reported_tap(dataset: Path) -> None:
    """D04: one ``trajectories/events`` part per trajectory, beside its paths row; replaying a
    path's events from the compiled tap gives the tap of every output's reached state."""
    parts = sorted(p.name for p in (dataset / "trajectories" / "events").glob("*"))
    assert parts == ["part-00000-0000-00000.parquet", "part-00000-0000-00002.parquet"]
    events = read_table(dataset / "trajectories" / "events")
    assert events.schema.equals(schema.TRAJECTORY_EVENTS, check_metadata=False)
    assert events.num_rows > 0  # the fixture's regulator moves
    assert set(events["device"].to_pylist()) == {"Transformer.ra"}
    assert set(events["reason"].to_pylist()) == {"RegControl.ca"}
    taps = {r["state_id"]: json.loads(r["taps"])["ra"][1]
            for r in read_table(dataset / "states" / "states").to_pylist()}  # fmt: skip
    for p in paths_of(dataset):
        mine = [e for e in events.to_pylist() if e["trajectory_id"] == p["trajectory_id"]]
        assert all(e["winding"] == 2 for e in mine)
        for row in (r for r in meta_of(dataset) if r["trajectory_id"] == p["trajectory_id"]):
            at = p["warmup_steps"] * p["input_step_s"] + row["elapsed_s"]  # the engine time
            replayed = [e["after"] for e in mine if e["engine_time_s"] <= at]
            assert taps[row["state_id"]] == (replayed[-1] if replayed else 1.0)


def test_a_missing_events_part_is_an_incomplete_publication(dataset: Path, tmp_path: Path) -> None:
    copy_ = tmp_path / "copy"
    shutil.copytree(dataset, copy_)
    (copy_ / "trajectories" / "events" / "part-00000-0000-00002.parquet").unlink()
    with pytest.raises(ValueError, match="incomplete publication of trajectories/events"):
        DatasetReader(copy_)


def test_each_trajectory_records_its_timings(dataset: Path) -> None:
    """D06: every part of a trajectory carries the trajectory's timings in the manifest; the live
    ticks are all ``(W + T) * d / h`` fixed ticks; the variant's contexts compile once per worker
    (with its first trajectory)."""
    units = sorted(Manifest.load(dataset).units.values(), key=lambda u: u.key)
    paths = [[u for u in units if u.first // 4 == r] for r in (0, 1)]
    for parts in paths:
        timings = parts[0].timings
        assert timings is not None
        assert set(timings) == set(TIMING_KEYS)
        assert all(u.timings == timings for u in parts)
        assert timings["live_solves"] == (1 + 4) * 60 // 10
        assert timings["live_solve_s"] > 0
        assert timings["label_solve_s"] > 0
        assert timings["write_s"] > 0
    first, second = paths[0][0].timings, paths[1][0].timings
    assert first is not None
    assert second is not None
    assert first["compile_s"] > 0
    assert second["compile_s"] == second["profile_load_s"] == 0.0


def test_the_reader_opens_a_complete_qsts_dataset(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    assert reader.meta.num_rows == 8


def test_the_droop_check_refuses_a_qsts_dataset(dataset: Path) -> None:
    """The stored config validates again, and the snapshot droop check names why it does not
    apply: a QSTS output's PV setpoints depend on timers and ramps no table stores."""
    from gridfm_datakit_distr.validate.closed_loop import droop_check

    reader = DatasetReader(dataset)
    GenerationConfig.model_validate_json(json.dumps(reader.manifest.config))
    sc = next(reader.scenarios([meta_of(dataset)[0]["scenario_id"]]))
    with pytest.raises(ValueError, match="QSTS"):
        droop_check(reader, sc)


# ------------------------------------------------------------------------- failure handling


def _diverge(monkeypatch: pytest.MonkeyPatch, at: dict[int, int]) -> None:
    """The live solve of path ``r`` fails at the interval holding engine time ``at[r]`` (s)."""
    real_iter, real_run = QstsRunner.iter_path, QstsRunner._run_interval
    current: dict[str, int] = {}

    def iter_path(self: QstsRunner, path: int, log: Any) -> Any:
        current["r"] = path
        return real_iter(self, path, log)

    def run_interval(self: QstsRunner, t0: int, ticks: int, h: int, *args: Any) -> int | None:
        bad = at.get(current.get("r", -1))
        if bad is not None and t0 < bad <= t0 + ticks * h:
            return bad
        return real_run(self, t0, ticks, h, *args)

    monkeypatch.setattr(QstsRunner, "iter_path", iter_path)
    monkeypatch.setattr(QstsRunner, "_run_interval", run_interval)


def test_warmup_failure_and_live_divergence_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 0 fails in its warm-up: all its outputs are unreachable (no labelled row). Path 1
    diverges at its second output: the first keeps its label, the second its inputs and true
    status, the rest are unreachable. Every planned output keeps its key and times."""
    # path 0 in its warm-up interval (0, 60]; path 1 at (W + 1 + 1) * d = 180 s
    _diverge(monkeypatch, {0: 60, 1: 180})
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    assert {u.status for u in Manifest.load(out).units.values()} == {"done"}
    meta = meta_of(out)
    assert len(meta) == 8
    p0, p1 = meta[:4], meta[4:]
    for j, r in enumerate(p0):
        assert (r["trajectory_id"], r["step_idx"], r["elapsed_s"]) == (0, j, (j + 1) * 60)
        assert r["transition_status"] == "unreachable"
        assert r["pf_status"] == "error"
        assert r["source_v_pu"] is None
        assert r["state_id"] is None
        assert r["energy_source_j"] is None
    assert [r["transition_status"] for r in p1] == ["ok", "diverged", "unreachable", "unreachable"]
    assert [r["energy_losses_j"] is None for r in p1] == [False, True, True, True]
    assert [r["pf_status"] for r in p1] == ["converged", "not_converged", "error", "error"]
    assert [r["source_v_pu"] is None for r in p1] == [False, False, True, True]
    assert p1[1]["state_id"] is None
    loads = read_table(out / "scenarios" / "loads")
    with_rows = set(pc.unique(loads["scenario_id"]).to_pylist())
    assert with_rows == {p1[0]["scenario_id"], p1[1]["scenario_id"]}  # zero unit rows otherwise
    nodes = read_table(out / "scenarios" / "node_results")
    assert set(pc.unique(nodes["scenario_id"]).to_pylist()) == {p1[0]["scenario_id"]}
    paths = paths_of(out)
    assert (paths[0]["n_converged"], paths[0]["n_failed"], paths[0]["n_unreachable"]) == (0, 0, 4)
    assert paths[0]["first_failed_step"] == 0
    assert "warm-up" in paths[0]["failure_reason"]
    assert (paths[1]["n_converged"], paths[1]["n_failed"], paths[1]["n_unreachable"]) == (1, 1, 2)
    assert paths[1]["first_failed_step"] == 1
    assert "diverged" in paths[1]["failure_reason"]
    # path 0's parts with no labelled row still read back
    assert DatasetReader(out).meta.num_rows == 8


# ---------------------------------------------------------------- B04-B05 · scheduling, publish


def test_single_and_multi_worker_runs_agree(dataset: Path, tmp_path: Path) -> None:
    """Two spawned workers run one trajectory each (fewer variants than processes), both writing
    the shared variant tables: the same files as one process."""
    out = tmp_path / "out"
    generate(config(num_processes=2), out, catalog=catalog(tmp_path), root=tmp_path)
    same_data(dataset, out)


def test_a_failed_trajectory_leaves_no_files_and_keeps_the_variant_tables(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 0 (the one with chunk 0) fails after path 1 published: its parts are all failed
    together, none of its files (staged or published) remain, and the variant's tables, which
    path 1 needs, stay. A resume reruns path 0 only and gives the complete dataset."""
    real = qsts_units.write_trajectory

    def failing(runner: Any, variant: Any, units: Any, out: Path, opf: Any = None) -> None:
        if units[0].chunk == 0:
            raise RuntimeError("boom")
        real(runner, variant, units, out, opf)

    out = tmp_path / "out"
    # path 1 first, so that path 0 fails after the variant tables were published
    monkeypatch.setattr(executor, "todo_groups", lambda c, m: _reversed(c, m))
    monkeypatch.setattr(qsts_units, "write_trajectory", failing)
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    units = Manifest.load(out).units
    assert [units[k].status for k in sorted(units)] == ["failed", "failed", "done", "done"]
    assert "boom" in (units["00000-0000-00000"].message or "")
    assert (out / "variants" / "variants" / "part-00000-0000.parquet").exists()
    names = {p.name for p in (out / "scenarios" / "scenario_meta").iterdir()}
    assert names == {"part-00000-0000-00002.parquet", "part-00000-0000-00003.parquet"}
    assert not [p for p in out.rglob(".*") if p.is_file() and p.name != ".manifest_units.jsonl"]
    assert DatasetReader(out).meta.num_rows == 4  # a failure is recorded, not incomplete
    monkeypatch.undo()
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    same_data(dataset, out)


def _reversed(cfg: GenerationConfig, manifest: Manifest) -> list[list[Any]]:
    from gridfm_datakit_distr.solve.qsts_schedule import todo_groups

    return list(reversed(todo_groups(cfg, manifest)))


def test_a_crash_between_publication_and_record_is_refused_then_resumed(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first trajectory's parts are published, then the run dies before the manifest records
    them: the reader refuses the dataset (parts not recorded done, units pending); a stray staged
    file is cleaned on resume, which regenerates the whole path and equals a fresh run."""

    def interrupted(*args: Any) -> None:
        raise KeyboardInterrupt

    out = tmp_path / "out"
    monkeypatch.setattr(executor, "_record_group", interrupted)
    with pytest.raises(KeyboardInterrupt):
        generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    monkeypatch.undo()
    assert (out / "scenarios" / "scenario_meta" / "part-00000-0000-00000.parquet").exists()
    with pytest.raises(ValueError, match="incomplete publication"):
        DatasetReader(out)
    stray = out / "opf" / "opf_meta" / ".part-00000-0000-00000.parquet.1.abcdef01.staged"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"x")
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    assert not stray.exists()
    stray.parent.rmdir()
    stray.parent.parent.rmdir()
    same_data(dataset, out)
    DatasetReader(out)


def test_a_torn_trajectory_record_leaves_every_part_pending(dataset: Path, tmp_path: Path) -> None:
    """finish_many writes one journal line: torn, none of the path's units is recorded."""
    out = tmp_path / "d"
    shutil.copytree(dataset, out)
    manifest = Manifest.load(out)
    for unit in manifest.units.values():
        unit.status = "pending"
    manifest.save()
    units = [manifest.units[k] for k in sorted(manifest.units)]
    manifest.finish_many(units[:2], "done")
    journal = out / ".manifest_units.jsonl"
    line = journal.read_text(encoding="utf-8")
    assert line.count("\n") == 1
    assert json.loads(line)[1]["chunk"] == 1
    journal.write_text(line[: len(line) // 2], encoding="utf-8")  # a crash mid-line
    assert {u.status for u in Manifest.load(out).units.values()} == {"pending"}
    journal.write_text(line, encoding="utf-8")
    loaded = Manifest.load(out).units
    assert [loaded[k].status for k in sorted(loaded)] == ["done", "done", "pending", "pending"]


def test_a_repeated_state_with_other_contents_is_refused(dataset: Path, tmp_path: Path) -> None:
    """Consolidation keeps a state's first rows and discards a duplicate only once verified."""
    from gridfm_datakit_distr.io.writer import DatasetWriter

    out = tmp_path / "d"
    shutil.copytree(dataset, out)
    merged = out / "states" / "states" / "part-00000-0000.parquet"
    rows = pq.read_table(merged)
    pq.write_table(rows, merged.with_name("part-00000-0000-00001.parquet"))
    DatasetWriter(out).consolidate_states()  # an equal duplicate is discarded
    assert pq.read_table(merged).equals(rows)
    changed = rows.set_column(2, "taps", pa.array(["{}"] * rows.num_rows, pa.string()))
    pq.write_table(changed, merged.with_name("part-00000-0000-00001.parquet"))
    with pytest.raises(ValueError, match="differs"):
        DatasetWriter(out).consolidate_states()


# ------------------------------------------------------------------- schema 2.x compatibility


def test_snapshot_rows_have_null_temporal_columns_and_a_2_4_dataset_backfills_them(
    tmp_path: Path,
) -> None:
    """A snapshot dataset writes the temporal columns null; one of schema 2.4.0 (without them)
    reads them back as nulls."""
    from tests.test_executor import catalog as snapshot_catalog
    from tests.test_executor import config as snapshot_config

    out = tmp_path / "snap"
    generate(snapshot_config(), out, catalog=snapshot_catalog(tmp_path), root=tmp_path)
    meta = read_table(out / "scenarios" / "scenario_meta")
    for name in schema.TEMPORAL_COLUMNS:
        assert meta[name].null_count == meta.num_rows
    assert not (out / "trajectories").exists()
    for part in (out / "scenarios" / "scenario_meta").glob("*.parquet"):
        pq.write_table(pq.read_table(part).drop_columns(list(schema.TEMPORAL_COLUMNS)), part)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.4.0"
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    reader = DatasetReader(out)
    ids = reader.meta["scenario_id"].to_pylist()
    rows = reader.rows("scenarios/scenario_meta", ids)
    assert rows.column_names == schema.SCENARIO_META.names
    for name in schema.TEMPORAL_COLUMNS:
        assert rows[name].null_count == len(ids)
    assert np.all(np.asarray(rows["scenario_id"].to_pylist()) == np.asarray(ids))


def test_a_thinned_dataset_reports_every_second_instant(dataset: Path, tmp_path: Path) -> None:
    """``output_step_s = 2 d``: half the outputs, each at the instant of every second output of
    the unthinned dataset, with the same voltages, a two-row duration and the energies of both
    rows."""
    data = copy.deepcopy(CONFIG)
    data["scenarios"]["trajectories"].update(steps=2, output_step_s=120)
    out = tmp_path / "thin"
    generate(GenerationConfig.model_validate(data), out, catalog=catalog(tmp_path), root=tmp_path)
    fine, thin = meta_of(dataset), meta_of(out)
    assert len(thin) == 4
    fine_nodes = read_table(dataset / "scenarios" / "node_results")
    thin_nodes = read_table(out / "scenarios" / "node_results")
    for r in thin:
        path, j = r["trajectory_id"], r["step_idx"]
        f = fine[path * 4 + 2 * j + 1]
        pair = fine[path * 4 + 2 * j : path * 4 + 2 * j + 2]
        assert (r["elapsed_s"], r["duration_s"]) == ((j + 1) * 120, 120)
        assert (r["profile_time_s"], r["elapsed_s"]) == (f["profile_time_s"], f["elapsed_s"])
        assert r["state_id"] == f["state_id"]
        for col in ("energy_source_j", "energy_losses_j"):
            assert r[col] == pytest.approx(pair[0][col] + pair[1][col], rel=1e-12)
        mine = thin_nodes.filter(pc.equal(thin_nodes["scenario_id"], r["scenario_id"]))
        theirs = fine_nodes.filter(pc.equal(fine_nodes["scenario_id"], f["scenario_id"]))
        assert mine.drop_columns(["scenario_id"]).equals(theirs.drop_columns(["scenario_id"]))
    (paths,) = {(p["input_step_s"], p["output_step_s"]) for p in paths_of(out)}
    assert paths == (60, 120)


def test_the_card_and_croissant_describe_trajectories(dataset: Path) -> None:
    """The card's and Croissant's known limitations describe a QSTS dataset's chronology, not
    independent snapshots."""
    from gridfm_datakit_distr.io.croissant import croissant

    limitations = croissant(dataset)["rai:dataLimitations"]
    card = (dataset / "README.md").read_text(encoding="utf-8")
    assert not any("independent snapshot" in x for x in limitations)
    assert "independent snapshot" not in card
    (chronology,) = [x for x in limitations if "chronological" in x]
    assert f"- {chronology}" in card


def test_croissant_declares_the_trajectory_and_plan_tables(dataset: Path, tmp_path: Path) -> None:
    """Croissant describes the optional QSTS tables a dataset holds: trajectories, and planned
    windows once written, each with the columns its files store."""
    from gridfm_datakit_distr.io.croissant import croissant
    from gridfm_datakit_distr.io.windows import write_window_parts

    out = tmp_path / "d"
    shutil.copytree(dataset, out)
    names = {r["name"] for r in croissant(out)["recordSet"]}
    assert set(schema.TRAJECTORY_TABLES) <= names
    assert names.isdisjoint(schema.WINDOW_TABLES)  # none written yet
    write_window_parts(out, 0, 0, 0, "run", {})  # an empty part of every plans table
    doc = croissant(out)
    sets = {r["name"]: r for r in doc["recordSet"]}
    files = {d["@id"]: d for d in doc["distribution"]}
    for name, expected in {**schema.TRAJECTORY_TABLES, **schema.WINDOW_TABLES}.items():
        assert [f["name"] for f in sets[name]["field"]] == expected.names, name
        assert files[f"{name}-files"]["includes"] == f"{name}/*.parquet"


def test_calendar_origin_is_recorded_only_when_supplied() -> None:
    """D01: ``trajectories/paths.calendar_origin`` is the supplied date, else null."""
    from types import SimpleNamespace

    from gridfm_datakit_distr.solve.qsts import PathLog

    for origin in (None, "2019-07-01"):
        data = copy.deepcopy(CONFIG)
        data["scenarios"]["trajectories"]["calendar_origin"] = origin
        cfg = GenerationConfig.model_validate(data)
        runner = SimpleNamespace(
            plan=cfg.scenarios.plan(3), scenarios=cfg.scenarios, network_id="t/q",  # type: ignore[union-attr]
            variant_id="t/q/v0000", seed=3, net=1, k=0, mapping_digest=lambda: "0" * 64,
        )  # fmt: skip
        row = qsts_units.path_table(runner, 0, PathLog(), qsts_units.PathCounts())  # type: ignore[arg-type]
        assert row.column("calendar_origin").to_pylist() == [origin]
