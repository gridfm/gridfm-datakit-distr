"""QSTS datasets with the PV inverters' local behaviour: stored rows, chunk invariance and resume
(B13 E02, E04).

A single-phase lateral whose customer follows a half-hourly shape around noon (rows 19 to 26:
10:00 to 13:30 solar time) and carries a 600 kWp PV unit with trip (1.05 pu for 600 s, return band
0.95-1.03 pu for 900 s, 1,200 s ramp) and a synthetic volt-var curve; 300 s ticks. Two paths of
four outputs, parts of two: path 1 trips at 4,200 s, returns at 5,100 s and ramps until 6,000 s,
across its part boundary at 5,400 s, then trips again at 6,600 s and stays out across its last
output.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import write_circuit
from tests.test_qsts_dataset import TIMINGS, meta_of, same_data
from tests.test_qsts_resume import _interrupt_path

MULT = ["0.5"] * 48
MULT[18:30] = ["0.1", "0.1", "0.1", "0.9", "0.9", "0.1", "0.1", "0.9", "0.1", "0.9", "0.9", "0.1"]
FEEDER = f"""\
Clear
New Circuit.pv basekv=12.47 pu=1.0 phases=3 bus1=src MVAsc3=200 MVAsc1=200
New Transformer.ra phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[2000 2000] xhl=2 %rs=[0.25 0.25]
New Line.l1 bus1=r.1 bus2=a.1 phases=1 r1=8 x1=2 r0=8 x0=2 c1=0 c0=0 length=1 units=km
New Loadshape.ls npts=48 sinterval=1800 mult=({" ".join(MULT)})
New Load.la bus1=a.1 phases=1 kV=7.2 kW=1000 kvar=200 model=1 daily=ls
Set VoltageBases=[12.47]
CalcVoltageBases
"""
CONFIG: dict[str, Any] = {
    "dataset_name": "inv",
    "networks": {"include": ["t/*"]},
    "variants": {"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0.0},
    "loads": {"provider": "network_loadshapes", "same_timestamp": True},
    "pv": {
        "penetration": 1.0, "kwp": 600.0, "latitude": 40.0,
        "trip": {"ov_pu": 1.05, "uv_pu": 0.80},
        "reactive": {"mode": "volt_var", "v1_pu": 0.96, "v2_pu": 0.99, "v3_pu": 1.01,
                     "v4_pu": 1.04},
    },
    "scenarios": {
        "mode": "qsts", "source_voltage_pu": 1.0, "source_unbalance": 0.0,
        "solar_day_of_year": 172,
        "trajectories": {"start_indices": [19, 21], "warmup_steps": 1, "steps": 4,
                         "input_step_s": 1800, "output_step_s": 1800},
        "controls": {"mode": "time", "step_s": 300, "adaptive": False},
        "inverter": {"ov_delay_s": 600, "uv_delay_s": 600, "reconnect_v_min_pu": 0.95,
                     "reconnect_v_max_pu": 1.03, "reconnect_delay_s": 900, "ramp_s": 1200},
    },
    "settings": {"seed": 3, "chunk_size": 2, "num_processes": 1, "residual_sample_rate": 1.0},
}  # fmt: skip


def catalog(root: Path) -> Catalog:
    write_circuit(root / "src" / "q", {"master.dss": FEEDER})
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


def run(out: Path, root: Path, **settings: Any) -> None:
    generate(config(**settings), out, catalog=catalog(root), root=root)


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("inverter")
    run(root / "out", root)
    return root / "out"


def test_inverter_transitions_and_tripped_units_are_stored(clean: Path) -> None:
    """Status changes are ``trajectories/events`` rows of the PV generator (codes 0 tripped,
    1 reconnecting, 2 connected); a unit out at an output has zero set-points, its available
    power and its flag; every label verified."""
    events = sorted(read_table(clean / "trajectories" / "events").to_pylist(),
                    key=lambda e: (e["trajectory_id"], e["engine_time_s"]))  # fmt: skip
    path1 = [(e["engine_time_s"], e["before"], e["after"], e["reason"])
             for e in events if e["trajectory_id"] == 1]  # fmt: skip
    assert path1 == [(4200, 2.0, 0.0, "trip_ov"), (5100, 0.0, 1.0, "reconnect"),
                     (6000, 1.0, 2.0, "ramp_done"), (6600, 2.0, 0.0, "trip_ov")]  # fmt: skip
    assert {e["device"] for e in events} == {"Generator.pv_la"}
    assert {e["winding"] for e in events} == {None}
    meta = meta_of(clean)
    assert {r["pf_status"] for r in meta} == {"converged"}
    assert [r["n_pv_tripped"] for r in meta] == [0, 0, 0, 0, 0, 0, 1, 1]
    der = {r["scenario_id"]: r for r in read_table(clean / "scenarios" / "der").to_pylist()}
    for r in meta:
        row = der[r["scenario_id"]]
        assert row["tripped"] == bool(r["n_pv_tripped"])
        assert row["p_avail_w"] > 0
        if row["tripped"]:
            assert (row["p_w"], row["q_var"]) == (0.0, 0.0)
    DatasetReader(clean).scenarios([r["scenario_id"] for r in meta])


@pytest.mark.parametrize(("path", "after"), [(1, 2), (0, 3)], ids=["at-the-ramp", "last-part"])
def test_an_interrupted_path_resumes_to_the_same_inverter_history(
    clean: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: int, after: int
) -> None:
    """Interrupted at the start of a later part (path 1 mid-ramp, path 0 in its last part), the
    path is rerun from its warm-up: its trips, returns, ramps and every stored row equal the clean
    run's."""
    out = tmp_path / "out"
    _interrupt_path(monkeypatch, path, after)
    with pytest.raises(KeyboardInterrupt):
        run(out, tmp_path)
    monkeypatch.undo()
    run(out, tmp_path)
    same_data(clean, out)


@pytest.mark.parametrize(("chunk_size", "workers"), [(1, 1), (4, 2)])
def test_the_inverter_history_ignores_chunks_and_workers(
    clean: Path, tmp_path: Path, chunk_size: int, workers: int
) -> None:
    out = tmp_path / "out"
    run(out, tmp_path, chunk_size=chunk_size, num_processes=workers)
    for table in ("scenarios/scenario_meta", "scenarios/der", "scenarios/node_results",
                  "trajectories/events", "trajectories/paths"):  # fmt: skip
        a, b = read_table(clean / table), read_table(out / table)
        keys = [c for c in ("scenario_id", "trajectory_id", "engine_time_s", "order_in_tick",
                            "element_idx", "node_idx") if c in a.column_names]  # fmt: skip
        drop = [c for c in a.column_names if c in TIMINGS]
        a, b = (t.drop_columns(drop).sort_by([(k, "ascending") for k in keys]) for t in (a, b))
        assert a.equals(b), table
    assert pc.sum(read_table(out / "scenarios" / "scenario_meta")["n_pv_tripped"]).as_py() == 2
