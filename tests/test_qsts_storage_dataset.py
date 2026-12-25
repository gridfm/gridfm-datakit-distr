"""QSTS datasets with storage units: the stored energy ledger, resume, chunk and worker invariance,
merge (B13 F01-F03, R08).

A single-phase lateral whose customer follows a 15-minute shape carries a 5 kWp PV unit and a
2 kW, 2.2 kVA, 10 kWh storage unit (efficiencies 0.9). Two paths of two warm-up rows and four
outputs, parts of two, 300 s ticks, a script that saturates: path 0 starts at 9 kWh, reaches
10 kWh in its first output (the charge is clipped there) and moves on; path 1 starts at 5 kWh.
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.card import known_limitations
from gridfm_datakit_distr.io.croissant import croissant
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.scenarios.storage import (
    J_PER_KWH,
    float64_tolerance_j,
    verify_energy_ledger,
)
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import write_circuit
from tests.test_qsts_dataset import TIMINGS, meta_of, same_data
from tests.test_qsts_merge import same_as_fresh
from tests.test_qsts_resume import _interrupt_path

KWH = J_PER_KWH
MULT = " ".join(["0.4", "0.6", "0.8", "0.5"] * 24)
FEEDER = f"""\
Clear
New Circuit.s basekv=12.47 pu=1.0 phases=3 bus1=src MVAsc3=200 MVAsc1=200
New Transformer.ra phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[2000 2000] xhl=2 %rs=[0.25 0.25]
New Line.l1 bus1=r.1 bus2=a.1 phases=1 r1=1 x1=0.5 r0=1 x0=0.5 c1=0 c0=0 length=1 units=km
New Loadshape.ls npts=96 sinterval=900 mult=({MULT})
New Load.la bus1=a.1 phases=1 kV=7.2 kW=10 kvar=2 model=1 daily=ls
Set VoltageBases=[12.47]
CalcVoltageBases
"""
SCHEDULE = [-1.0, -1.0, -1.0, 0.9, -1.0, 0.45]  # two warm-up rows, then one per output
CONFIG: dict[str, Any] = {
    "dataset_name": "bess",
    "networks": {"include": ["t/q"]},
    "variants": {"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0.0},
    "loads": {"provider": "network_loadshapes", "same_timestamp": True},
    "pv": {"penetration": 1.0, "kwp": 5.0, "latitude": 40.0},
    "storage": {"share": 1.0, "kw": 2.0, "inverter_kva_per_kw": 1.1},
    "scenarios": {
        "mode": "qsts", "source_voltage_pu": 1.0, "source_unbalance": 0.0,
        "solar_day_of_year": 172,
        "trajectories": {"start_indices": [40, 44], "warmup_steps": 2, "steps": 4,
                         "input_step_s": 900, "output_step_s": 900},
        "controls": {"mode": "time", "step_s": 300, "adaptive": False},
        "storage": {"energy_kwh_per_kw": 5.0, "eta_charge": 0.9, "eta_discharge": 0.9,
                    "initial_soc": [0.9, 0.5], "policy": "scripted", "schedule": SCHEDULE},
    },
    "settings": {"seed": 3, "chunk_size": 2, "num_processes": 1, "residual_sample_rate": 1.0},
}  # fmt: skip


def catalog(root: Path, names: tuple[str, ...] = ("q",)) -> Catalog:
    for name in names:
        write_circuit(root / "src" / name, {"master.dss": FEEDER})
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    return Catalog(
        sources={"src": source},
        networks={
            f"t/{n}": Network(id=f"t/{n}", source="src", master=f"{n}/master.dss") for n in names
        },
    )


def config(*, include: tuple[str, ...] = ("t/q",), **settings: Any) -> GenerationConfig:
    data = copy.deepcopy(CONFIG)
    data["settings"].update(settings)
    data["networks"]["include"] = list(include)
    return GenerationConfig.model_validate(data)


def run(out: Path, root: Path, **settings: Any) -> None:
    generate(config(**settings), out, catalog=catalog(root), root=root)


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("storage")
    run(root / "out", root)
    return root / "out"


def storage_rows(root: Path) -> list[dict[str, Any]]:
    rows = read_table(root / "trajectories" / "storage").to_pylist()
    order = lambda r: (r["trajectory_id"], -1 if r["step_idx"] is None else r["step_idx"])  # noqa: E731
    return sorted(rows, key=order)


def test_the_stored_ledger(clean: Path) -> None:
    """One row per unit for the warm-up and each output; path 0 fills at 10 kWh in its first
    output (charge clipped, ``energy_max``), every interval continues the previous one, and the
    independent ledger rebuilds each path from its configured initial energy."""
    table = read_table(clean / "trajectories" / "storage")
    assert table.schema.equals(schema.TRAJECTORY_STORAGE, check_metadata=False)
    rows = storage_rows(clean)
    assert [(r["trajectory_id"], r["step_idx"]) for r in rows] == [
        (0, None), (0, 0), (0, 1), (0, 2), (0, 3), (1, None), (1, 0), (1, 1), (1, 2), (1, 3)
    ]  # fmt: skip
    path0 = [r["e_after_j"] / KWH for r in rows[:5]]
    assert path0 == pytest.approx([9.9, 10.0, 9.5, 9.95, 9.7], rel=1e-12)
    assert rows[1]["limit_reason"] == "energy_max"
    assert rows[1]["n_limited_ticks"] == 3
    assert {r["limit_reason"] for r in rows if r is not rows[1]} == {None}
    path1 = [r["e_after_j"] / KWH for r in rows[5:]]
    assert path1 == pytest.approx([5.9, 6.35, 5.85, 6.3, 6.05], rel=1e-12)
    for r, initial in ((0, 9.0), (1, 5.0)):
        chain = [x for x in rows if x["trajectory_id"] == r]
        assert chain[0]["e_before_j"] == pytest.approx(initial * KWH, rel=1e-15)
        assert all(a["e_after_j"] == b["e_before_j"] for a, b in itertools.pairwise(chain))
        tol = float64_tolerance_j(len(chain) * 3, 10 * KWH, 0.9, 0.9)
        check = verify_energy_ledger(
            chain[0]["e_before_j"], [x["e_charge_j"] for x in chain],
            [x["e_discharge_j"] for x in chain], [x["e_after_j"] for x in chain],
            eta_c=0.9, eta_d=0.9, tol_j=tol,
        )  # fmt: skip
        assert check.ok, check


def test_the_delivered_power_is_the_stored_unit_output(clean: Path) -> None:
    """``scenarios/der`` holds each storage unit's delivered power at the observed tick (float32
    of the ledger's float64), at q = 0; every PF label converged and reads back."""
    meta = meta_of(clean)
    assert {r["pf_status"] for r in meta} == {"converged"}
    der = read_table(clean / "scenarios" / "der").to_pylist()
    by_sid = {r["scenario_id"]: r for r in der if r["der_type"] == "bess"}
    ledger = {(r["trajectory_id"], r["step_idx"]): r for r in storage_rows(clean)}
    for m in meta:
        row = by_sid[m["scenario_id"]]
        stored = ledger[(m["trajectory_id"], m["step_idx"])]
        assert row["p_w"] == pytest.approx(stored["p_w"], rel=2.0**-24, abs=1e-6)
        assert row["q_var"] == 0.0
        assert row["element_idx"] == stored["element_idx"]
        assert row["s_rated_va"] == pytest.approx(2200.0)
    DatasetReader(clean).scenarios([m["scenario_id"] for m in meta])


def test_the_card_and_croissant_describe_the_ledger(clean: Path) -> None:
    """The dataset card and the Croissant description name the baseline and its energy ledger,
    not drawn set-points."""
    manifest = Manifest.load(clean)
    (text,) = [x for x in known_limitations(manifest, []) if x.startswith("Storage units")]
    assert "`scripted` baseline" in text
    assert "`trajectories/storage`" in text
    collection = croissant(clean)["rai:dataCollection"]
    assert "battery storage with its energy ledger (scripted baseline)" in collection


@pytest.mark.parametrize(("path", "after"), [(0, 1), (1, 3)], ids=["after-clip", "last-part"])
def test_an_interrupted_path_resumes_to_the_same_ledger(
    clean: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: int, after: int
) -> None:
    """Interrupted after the clipped output (path 0) or in its last part (path 1), the path reruns
    from its warm-up and initial energy: every stored row equals the clean run's."""
    out = tmp_path / "out"
    _interrupt_path(monkeypatch, path, after)
    with pytest.raises(KeyboardInterrupt):
        run(out, tmp_path)
    monkeypatch.undo()
    run(out, tmp_path)
    same_data(clean, out)


@pytest.mark.parametrize(("chunk_size", "workers"), [(1, 1), (4, 2)])
def test_the_ledger_ignores_chunks_and_workers(
    clean: Path, tmp_path: Path, chunk_size: int, workers: int
) -> None:
    out = tmp_path / "out"
    run(out, tmp_path, chunk_size=chunk_size, num_processes=workers)
    for table in ("trajectories/storage", "scenarios/der", "scenarios/scenario_meta",
                  "scenarios/node_results"):  # fmt: skip
        a, b = read_table(clean / table), read_table(out / table)
        keys = [c for c in ("scenario_id", "trajectory_id", "step_idx", "element_idx",
                            "node_idx") if c in a.column_names]  # fmt: skip
        drop = [c for c in a.column_names if c in TIMINGS]
        a, b = (t.drop_columns(drop).sort_by([(k, "ascending") for k in keys]) for t in (a, b))
        assert a.equals(b), table


def test_merged_networks_keep_their_ledgers(tmp_path: Path) -> None:
    """Two networks generated apart and merged equal their fresh generation, storage rows
    included."""
    names = ("a", "b")
    cat = catalog(tmp_path, names)
    for name in names:
        generate(config(include=(f"t/{name}",)), tmp_path / name, catalog=cat, root=tmp_path)
    generate(config(include=("t/a", "t/b")), tmp_path / "fresh", catalog=cat, root=tmp_path)
    merge([tmp_path / "a", tmp_path / "b"], tmp_path / "merged")
    same_as_fresh(tmp_path / "merged", tmp_path / "fresh")
    assert len(storage_rows(tmp_path / "merged")) == 2 * 10
