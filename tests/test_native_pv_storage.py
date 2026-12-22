"""A network's own OpenDSS ``PVSystem`` and ``Storage`` elements through generation: their output
after each scenario's solve in ``scenarios/der`` (``der_type`` ``pvsystem``, ``storage``), so that
the stored tables replay (closed loop), the Kron and positive-sequence views and the statistics
read them, the factor graph has them as devices meeting KCL, and a merge keeps them."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.load import validate_config
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from tests.circuits import FOUR_WIRE, write_circuit

OWN_UNITS = """\
New XYCurve.eff npts=4 xarray=[0.1 0.2 0.4 1.0] yarray=[0.86 0.9 0.93 0.97]
New Generator.g bus1=b1.1.2.3 phases=3 kV=0.4 kW=1 kvar=0.5 model=1
New PVSystem.pv_w1 bus1=b1.2.4 phases=1 kV=0.23 kVA=4 Pmpp=3 irradiance=0.9 EffCurve=eff
~ vmaxpu=1.2
New PVSystem.pv_w3 bus1=b1.1.2.3 phases=3 kV=0.4 kVA=6 Pmpp=6 irradiance=1 kvar=3
New PVSystem.pv_d3 bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kVA=5 Pmpp=4 irradiance=0.8 pf=0.95
New PVSystem.pv_d2 bus1=b1.3.1.2 phases=2 conn=delta kV=0.4 kVA=3 Pmpp=3 irradiance=0.6
New PVSystem.pv_n3 bus1=b1.1.2.3.4 phases=3 kV=0.4 kVA=5 Pmpp=4 irradiance=0.7
New PVSystem.pv_cut bus1=b1.1.2.3 phases=3 kV=0.4 kVA=5 Pmpp=4 irradiance=0.05 %cutin=10
~ %cutout=10
New PVSystem.pv_off bus1=b1.1.2.3 phases=3 kV=0.4 kVA=5 Pmpp=4 irradiance=1 enabled=no
New Storage.st_dis bus1=b1.1.2.3.4 phases=3 kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=DISCHARGING %Discharge=50 kvar=1
New Storage.st_chg bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=CHARGING %Charge=50
New Storage.st_idl bus1=b1.2.3.1 phases=2 conn=delta kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=IDLING
"""
"""A generator, PV systems (one phase to the neutral with an efficiency curve, its window up to
1.2 pu: at a source of 1.05 pu its 230 V rating sees 1.1 pu, a wye to ground
at its kVA with its kvar first, a delta at a power factor, an open delta, a wye on the explicit
neutral, one below its cut-in, a disabled one) and storage units discharging (on the neutral),
charging (delta) and idling (open delta)."""


def _efficiency(p_pu: float) -> float:
    """The ``eff`` curve at ``p_pu`` (between its points 0.4 and 1.0)."""
    return 0.93 + (p_pu - 0.4) / 0.6 * 0.04


OWN_ROWS = {
    # name: (der_type, p_w, q_var, s_rated_va): p_avail_w = p_w, tripped null
    "Generator.g": ("generator", 1000.0, 500.0, 1200.0),
    "PVSystem.pv_cut": ("pvsystem", 0.0, 0.0, 5000.0),
    "PVSystem.pv_d2": ("pvsystem", 1800.0, 0.0, 3000.0),
    "PVSystem.pv_d3": ("pvsystem", 3200.0, 3200.0 * math.tan(math.acos(0.95)), 5000.0),
    "PVSystem.pv_n3": ("pvsystem", 2800.0, 0.0, 5000.0),
    "PVSystem.pv_w1": ("pvsystem", 2700.0 * _efficiency(2.7 / 4), 0.0, 4000.0),
    "PVSystem.pv_w3": ("pvsystem", 1e3 * math.sqrt(6**2 - 3**2), 3000.0, 6000.0),  # kvar first
    "Storage.st_chg": ("storage", -2000.0, 0.0, 4000.0),
    "Storage.st_dis": ("storage", 2000.0, 1000.0, 4000.0),
    "Storage.st_idl": ("storage", -40.0, 0.0, 4000.0),  # idling losses: 1 % of kWrated
}
"""Their ``scenarios/der`` rows, in stored order after the placed units: the generators, the PV
systems, then the storage units, each in name order."""


def config(master: Path, **extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "dataset_name": "own",
        "networks": {"include": ["own/a"], "custom": [{"id": "own/a", "master": str(master)}]},
        "variants": {"n_variants": 2},
        "scenarios": {"n_scenarios_per_variant": 3},
        "settings": {"seed": 5, "chunk_size": 2, "num_processes": 1},
        "pv": {"penetration": 1.0, "kwp": 2.0},
    }
    raw.update(extra)
    return raw


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("native")
    master = write_circuit(root / "circuit", FOUR_WIRE)
    master.write_text(
        master.read_text().replace("Set VoltageBases", OWN_UNITS + "Set VoltageBases")
    )
    out = root / "out"
    generate(validate_config(config(master)), out)
    return out


@pytest.fixture(scope="module")
def twin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same network without its own units."""
    root = tmp_path_factory.mktemp("twin")
    out = root / "out"
    generate(validate_config(config(write_circuit(root / "circuit", FOUR_WIRE))), out)
    return out


def der_rows(out: Path) -> dict[int, list[tuple[str, tuple[Any, ...]]]]:
    """Per scenario, in stored order: each ``scenarios/der`` row's element name and values."""
    reader = DatasetReader(out)
    variant = dict(zip(reader.meta["scenario_id"].to_pylist(),
                       reader.meta["variant_id"].to_pylist(), strict=True))  # fmt: skip
    found: dict[int, list[tuple[str, tuple[Any, ...]]]] = {}
    for r in read_table(out / "scenarios/der").to_pylist():
        name = reader.variant(variant[r["scenario_id"]]).model.elements[r["element_idx"]].name
        values = ("der_type", "p_w", "q_var", "p_avail_w", "s_rated_va", "tripped")
        found.setdefault(r["scenario_id"], []).append((name, tuple(r[c] for c in values)))
    return found


def test_their_output_is_stored_after_the_placed_units(dataset: Path, twin: Path) -> None:
    """Every scenario converges; its rows are the placed PV units' (as without the network's own
    units), then the own units' at OpenDSS's ``kW`` and ``kvar`` (float32), ``p_avail_w`` their
    ``p_w``, ``s_rated_va`` their ``kVA``, ``tripped`` null; the disabled PV system has none."""
    assert set(DatasetReader(dataset).meta["pf_status"].to_pylist()) == {"converged"}
    found, placed = der_rows(dataset), der_rows(twin)
    assert found.keys() == placed.keys()
    for sid, rows in found.items():
        n = len(placed[sid])
        assert n > 0
        assert rows[:n] == placed[sid]
        assert [name for name, _ in rows[n:]] == list(OWN_ROWS)
        for name, (kind, p, q, p_avail, rated, tripped) in rows[n:]:
            want = OWN_ROWS[name]
            assert (kind, tripped) == (want[0], None)
            assert (p, q, rated) == pytest.approx(want[1:], rel=1e-6, abs=1e-3)
            assert p_avail == p


def test_the_stored_tables_replay(dataset: Path) -> None:
    """The closed loop reproduces OpenDSS's voltages from the stored tables, the own units at
    their stored output; without them it would not (0.5 % of the base on this feeder)."""
    reader = DatasetReader(dataset)
    errors = [closed_loop(sc).max_dv_pu for sc in reader.scenarios(reader.meta["scenario_id"])]
    assert max(errors) <= 1e-6, max(errors)
    sc = next(reader.scenarios(reader.meta["scenario_id"].to_pylist()[:1]))
    own = {e.idx for e in sc.variant.model.elements if e.element_class in ("pvsystem", "storage")}
    assert own <= sc.s_drawn.keys()
    without = {k: s for k, s in sc.s_drawn.items() if k not in own}
    assert closed_loop(replace(sc, s_drawn=without)).max_dv_pu > 1e-3


def test_the_kron_view_takes_their_branches(dataset: Path) -> None:
    """The Kron view keeps every own unit, a branch to the neutral becoming one to ground, and
    is the limit of the neutral bonded to ground (the full model's iteration)."""
    import scipy.sparse as sp

    from gridfm_datakit_distr.validate.closed_loop import fixed_point
    from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve

    reader = DatasetReader(dataset)
    for sc in reader.scenarios(reader.meta["scenario_id"]):
        view = kron_reduce(sc)
        assert view.variant.branches.keys() == sc.variant.branches.keys()
        k = kron_solve(sc)
        neutral = np.array([n.conductor == "n" for n in sc.variant.model.nodes])
        assert sc.y_state is not None
        bonded = replace(sc, y_state=sc.y_state + sp.diags(np.where(neutral, 1e9, 0.0)))
        v, _ = fixed_point(bonded)
        assert np.max(np.abs(v[k.nodes] - k.v) / sc.variant.base_v[k.nodes]) < 1e-6
        assert k.max_dv_pu is not None
        assert 0 < k.max_dv_pu < 0.05


def test_the_positive_sequence_view_counts_their_output(dataset: Path, tmp_path: Path) -> None:
    """The view's DER columns sum every row of ``scenarios/der``, the own units' included, and
    every scenario's view converges."""
    from gridfm_datakit_distr.io import datakit_columns as datakit
    from gridfm_datakit_distr.views.posseq_export import export_posseq

    (result,) = export_posseq(dataset, tmp_path / "posseq")
    assert result.statuses == {"converged": result.scenarios}
    bus = pq.read_table(result.raw_dir / datakit.FILES["bus"]).to_pydict()
    der = read_table(dataset / "scenarios/der").to_pydict()
    for sid in set(bus["x_scenario_id"]):
        view = sum(p for s, p in zip(bus["x_scenario_id"], bus["x_der_p_mw"], strict=True)
                   if s == sid)  # fmt: skip
        stored = sum(p for s, p in zip(der["scenario_id"], der["p_w"], strict=True) if s == sid)
        assert view == pytest.approx(stored / 1e6, rel=1e-6)


def test_the_factor_graph_has_them_as_devices(dataset: Path) -> None:
    """Kinds ``pvsystem`` and ``storage``, each at its stored output (drawn negative), their
    branches as stored, and every scenario meeting KCL at its stored voltages."""
    from gridfm_datakit_distr.views.factor_graph import (
        DEVICE_KINDS,
        FactorGraphDataset,
        kcl_residual,
    )

    rows = read_table(dataset / "scenarios/der").to_pylist()
    graphs = FactorGraphDataset(dataset, task="pf")
    residuals = []
    for g in graphs:
        dev, s_base = g.static.devices, g.static.s_base_va
        kinds = {name: DEVICE_KINDS[k] for name, k in zip(dev.names, dev.kind, strict=True)}
        for name, (kind, *_) in OWN_ROWS.items():
            assert kinds[name] == kind
        assert "PVSystem.pv_off" not in kinds
        mine = {r["element_idx"]: r for r in rows if r["scenario_id"] == g.scenario_id}
        for d, idx in enumerate(dev.element_idx.tolist()):
            if idx in mine and kinds[dev.names[d]] in ("pvsystem", "storage"):
                r = mine[idx]
                drawn = -s_base * complex(g.p0_pu[d], g.q0_pu[d])
                assert drawn == pytest.approx(complex(r["p_w"], r["q_var"]), abs=1e-6)
        residuals.append(kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward())
        own = np.isin([DEVICE_KINDS[k] for k in dev.kind], ["pvsystem", "storage"])
        p0, q0 = np.where(own, 0.0, g.p0_pu), np.where(own, 0.0, g.q0_pu)
        assert kcl_residual(g, g.v_pf_pu, p0, q0).backward() > 1e-6  # without them: off
    assert len(residuals) == len(DatasetReader(dataset).meta)
    # the float32 source voltage at the stiff source's nodes: the same without the own units
    assert max(residuals) <= 2.5e-8, max(residuals)


def test_the_statistics_and_a_merge_read_them(dataset: Path, tmp_path: Path) -> None:
    """The statistics count every scenario; two datasets of the network, one and two variants,
    merge into what ``generate`` writes, own units included."""
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.io.merge import merge
    from gridfm_datakit_distr.stats.physics import physics

    n = len(DatasetReader(dataset).meta)
    assert {k: s.scenarios for k, s in physics(dataset, 0.94, 1.10).items()} == {"own/a": n}
    raw = Manifest.load(dataset).config
    one = json.loads(json.dumps(raw))
    one["variants"]["n_variants"] = 1
    part = tmp_path / "part"
    generate(validate_config(one), part)
    out = tmp_path / "merged"
    merge([part, dataset], out)
    assert der_rows(out) == der_rows(dataset)
    reader = DatasetReader(out)
    assert (
        max(closed_loop(sc).max_dv_pu for sc in reader.scenarios(reader.meta["scenario_id"]))
        <= 1e-6
    )


OWN_CLASSES = ("pvsystem", "storage")
EARLIER = {
    "2.0.0": (*schema.ZIP_COLUMNS, *schema.CONNECTION_COLUMNS, *schema.WINDING_COLUMNS),
    "2.1.0": (*schema.CONNECTION_COLUMNS, *schema.WINDING_COLUMNS),
    "2.2.0": schema.WINDING_COLUMNS,
    "2.3.0": (),
}
"""The ``variants/elements`` columns each earlier schema lacks."""


def _before(version: str, other: str) -> bool:
    """Whether schema ``version`` predates ``other``."""
    return tuple(map(int, version.split("."))) < tuple(map(int, other.split(".")))


def _without_own_connection(t: pa.Table) -> pa.Table:
    own = pc.is_in(t["element_class"], pa.array(OWN_CLASSES))
    for name in schema.CONNECTION_COLUMNS:
        field = schema.ELEMENTS.field(name)
        column = pc.if_else(own, pa.scalar(None, field.type), t[name])
        t = t.set_column(t.schema.get_field_index(name), field, column)
    return t


def as_written_by(dataset: Path, out: Path, version: str | None) -> Path:
    """``dataset`` as a writer of schema ``version`` left it: no phases and connection of the own
    PV systems and storage units, no rows of theirs in ``scenarios/der`` (before 2.3.0 none of
    the own generators' either), without the columns the schema lacks; None: as this schema, its
    own units' connection lost."""
    shutil.copytree(dataset, out)
    for part in sorted((out / "variants" / "elements").glob("*.parquet")):
        t = _without_own_connection(pq.read_table(part))
        pq.write_table(t.drop_columns(list(EARLIER[version])) if version else t, part)
    if version is None:
        return out
    # the rows a writer of ``version`` did not store: the own PV systems and storage units before
    # 2.4.0, the own generators before 2.3.0 (der_type is the native class; the placed units
    # store their kind, "pv" &c., and keep their rows)
    native = ("generator", *OWN_CLASSES) if _before(version, "2.3.0") else OWN_CLASSES
    for part in sorted((out / "scenarios" / "der").glob("*.parquet")):
        t = pq.read_table(part)
        pq.write_table(t.filter(pc.invert(pc.is_in(t["der_type"], pa.array(native)))), part)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = version
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out


@pytest.mark.parametrize("version", list(EARLIER))
def test_an_earlier_dataset_reads_without_its_own_pv_and_storage(
    dataset: Path, tmp_path: Path, version: str
) -> None:
    """Before schema 2.4.0 a network's own PV systems and storage units were no units: no
    phases and connection, no output stored; before 2.3.0 its own generators had no stored
    output either, only the placed units had rows. Such a dataset reads as before, they draw
    nothing and are no devices of the factor graph; its closed loop misses their output, as it
    did."""
    from gridfm_datakit_distr.stats.physics import physics
    from gridfm_datakit_distr.views.factor_graph import DEVICE_KINDS, FactorGraphDataset

    old = DatasetReader(as_written_by(dataset, tmp_path / "old", version))
    now = DatasetReader(dataset)
    ids = now.meta["scenario_id"].to_pylist()
    # the own generators' rows (der_type "generator", a native class; the placed units store
    # their kind, "pv" &c.), which a writer before 2.3.0 did not store
    own_gen: dict[int, set[int]] = {}
    for r in read_table(dataset / "scenarios/der").to_pylist():
        if r["der_type"] == "generator":
            own_gen.setdefault(r["scenario_id"], set()).add(r["element_idx"])
    for sc, current in zip(old.scenarios(ids), now.scenarios(ids), strict=True):
        model = current.variant.model
        own = {e.idx for e in model.elements if e.element_class in OWN_CLASSES}
        assert own
        assert own <= current.variant.branches.keys()
        assert own <= current.s_drawn.keys()
        units = {k: b for k, b in current.variant.branches.items() if k not in own}
        assert sc.variant.branches == units
        missed = set(own)
        if _before(version, "2.3.0"):
            # the own generators drew nothing either; the placed ones still draw, their rows kept
            native = own_gen.get(sc.scenario_id, set())
            assert native
            placed = {
                e.idx for e in model.elements if e.enabled and e.element_class == "generator"
            } - native
            assert placed
            assert placed <= sc.s_drawn.keys()
            missed |= native
        assert sc.s_drawn == {k: s for k, s in current.s_drawn.items() if k not in missed}
        assert closed_loop(sc).max_dv_pu > 1e-3
    kinds = {DEVICE_KINDS[k] for g in FactorGraphDataset(old.root) for k in g.static.devices.kind}
    assert not kinds & set(OWN_CLASSES)
    assert {k: s.scenarios for k, s in physics(old.root, 0.94, 1.10).items()} == {"own/a": len(ids)}


@pytest.mark.parametrize("version", ["2.1.0", "2.3.0"])
def test_own_generators_have_rows_from_schema_2_3(
    dataset: Path, tmp_path: Path, version: str
) -> None:
    """Before schema 2.3.0 a network's own generators had no rows of ``scenarios/der``: such a
    dataset reads without them, while the placed PV units' rows are still required; from 2.3.0 a
    scenario without its own generator's row is refused, naming the class."""
    out = as_written_by(dataset, tmp_path / "old", version)
    parts = sorted((out / "scenarios" / "der").glob("*.parquet"))
    if version == "2.3.0":
        # 2.3.0 wrote the own generators' rows (as_written_by keeps them): without them, refused
        for part in parts:
            t = pq.read_table(part)
            pq.write_table(t.filter(pc.not_equal(t["der_type"], "generator")), part)
        reader = DatasetReader(out)
        with pytest.raises(ValueError, match=r"has no scenarios/der row for 1 generator unit"):
            list(reader.scenarios(reader.meta["scenario_id"].to_pylist()))
        return
    # 2.1.0 wrote no rows of the own generators (as_written_by drops them): the dataset reads
    reader = DatasetReader(out)
    ids = reader.meta["scenario_id"].to_pylist()
    assert all(len(sc.s_drawn) > 1 for sc in reader.scenarios(ids))
    t = pq.read_table(parts[0])
    pq.write_table(t.filter(pc.not_equal(t["der_type"], "pv")), parts[0])
    with pytest.raises(ValueError, match=r"has no scenarios/der row for \d+ generator unit"):
        list(DatasetReader(out).scenarios(ids))


def test_a_dataset_whose_own_units_lost_their_connection_is_refused(
    dataset: Path, tmp_path: Path
) -> None:
    """From schema 2.4.0 a PV system or storage unit has its phases and connection: without them
    the reader refuses the variant rather than read them from the nodes."""
    reader = DatasetReader(as_written_by(dataset, tmp_path / "lost", None))
    with pytest.raises(
        ValueError, match=r"has no phases and connection in a dataset of schema 2\.5\.0"
    ):
        list(reader.scenarios(reader.meta["scenario_id"].to_pylist()[:1]))
