"""Scope of the OPF problem, and the power-flow path free of CasADi."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import complex_from_interleaved
from gridfm_datakit_distr.extract.extract_electrical import unit_models
from gridfm_datakit_distr.io.model_parquet import variant_level_tables
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.ground import (
    capacitive_zones,
    conventional_zones,
    floating_zones,
)
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.opf.support import (
    line_loading,
    rated_lines,
    transformer_loading,
    unsupported_reason,
)
from tests.circuits import (
    ALL_CLASSES,
    DELTA_DELTA,
    DG_FEEDER,
    FOUR_WIRE,
    MV_LV_FLOATING,
    MV_LV_FLOATING_CAPACITIVE,
    MV_LV_RNEUT,
    OPF_FEEDER,
    rated_line,
    write_circuit,
)


def model_of(tmp_path: Path, circuit: dict[str, str]) -> ElectricalModel:
    write_circuit(tmp_path / "src", circuit)
    network = Network(id="t/opf", source="src", master="master.dss")
    return prepare_network(network, root=tmp_path).model


def test_the_slice_feeder_is_supported(tmp_path: Path) -> None:
    assert unsupported_reason(model_of(tmp_path, OPF_FEEDER)) is None


def test_transformers_and_delta_loads_are_covered(tmp_path: Path) -> None:
    assert unsupported_reason(model_of(tmp_path / "mvlv", MV_LV_RNEUT)) is None
    assert unsupported_reason(model_of(tmp_path / "delta", FOUR_WIRE)) is None


def test_a_networks_own_units_are_covered_at_constant_power(tmp_path: Path) -> None:
    """Its own generators, PV systems and storage units are covered, as fixed injections, at
    OpenDSS ``model=1``; given the compiled circuit's models, any other model is refused with
    the unit's name, and so is ``balanced=yes`` on a PV system or storage unit (a generator reads
    it only at ``model=7``)."""
    assert unsupported_reason(model_of(tmp_path / "all", ALL_CLASSES)) is None
    write_circuit(tmp_path / "src", ALL_CLASSES)
    prepared = prepare_network(Network(id="t/opf", source="src", master="master.dss"),
                               root=tmp_path)  # fmt: skip
    models = unit_models(prepared.ctx)
    assert set(models.values()) == {(1, False)}
    assert unsupported_reason(prepared.model, unit_models=models) is None
    found = {"generator.g": (2, False), "pvsystem.pv": (1, True), "storage.st": (3, True)}
    reason = unsupported_reason(prepared.model, unit_models={**models, **found})
    assert reason == (
        "generator of OpenDSS model=2, not the constant power (model=1) the OPF holds it at: "
        "Generator.g; pvsystem of OpenDSS model=1 balanced=yes, not the constant power (model=1 "
        "balanced=no) the OPF holds it at: PVSystem.pv; storage of OpenDSS model=3 balanced=yes, "
        "not the constant power (model=1 balanced=no) the OPF holds it at: Storage.st"
    )
    balanced = {**models, "generator.g": (1, True)}
    assert unsupported_reason(prepared.model, unit_models=balanced) is None


def test_dispatchable_generators_are_covered(tmp_path: Path) -> None:
    dg = "New Generator.dg_h3 bus1=b1.3.4 phases=1 kV=0.23 kW=5 kvar=0 model=1\n"
    circuit = {"master.dss": DG_FEEDER["master.dss"].replace("Set Volt", dg + "Set Volt")}
    model = model_of(tmp_path, circuit)
    assert "Generator.dg_h3" in {e.name for e in model.elements}
    assert unsupported_reason(model) is None


def test_the_power_flow_path_does_not_import_casadi() -> None:
    code = (
        "import sys\n"
        "import gridfm_datakit_distr.cli, gridfm_datakit_distr.solve.executor\n"
        "import gridfm_datakit_distr.solve.pf_batch, gridfm_datakit_distr.opf.support\n"
        "import gridfm_datakit_distr.variants.dg\n"
        "assert 'casadi' not in sys.modules, 'casadi imported'\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_zone_tied_to_ground_by_a_convention_only_is_covered_and_marked(tmp_path: Path) -> None:
    """Behind a transformer whose LV neutral is left open, only the windings' anti-float
    admittance ties the LV zone to ground: covered, its nodes marked in the stored nodes."""
    model = model_of(tmp_path, MV_LV_FLOATING)
    assert unsupported_reason(model) is None
    (zone,) = conventional_zones(model)
    assert {model.nodes[i].bus for i in zone} == {"lv", "c"}
    marked = variant_level_tables(model)["variants/nodes"].to_pylist()
    assert {r["bus"] for r in marked if r["ground_by_convention"]} == {"lv", "c"}


def test_a_zone_tied_to_ground_by_line_capacitance_only_is_covered(tmp_path: Path) -> None:
    """The LV line's capacitance ties the zone to ground: physical, if weak; covered, its voltages
    to ground labels like any other (not marked as a convention)."""
    model = model_of(tmp_path, MV_LV_FLOATING_CAPACITIVE)
    (zone,) = floating_zones(model)
    assert {model.nodes[i].bus for i in zone} == {"c", "lv"}
    assert conventional_zones(model) == []
    assert capacitive_zones(model) == [zone]
    assert unsupported_reason(model) is None
    nodes = variant_level_tables(model)["variants/nodes"].to_pylist()
    assert not any(r["ground_by_convention"] for r in nodes)


HOUSE = "New Load.house bus1=c.1.4 phases=1 kV=0.23 kW=8 kvar=2 model=1"


@pytest.mark.parametrize(
    ("load", "total"),
    [
        ("New Load.one bus1=lv.1.4 phases=1 kV=0.23 kW=50 kvar=0 model=1 vminpu=0.8", 0.2),
        ("New Load.three bus1=lv.1.2.3.4 phases=3 kV=0.4 kW=150 kvar=0 model=1 vminpu=0.8", 0.6),
    ],
)
def test_a_phase_of_a_winding_carries_a_third_of_the_rating(
    tmp_path: Path, load: str, total: float
) -> None:
    """Behind a 250 kVA Dyn transformer, 50 kW on one phase loads it as much as 150 kW on three:
    0.6, though the first draws 0.2 of the rating into winding 1."""
    master = MV_LV_RNEUT["master.dss"].replace(HOUSE, load)
    write_circuit(tmp_path / "src", {"master.dss": master})
    prepared = prepare_network(Network(id="t/xf", source="src", master="master.dss"), root=tmp_path)
    assert prepared.solve.converged
    ctx, model = prepared.ctx, prepared.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    (xfm,) = [e for e in model.elements if e.element_class == "transformer"]
    assert xfm.yprim is not None
    local = np.array([0.0 if k < 0 else v[k] for k in xfm.local_nodes()])
    into_1 = abs(np.sum(local[:4] * np.conj(xfm.yprim[:4] @ local))) / 250e3
    assert into_1 == pytest.approx(total, rel=1e-2)
    assert transformer_loading(xfm, v) == pytest.approx(0.6, rel=1e-2)


def test_a_dead_section_is_no_zone_grounded_by_convention(tmp_path: Path) -> None:
    """Behind an open line without capacitance nothing ties a section to ground, not even the
    windings' anti-float admittance: its voltage to ground is undefined, not a convention."""
    dead = (
        "New Line.sw bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 r1=0.1 x1=0.1 r0=0.1 x0=0.1 c1=0 "
        "c0=0 length=0.01 units=km\nNew Load.far bus1=b2.1.4 phases=1 kV=0.23 kW=2 kvar=0.5 "
        "model=1\nOpen Line.sw 1\nSet VoltageBases"
    )
    model = model_of(
        tmp_path, {"master.dss": FOUR_WIRE["master.dss"].replace("Set VoltageBases", dead)}
    )
    (zone,) = floating_zones(model)
    assert {model.nodes[i].bus for i in zone} == {"b2"}
    assert conventional_zones(model) == []
    # OpenDSS's 1e-12 S at the open conductor ends is no physical shunt either: no transformer
    # feeds the section, no source reaches it
    assert capacitive_zones(model) == []
    assert unsupported_reason(model) == (
        "buses no source reaches (floating, behind open elements): b2"
    )


def test_a_delta_coil_is_read_on_the_coil_not_the_line(tmp_path: Path) -> None:
    """A 86.6 kVA load across x.1-x.2 of a 150 kVA delta-delta transformer: its coil carries 2/3
    of the load current, 57.7 kVA against a 50 kVA share (1.155), where the line current read
    against the voltage to ground (a convention in this floating zone) says 1.016."""
    load = "New Load.x bus1=x.1.2.3 phases=3 conn=delta kV=0.48 kW=60 kvar=20 model=1"
    master = (
        DELTA_DELTA["master.dss"]
        .replace(load, "New Load.x bus1=x.1.2 phases=1 kV=0.48 kW=86.6 kvar=0 model=1 vminpu=0.5")
        .replace("kW=20 kvar=0 model=1", "kW=0 kvar=0 model=1")
    )
    write_circuit(tmp_path / "src", {"master.dss": master})
    prepared = prepare_network(Network(id="t/dd", source="src", master="master.dss"), root=tmp_path)
    ctx, model = prepared.ctx, prepared.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    (dd,) = [e for e in model.elements if e.element_class == "transformer"]
    # the primary coils carry the transformer's own losses too (XHL 2 %): 1.169
    assert transformer_loading(dd, v, "power") == pytest.approx(2 / np.sqrt(3), rel=2e-2)
    # the coil current over the rated one: 1.178, higher by the voltage drop
    assert transformer_loading(dd, v, "current") == pytest.approx(2 / np.sqrt(3), rel=3e-2)


def test_the_line_loading_is_the_engine_s_largest_conductor_current_over_the_ampacity(
    tmp_path: Path,
) -> None:
    write_circuit(tmp_path / "src", rated_line(OPF_FEEDER, "Line.l2", 50.0))
    prepared = prepare_network(Network(id="t/ln", source="src", master="master.dss"), root=tmp_path)
    ctx, model = prepared.ctx, prepared.model
    assert ctx.solve().converged
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    (l2,) = rated_lines(model)
    assert l2.name == "Line.l2"
    ctx.activate_element("Line.l2")
    amps = np.abs(complex_from_interleaved(ctx.api.CktElement.Currents()))  # both ends
    assert line_loading(l2, v) == pytest.approx(np.max(amps) / 50.0, rel=1e-9)


def test_the_line_loading_reads_the_neutral_and_a_grounded_end() -> None:
    """A phase and a neutral conductor without mutual coupling, the neutral grounded at the far
    end: the neutral carries ``y_n V_n``, here more than the phase's ``y (V_a - V_b)``."""
    y, yn = 1 / (0.2 + 0.1j), 1 / (0.3 + 0.1j)
    yprim = np.array(
        [[y, 0, -y, 0], [0, yn, 0, -yn], [-y, 0, y, 0], [0, -yn, 0, yn]], dtype=np.complex128
    )
    line = Element(0, "Line.x", "line", True, [[0, 1], [2, GROUND]], yprim, rating_a=40.0)
    v = np.array([230.0, 12.0 - 3.0j, 228.5 - 1.0j])
    phase, neutral = abs(y * (v[0] - v[2])), abs(yn * v[1])
    assert neutral > phase
    assert line_loading(line, v) == pytest.approx(neutral / 40.0, rel=1e-12)
    unrated = Element(1, "Line.y", "line", True, [[0, 1], [2, GROUND]], yprim)
    switch = Element(2, "Line.s", "switch", True, [[0, 1], [2, GROUND]], yprim, rating_a=5.0)
    off = Element(
        3, "Line.o", "line", True, [[0, 1], [2, GROUND]], yprim, rating_a=5.0, enabled=False
    )
    nodes = [
        Node(0, "a", "a", "a.1", 0.23),
        Node(1, "a", "n", "a.4", 0.23),
        Node(2, "b", "a", "b.1", 0.23),
    ]
    model = ElectricalModel("t/x", "t/x/v", nodes, [line, unrated, switch, off])
    assert [e.name for e in rated_lines(model)] == ["Line.s", "Line.x"]  # by name
