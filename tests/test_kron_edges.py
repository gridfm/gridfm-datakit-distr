"""The Kron view against OpenDSS: the same circuit with every neutral conductor wired to ground.

Each circuit is compiled twice: as written (the full model, whose base case the view reduces)
and with its neutral node replaced by node 0 in every bus reference (OpenDSS then solves the
Kron assumption itself). Edge cases: a centre-tapped winding (the neutral in the middle of the
conductor order), a series reactor between neutrals, a line that carries only the neutral, one
open phase of a four-wire line, a three-wire lateral whose load returns through ground.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io.reader import ScenarioData, VariantData
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import LoadedNetwork, load_network
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from tests.circuits import FOUR_WIRE, SPLIT_PHASE, write_circuit

LATERAL = """\
New Line.l2 bus1=b1.1.2.3 bus2=b3.1.2.3 phases=3 r1=0.1 x1=0.05 r0=0.3 x0=0.1 c1=0 c0=0
~ length=0.05 units=km
New Load.b3 bus1=b3.1.4 phases=1 kV=0.23 kW=1 kvar=0.2 model=1
"""
EXTRAS = {
    "series_reactor_on_the_neutral": LATERAL
    + "New Reactor.nr phases=1 bus1=b1.4 bus2=b3.4 R=0.2 X=0.1\n",
    "neutral_only_line": LATERAL
    + "New Line.nj bus1=b1.4 bus2=b3.4 phases=1 r1=0.2 x1=0.1 r0=0.2 x0=0.1 c1=0 c0=0\n"
    "~ length=0.05 units=km\n",
    "one_open_phase": (
        "New Line.l2 bus1=b1.1.2.3.4 bus2=b3.1.2.3.4 phases=4 linecode=lc4 length=0.05 units=km\n"
        "New Load.b3 bus1=b3.2.4 phases=1 kV=0.23 kW=1 kvar=0.2 model=1\n"
        "Open Line.l2 2 1\n"
    ),
    # a unit on ground, not on a neutral, its node last in the order: its branch stays on ground
    "three_wire_lateral_load_on_ground": LATERAL.replace("b3.1.4", "b3.2"),
}
FOUR = FOUR_WIRE["master.dss"]
CIRCUITS = {  # name -> (master, buses with a neutral, its node number)
    "four_wire": (FOUR, ("src", "b1"), 4),
    "centre_tap": (SPLIT_PHASE["master.dss"], ("x", "h"), 3),
    **{
        name: (FOUR.replace("Set VoltageBases", extra + "Set VoltageBases"), ("src", "b1", "b3"), 4)
        for name, extra in EXTRAS.items()
    },
}


def grounded(master: str, buses: tuple[str, ...], neutral: int) -> str:
    """``master`` with node ``neutral`` of ``buses`` on node 0 (ground), in place: conductor
    order is polarity (centre tap ``x.3.2`` -> ``x.0.2``)."""
    return re.sub(rf"(\b(?:{'|'.join(buses)})(?:\.\d)*?)\.{neutral}\b", r"\1.0", master)


def loaded(root: Path, master: str) -> LoadedNetwork:
    write_circuit(root / "src", {"master.dss": master})
    return load_network(Network(id="t/k", source="src", master="master.dss"), root=root)


def base_case(p: LoadedNetwork) -> ScenarioData:
    """The compiled circuit as a stored scenario: its loads at their kW, kvar, the source at
    1 pu, OpenDSS's voltages as the truth."""
    model, api = p.model, p.ctx.api
    source = read_source(p.ctx, model)
    drawn, branches = {}, {}
    for e in model.elements:
        if e.element_class == "load":
            api.Loads.Name(e.name.split(".", 1)[1])
            drawn[e.idx] = 1e3 * complex(api.Loads.kW(), api.Loads.kvar())
            found = unit_branches(model, e)
            assert found is not None
            branches[e.idx] = found
    y = model.ybus()
    variant = VariantData(
        variant_id="t/k/v0000", part_key="", model=model, base_v=model.base_v(), y_base=y,
        source_nodes=source.nodes, y_s=source.y_s, e_v=source.e_v, branches=branches,
    )  # fmt: skip
    v = p.ctx.ynode_voltages()[p.ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    return ScenarioData(
        scenario_id=0, variant=variant, state_id=None, pf_status="converged", source_v_pu=1.0,
        source_u2=None, source_u2_angle_rad=None, y_state=y, s_drawn=drawn, v=v,
    )  # fmt: skip


@pytest.mark.parametrize("name", list(CIRCUITS))
def test_the_view_is_opendss_with_the_neutral_on_ground(tmp_path: Path, name: str) -> None:
    master, buses, neutral = CIRCUITS[name]
    sc = base_case(loaded(tmp_path / "full", master))
    assert closed_loop(sc).max_dv_pu < 1e-8  # the scenario reads the circuit right
    ref = loaded(tmp_path / "grounded", grounded(master, buses, neutral))
    view = kron_reduce(sc)
    names = [n.opendss_node for n in view.variant.model.nodes]
    position = {n.opendss_node: n.idx for n in ref.model.nodes}
    assert sorted(names) == sorted(position)  # same nodes: no neutral, no orphan
    order = [position[n] for n in names]
    assert view.y_state is not None
    # OpenDSS's own Yprims of the grounded circuit, entry for entry (measured: equal bit for bit)
    y_ref = ref.model.ybus()[order][:, order]
    assert abs(view.y_state - y_ref).max() <= 1e-12 * abs(y_ref).max()
    k = kron_solve(sc)
    v_ref = ref.ctx.ynode_voltages()[ref.ctx.ynode_positions(names)]
    base = view.variant.base_v
    assert np.max(np.abs(k.v - v_ref) / base) < 1e-8  # measured 3.4e-10, as the full model's
    assert k.max_dv_pu is not None
    assert k.max_dv_pu > 1e-4  # the view is not the full model (measured 1.3e-3..2.5e-3 pu)
