"""The Kron view of an open four-wire switch and of a series element on the neutral."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.views.kron import kron_script
from tests.circuits import FOUR_WIRE, write_circuit


def kron_voltages(root: Path, extra: str) -> tuple[dict[str, float], list[str]]:
    """|V| (V) of every node of the Kron view of FOUR_WIRE plus ``extra``, and its script."""
    master = FOUR_WIRE["master.dss"].replace("Set VoltageBases", extra + "\nSet VoltageBases")
    write_circuit(root / "src", {"master.dss": master})
    prepared = prepare_network(Network(id="t/k", source="src", master="master.dss"), root=root)
    script = kron_script(prepared.ctx, prepared.model)
    assert script is not None
    for line in script:
        prepared.ctx.command(line)
    prepared.ctx.command("CalcVoltageBases")
    assert prepared.ctx.solve().converged
    names = prepared.ctx.ynode_order()
    v = np.abs(prepared.ctx.ynode_voltages())
    return {n.lower(): float(x) for n, x in zip(names, v, strict=True)}, script


def test_an_open_four_wire_switch_stays_open(tmp_path: Path) -> None:
    """A normally open switch to a second feeder section: in the view as in the full model, the
    section behind it is not supplied."""
    extra = (
        "New Line.sw bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 switch=yes\n"
        "New Load.far bus1=b2.1.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1\n"
        "Open Line.sw 1"
    )
    v, script = kron_voltages(tmp_path, extra)
    assert max(v[f"b2.{k}"] for k in (1, 2, 3)) < 1.0, script


def test_a_series_reactor_on_the_neutral_leaves_no_orphan_node(tmp_path: Path) -> None:
    """A series reactor from b1's neutral to a second bus's neutral: in the view both ends lose
    the neutral, none keeps a node the view no longer models."""
    extra = (
        "New Line.l2 bus1=b1.1.2.3 bus2=b3.1.2.3 phases=3 r1=0.1 x1=0.05 r0=0.3 x0=0.1 c1=0 c0=0\n"
        "~ length=0.05 units=km\n"
        "New Reactor.nr phases=1 bus1=b1.4 bus2=b3.4 R=0.2 X=0.1\n"
        "New Load.b3 bus1=b3.1.4 phases=1 kV=0.23 kW=1 kvar=0.2 model=1"
    )
    v, script = kron_voltages(tmp_path, extra)
    assert "b3.4" not in v, script
    assert "b1.4" not in v, script


def test_a_neutral_only_line_leaves_the_view(tmp_path: Path) -> None:
    """A line carrying only the neutral (a jumper between two neutrals): the view merges both
    into ground, so it has nothing left to model."""
    extra = (
        "New Line.l2 bus1=b1.1.2.3 bus2=b3.1.2.3 phases=3 r1=0.1 x1=0.05 r0=0.3 x0=0.1 c1=0 c0=0\n"
        "~ length=0.05 units=km\n"
        "New Line.nj bus1=b1.4 bus2=b3.4 phases=1 r1=0.2 x1=0.1 r0=0.2 x0=0.1 c1=0 c0=0\n"
        "~ length=0.05 units=km\n"
        "New Load.b3 bus1=b3.1.4 phases=1 kV=0.23 kW=1 kvar=0.2 model=1"
    )
    v, script = kron_voltages(tmp_path, extra)
    assert "Disable Line.nj" in script
    assert not any("nj_kron" in line for line in script)
    assert "b3.4" not in v


def test_one_open_phase_stays_the_only_open_one(tmp_path: Path) -> None:
    """Phase 1 of a four-wire line open at its far end: the view opens that conductor only, and
    the other phases still supply the load behind it."""
    extra = (
        "New Line.l2 bus1=b1.1.2.3.4 bus2=b3.1.2.3.4 phases=4 linecode=lc4 length=0.05 units=km\n"
        "New Load.b3 bus1=b3.2.4 phases=1 kV=0.23 kW=1 kvar=0.2 model=1\n"
        "Open Line.l2 2 1"
    )
    v, script = kron_voltages(tmp_path, extra)
    assert "Open Line.l2_kron 2 1" in script, script
    assert v["b3.1"] < 1.0
    assert min(v["b3.2"], v["b3.3"]) > 200.0
