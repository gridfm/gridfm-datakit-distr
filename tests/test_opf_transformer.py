"""Transformer ratings per winding: the coil currents against OpenDSS's own winding currents,
the ratings the extraction stores, and the OPF's ``trafo_thermal_mode`` bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.model.electrical import ElectricalModel, Element
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, prepare_network
from gridfm_datakit_distr.opf.support import thermal_rows, transformer_loading
from tests.circuits import DELTA_DELTA_CABLE, SPLIT_PHASE, mv_lv, write_circuit

# Behind a 250 kVA Dyn transformer an 8 kW single-phase load: a zero sequence circulates in the
# delta. Without the anti-float admittance OpenDSS's model is the coils alone.
DYN_EXACT = mv_lv("Rneut=5 Xneut=0.01 ppm_antifloat=0")
SPLIT_EXACT = {
    "master.dss": SPLIT_PHASE["master.dss"]
    .replace("kvas=[25 25 25]", "kvas=[25 15 10] ppm_antifloat=0")
    .replace("kW=2 kvar=0.5", "kW=9 kvar=2")
}
"""The split-phase service with its windings rated apart (25, 15 and 10 kVA) and 9 kW on s1."""
DD_EXACT = {
    "master.dss": DELTA_DELTA_CABLE["master.dss"]
    .replace("%Rs=[0.5 0.5]", "%Rs=[0.5 0.5] ppm_antifloat=0")
    .replace(
        "New Load.x bus1=y.1.2.3 phases=3 conn=delta kV=0.48 kW=60 kvar=20 model=1",
        "New Load.x bus1=y.1.2 phases=1 kV=0.48 kW=60 kvar=20 model=1 vminpu=0.5\n"
        "New Load.x2 bus1=y.2.3 phases=1 kV=0.48 kW=25 kvar=5 model=1 vminpu=0.5",
    )
}
"""Delta-delta behind a cable (its capacitance the ground reference), loaded unevenly."""


def prepared_of(root: Path, circuit: dict[str, str]) -> PreparedNetwork:
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/xf", source="src", master="master.dss"), root=root)
    assert prepared.solve.converged
    return prepared


def voltages(prepared: PreparedNetwork) -> np.ndarray:
    ctx, model = prepared.ctx, prepared.model
    return ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]


def local(e: Element, v: np.ndarray) -> np.ndarray:
    return np.array([0.0 if k < 0 else v[k] for k in e.local_nodes()])


def the_transformer(model: ElectricalModel) -> Element:
    (xf,) = [e for e in model.elements if e.element_class == "transformer"]
    return xf


@pytest.mark.parametrize(
    "circuit", [DYN_EXACT, DD_EXACT, SPLIT_EXACT], ids=["dyn", "delta_delta", "split_phase"]
)
def test_the_coil_currents_are_opendss_s_winding_currents(tmp_path: Path, circuit: dict) -> None:
    """Every coil's current, a delta's with the zero sequence that circulates in it, equals
    OpenDSS's ``WdgCurrents`` within 1e-9 of the largest, the anti-float admittance at 0."""
    prepared = prepared_of(tmp_path, circuit)
    xf = the_transformer(prepared.model)
    rows = thermal_rows(xf)
    coils = (rows.current @ local(xf, voltages(prepared)))[rows.is_coil]
    api = prepared.ctx.api
    api.Transformers.Name(xf.name.split(".", 1)[1])
    wc = np.asarray(api.Transformers.WdgCurrents())
    n_ph, w = xf.n_conductors - 1, xf.n_terminals
    opendss = (wc[0::2] + 1j * wc[1::2]).reshape(n_ph, w, 2)[:, :, 0].ravel()  # phase, winding
    assert np.max(np.abs(coils - opendss)) <= 1e-9 * np.max(np.abs(opendss))
    if circuit is DYN_EXACT:  # the delta's coils (winding 1) carry a zero sequence
        delta = coils.reshape(n_ph, w)[:, 0]
        assert abs(delta.sum()) > 0.3 * np.max(np.abs(delta))


def test_each_winding_has_its_rating_and_rated_coil_current(tmp_path: Path) -> None:
    """``kVA / (phases · V_coil)``: a delta's coil across its ``kV``, a wye's at ``kV / √3``,
    a single-phase winding's across its ``kV``; ``rating_va`` is winding 1's."""
    dyn = the_transformer(prepared_of(tmp_path / "dyn", DYN_EXACT).model)
    assert dyn.rating_va == 250e3
    assert dyn.winding_rating_va == (250e3, 250e3)
    assert dyn.winding_rating_a == pytest.approx(
        (250e3 / (3 * 22e3), 250e3 / (3 * 400 / np.sqrt(3))), rel=1e-6
    )
    split = the_transformer(prepared_of(tmp_path / "split", SPLIT_EXACT).model)
    assert split.rating_va == 25e3
    assert split.winding_rating_va == (25e3, 15e3, 10e3)
    assert split.winding_rating_a == pytest.approx((25e3 / 7200, 15e3 / 120, 10e3 / 120),
                                                   rel=1e-6)  # fmt: skip


def test_power_mode_bounds_the_coils_alone(tmp_path: Path) -> None:
    """A delta winding's terminals are rated in current (√3 its coils'), not in power: ``power``
    leaves them out, ``current`` bounds them."""
    prepared = prepared_of(tmp_path, DYN_EXACT)
    xf = the_transformer(prepared.model)
    rows = thermal_rows(xf)
    terminal = ~rows.is_coil
    assert terminal.sum() == 3  # the delta primary's
    v = local(xf, voltages(prepared))
    assert np.all(rows.loading(v, "power")[terminal] == 0.0)
    assert np.all(rows.loading(v, "current")[terminal] > 0.0)


def test_each_half_of_a_split_phase_secondary_is_held_to_its_own_rating(tmp_path: Path) -> None:
    """9 kW on s1 loads winding 2 (15 kVA) against its own rated current, not winding 1's."""
    prepared = prepared_of(tmp_path, SPLIT_EXACT)
    xf = the_transformer(prepared.model)
    rows = thermal_rows(xf)
    v = local(xf, voltages(prepared))
    amps = np.abs(rows.current @ v)[rows.is_coil]
    loading = rows.loading(v, "current")[rows.is_coil]
    np.testing.assert_allclose(loading, amps / np.asarray(xf.winding_rating_a), rtol=1e-12)
    assert loading[1] > loading[0]  # winding 2's 15 kVA bind before winding 1's 25 kVA
    assert transformer_loading(xf, voltages(prepared), "current") == pytest.approx(loading.max())


# ------------------------------------------------------------------------------- the OPF

PV = "New Generator.pv_{name} bus1={bus} phases={ph} kV={kv} kW=10 kvar=0 model=1 vminpu=0.6 "
PV += "vmaxpu=1.5\nSet VoltageBases"


def with_pv(circuit: dict[str, str], name: str, bus: str, ph: int, kv: float) -> dict[str, str]:
    row = PV.format(name=name, bus=bus, ph=ph, kv=kv)
    return {"master.dss": circuit["master.dss"].replace("Set VoltageBases", row, 1)}


def solve(prepared: PreparedNetwork, mode: str, p_avail: float, source_v_pu: float) -> Any:
    """Economic costs (the most PV), the voltage bounds wide: only the transformer binds."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.extract.source import read_source
    from gridfm_datakit_distr.networks.prepare import customers_of
    from gridfm_datakit_distr.opf.problem import OPFProblem, economic
    from gridfm_datakit_distr.opf.support import SOLVED

    source = read_source(prepared.ctx, prepared.model)
    problem = OPFProblem(prepared.model, source, 0.5, 1.5, trafo_thermal_mode=mode)
    customers = customers_of(prepared)
    result = problem.solve(
        source_v_pu=source_v_pu, load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=[p_avail],
        pv_s_rated_va=[1.1 * p_avail], pv_q_max_var=[0.0], costs=economic(1),
    )  # fmt: skip
    assert result.status == SOLVED
    return result


def test_current_mode_catches_the_overcurrent_power_mode_lets_through(tmp_path: Path) -> None:
    """At 0.95 pu, 400 kW of PV exports through the 250 kVA transformer: held at the coils'
    rated current (``current``) it delivers about 5 % less than held at their share of the
    rating at their voltage (``power``), where the coils exceed their rated current by as much."""
    circuit = with_pv(mv_lv("Rneut=5 Xneut=0.01"), "lv", "lv.1.2.3.4", 3, 0.4)
    prepared = prepared_of(tmp_path, circuit)
    xf = the_transformer(prepared.model)
    by_current = solve(prepared, "current", 400e3, 0.95)
    assert transformer_loading(xf, by_current.v, "current") == pytest.approx(1.0, abs=1e-6)
    assert transformer_loading(xf, by_current.v, "power") < 0.97
    by_power = solve(prepared, "power", 400e3, 0.95)
    assert transformer_loading(xf, by_power.v, "power") == pytest.approx(1.0, abs=1e-6)
    assert transformer_loading(xf, by_power.v, "current") > 1.03
    assert by_current.pv_p_w[0] < 0.97 * by_power.pv_p_w[0]
    both = solve(prepared, "both", 400e3, 0.95)
    assert both.pv_p_w[0] == pytest.approx(by_current.pv_p_w[0], rel=1e-6)


def test_a_delta_primary_rated_lower_binds(tmp_path: Path) -> None:
    """A Dyn transformer of 150 kVA primary and 250 kVA secondary, single-phase PV on phase a:
    one primary coil carries the export (the zero sequence circulates in the delta) and binds at
    its rated current at about 50 kW, the secondary coil at 0.6 of its own."""
    base = mv_lv("Rneut=5 Xneut=0.01")
    base = {"master.dss": base["master.dss"].replace("kVAs=[250 250]", "kVAs=[150 250]")}
    prepared = prepared_of(tmp_path, with_pv(base, "a", "lv.1.4", 1, 0.23))
    xf = the_transformer(prepared.model)
    r = solve(prepared, "current", 100e3, 1.0)
    rows = thermal_rows(xf)
    loading = rows.loading(local(xf, r.v), "current")
    n_ph, w = xf.n_conductors - 1, xf.n_terminals
    winding = np.r_[np.tile(np.arange(w), n_ph), np.zeros(int((~rows.is_coil).sum()), int)]
    assert loading[winding == 0].max() == pytest.approx(1.0, abs=1e-6)
    assert loading[winding == 1].max() == pytest.approx(0.6, rel=0.05)
    assert 40e3 < r.pv_p_w[0] < 60e3
