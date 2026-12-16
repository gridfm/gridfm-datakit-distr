"""PV units on a catalog network."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import PV, GenerationConfig, SyntheticLoads, Variants
from gridfm_datakit_distr.engine.setpoints import setpoint_report
from gridfm_datakit_distr.extract.injections import injections
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.scenarios.der import PVOutputs, pv_units
from gridfm_datakit_distr.scenarios.profiles import SyntheticProvider
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop, droop_check, stored_pv
from gridfm_datakit_distr.validate.residual import residual
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets

pytestmark = [pytest.mark.conformance, pytest.mark.network_data]

SPEC = PV.model_validate(
    {"penetration": 0.5, "kwp": {"distribution": "uniform", "low": 2.0, "high": 6.0}}
)


@pytest.mark.parametrize(
    "network_id", ["csiro_enwl/n01_f1", pytest.param("edp/rural", marks=pytest.mark.slow)]
)
def test_pv_units_deliver_their_sampled_outputs(
    network_master: Callable[[str], Path], network_id: str
) -> None:
    network_master(network_id)
    network = load_catalog().network(network_id)
    variants = Variants.model_validate({"n_variants": 2, "phase_reallocation_fraction": 0.2})
    targets = collect_targets(prepare_network(network))
    results = [
        generate_variant(network, targets, VariantSpec(variants, pv=SPEC), 11, k)
        for k in range(variants.n_variants)
    ]
    for r in results:
        assert r.status == "ok", r.failures
        assert r.perturbation is not None
        assert r.model is not None
        n_customers = sum(e.element_class == "load" for e in r.model.elements)
        assert 0.35 < len(r.perturbation.pv_kwp) / n_customers < 0.65

    r = results[0]
    assert r.perturbation is not None
    fleet = PVOutputs(pv_units(r.perturbation, SPEC), SPEC, r.perturbation.pv_latitude)
    prepared = prepare_network(network, variant_id=r.variant_id, edits=r.script)
    loads = SyntheticProvider(customers_of(prepared), SyntheticLoads()).draw(11, 0, 0, 0)
    pv = fleet.draw(11, 0, 0, 0, time_s=12 * 3600)
    ctx = prepared.ctx
    for c, p_w, q_var in zip(customers_of(prepared), loads.p_w, loads.q_var, strict=True):
        ctx.command(f"Edit {c.element} kW={float(p_w) / 1e3!r} kvar={float(q_var) / 1e3!r}")
    for u, p_w, q_var in zip(fleet.units, pv.p_w, pv.q_var, strict=True):
        ctx.command(f"Edit {u.generator} kW={float(p_w) / 1e3!r} kvar={float(q_var) / 1e3!r}")
    assert ctx.solve().converged
    assert setpoint_report(ctx).passes()  # every load and PV unit at its sampled setpoint
    r2 = residual(
        prepared.model, ctx.ynode_voltages(), injections(ctx, prepared.model), tolerance=1e-10
    )
    assert r2.passes()
    delivered = 0.0
    for u in fleet.units:
        ctx.api.Circuit.SetActiveElement(u.generator)
        delivered -= float(np.asarray(ctx.api.CktElement.Powers())[0::2].sum()) * 1e3
    assert delivered == pytest.approx(pv.p_w.sum(), rel=1e-9)
    assert pv.p_w.sum() > 0


def test_volt_var_and_volt_watt_on_a_four_wire_feeder(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    """The same draws without and with volt-var and volt-watt: the controls settle in every
    scenario, take the PV terminals' highest voltage down, and the stored labels hold from the
    tables alone (closed loop, and setpoints on their curves at the stored voltages)."""
    network_id = "csiro_enwl/n01_f1"
    network_master(network_id)
    base: dict[str, Any] = {
        "dataset_name": "vv",
        "networks": {"include": [network_id]},
        "variants": {"n_variants": 1},
        "pv": {"penetration": 0.8, "kwp": {"distribution": "uniform", "low": 3.0, "high": 10.0}},
        "scenarios": {
            "n_scenarios_per_variant": 24,
            "source_voltage_pu": {"distribution": "uniform", "low": 1.0, "high": 1.06},
        },
        "settings": {"seed": 7, "num_processes": 1},
    }
    on_pv = {**base["pv"], "reactive": {"mode": "volt_var"}, "volt_watt": {}}
    readers = {}
    for name, cfg in (("off", base), ("on", {**base, "pv": on_pv})):
        generate(GenerationConfig.model_validate(cfg), tmp_path / name)
        readers[name] = DatasetReader(tmp_path / name)
    off, on = readers["off"], readers["on"]
    ids = [m["scenario_id"] for m in on.meta.to_pylist()]
    assert {m["pf_status"] for m in on.meta.to_pylist()} == {"converged"}
    highest: dict[str, list[float]] = {"off": [], "on": []}
    residuals = []
    for a, b in zip(off.scenarios(ids), on.scenarios(ids), strict=True):
        assert a.v is not None
        assert b.v is not None
        assert closed_loop(b).max_dv_pu < 1e-6
        check = droop_check(on, b)
        residuals.append(check.residual)
        assert check.max_dv_pu < 1e-6
        control = stored_pv(on, b).control  # the same units measure both runs
        highest["off"].append(float(control.measured_pu(a.v).max()))
        highest["on"].append(float(control.measured_pu(b.v).max()))
    assert max(residuals) < 1e-4
    v_off, v_on = np.array(highest["off"]), np.array(highest["on"])
    assert v_off.max() > 1.12  # PV pushes this feeder far over 1.10 pu...
    assert v_on.max() < 1.11  # ...the controls hold it near volt-watt's v2
    assert np.all(v_on <= v_off + 0.03)
    der = read_table(tmp_path / "on" / "scenarios" / "der").to_pydict()
    p, q, avail, rated = (np.array(der[c]) for c in ("p_w", "q_var", "p_avail_w", "s_rated_va"))
    assert np.all(p <= np.minimum(avail, rated) * (1 + 1e-6))  # p_avail_w keeps what was available
    assert (p < np.minimum(avail, rated) - 1.0).any()  # curtailed
    assert (q < -1.0).any()  # absorbing
