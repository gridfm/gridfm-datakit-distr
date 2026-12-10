"""The OPF problem on a CSIRO four-wire feeder with PV large enough to curtail, and on IEEE 37,
whose feeder floats behind its delta-delta substation, tied to ground by its cables only."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.ground import capacitive_zones, conventional_zones
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.compile import compile_network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf import problem as opf_problem
from gridfm_datakit_distr.opf.problem import (
    SOLVED,
    OPFProblem,
    OPFResult,
    economic,
    power_base,
)
from gridfm_datakit_distr.opf.support import LABEL_STATUSES, unsupported_reason
from gridfm_datakit_distr.opf.verify import TOLERANCE_PU, verify
from gridfm_datakit_distr.solve.executor import generate
from tests.test_opf_devices import ipopt_sees

pytestmark = [pytest.mark.network_data]

NETWORK = "csiro_enwl/n05_f8"
PV_KW = 30.0
"""A unit at every fourth load (definition order), single phase, unity power factor."""
VMIN_PU, VMAX_PU = 0.94, 1.10
"""Of the feeders' nominal 230 V: 216.2 to 253.0 V, the bounds of the reference case."""
OBJECTIVE_W = -194192.36617879625
"""Derived number: the objective this formulation reached on this case in the study that chose
it (Ipopt tol 1e-9, OpenDSS's source model), 13.0 % of the PV curtailed."""


def pv_edits(network_id: str) -> list[str]:
    ctx = DssContext.new()
    compile_network(ctx, load_catalog().network(network_id))
    edits = []
    for k, name in enumerate(ctx.api.Loads.AllNames(), start=1):
        if k % 4 == 0:
            ctx.activate_element(f"Load.{name}")
            bus = ctx.api.CktElement.BusNames()[0]
            edits.append(
                f"New Generator.pv_{name} Bus1={bus} Phases=1 kV=0.23 kW={PV_KW} kvar=0 "
                "Model=1 vminpu=0.6 vmaxpu=1.5"
            )
    return edits


def curtailing_case() -> tuple[PreparedNetwork, OPFProblem, OPFResult]:
    """The feeder with its PV at full output, solved (the scenario's power flow), and its OPF."""
    prepared = prepare_network(load_catalog().network(NETWORK), edits=pv_edits(NETWORK))
    assert prepared.solve.converged
    problem = OPFProblem(
        prepared.model, read_source(prepared.ctx, prepared.model), VMIN_PU, VMAX_PU
    )
    customers = customers_of(prepared)
    assert tuple(c.element for c in customers) == problem.load_names
    n_pv = len(problem.pv_names)
    result = problem.solve(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[PV_KW * 1e3] * n_pv,
        pv_s_rated_va=[PV_KW * 1e3] * n_pv,
        costs=economic(n_pv),
        pv_q_max_var=[0.0] * n_pv,  # unity power factor, as in the reference case
    )
    return prepared, problem, result


def test_the_objective_of_a_curtailing_case_is_reproduced(
    network_master: Callable[[str], Path],
) -> None:
    network_master(NETWORK)
    _, problem, result = curtailing_case()
    assert result.status == SOLVED
    assert abs(result.objective - OBJECTIVE_W) <= 1e-6 * abs(OBJECTIVE_W)
    curtailment = 1.0 - result.pv_p_w.sum() / (PV_KW * 1e3 * len(problem.pv_names))
    assert curtailment > 0.1


def test_the_dispatch_of_a_curtailing_case_verifies(network_master: Callable[[str], Path]) -> None:
    network_master(NETWORK)
    prepared, problem, result = curtailing_case()
    assert result.solved
    check = verify(prepared.ctx, prepared.model, problem.bounds, result)
    assert check.verified, check.reason
    assert check.max_dv_pu <= TOLERANCE_PU
    assert check.max_bound_excess_pu <= TOLERANCE_PU


# ------------------------------------------------- IEEE 37: a zone tied to ground by its cables

IEEE37_CONFIG: dict[str, Any] = {
    "dataset_name": "opf37",
    "networks": {"include": ["ieee37"]},
    "variants": {"n_variants": 1},
    "pv": {"penetration": 0.6, "kwp": {"distribution": "uniform", "low": 5.0, "high": 60.0}},
    "storage": {"share": 0.5},
    "dg": {"availability": {"distribution": "choice", "values": [0.0, 0.5, 1.0],
                            "weights": [0.3, 0.3, 0.4]}},
    "scenarios": {
        "n_scenarios_per_variant": 16,
        "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.02},
    },
    "opf": {"costs": {"preset": "sampled"}},
    "settings": {"seed": 7, "num_processes": 1},
}  # fmt: skip
"""PV, storage, DG out of service in some scenarios, an unbalanced source and drawn costs."""


def test_ieee37_is_covered_and_holds_its_common_mode(
    network_master: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behind the delta-delta substation the cables' capacitance ties 37 buses to ground: covered,
    its voltages to ground labels. With the zone's net-current row Ipopt sees its common-mode
    error from 1e-9 pu; with the KCL rows alone only from 2.6e-6 pu (rows of series admittances
    up to 7.8e4 pu, scaled down to 100), above the verification's 1e-6."""
    network_master("ieee37")
    prepared = prepare_network(load_catalog().network("ieee37"))
    model = prepared.model
    assert unsupported_reason(model) is None
    (zone,) = capacitive_zones(model)
    assert {"799", "799r", "701", "741"} <= {model.nodes[i].bus for i in zone}
    assert len(zone) == 111
    assert [{model.nodes[i].bus for i in z} for z in conventional_zones(model)] == [{"775"}]
    s_base = power_base([abs(complex(c.p_w, c.q_var)) for c in customers_of(prepared)])
    source = read_source(prepared.ctx, model)
    problem = OPFProblem(model, source, VMIN_PU, VMAX_PU, s_base_va=s_base)
    assert ipopt_sees(problem, zone) <= np.sqrt(2.0) * 1e-9
    monkeypatch.setattr(opf_problem, "_zone_rows", lambda a, *_: a)
    plain = OPFProblem(model, source, VMIN_PU, VMAX_PU, s_base_va=s_base)
    assert ipopt_sees(plain, zone) > TOLERANCE_PU


def test_ieee37_opf_labels_verify_and_evaluate(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    """Every class-A scenario gets a label, class B too unless no dispatch lifts the phase-to-
    ground voltages of bus 799 (the open-delta regulators' primary, in the zone: physical, not a
    DER's to move); every label verifies in OpenDSS, voltages to ground within 1e-6 pu, and
    is feasible in the closed-loop evaluation from the stored tables."""
    network_master("ieee37")
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(IEEE37_CONFIG), out)
    rows = read_table(out / "opf" / "opf_meta").to_pylist()
    assert len(rows) == 16
    labelled = [r for r in rows if r["opf_status"] in LABEL_STATUSES]
    assert {r["opf_class"] for r in labelled} == {"A", "B"}
    assert all(r["opf_status"] in LABEL_STATUSES for r in rows if r["opf_class"] == "A")
    others = {r["opf_status"] for r in rows if r["opf_status"] not in LABEL_STATUSES}
    assert others <= {"Infeasible_Problem_Detected"}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= TOLERANCE_PU for r in labelled)
    reader = DatasetReader(out)
    ids = sorted(r["scenario_id"] for r in labelled)
    specs = OPFScenarioSpec.from_dataset(reader, ids)
    for sc in reader.scenarios(ids):
        spec = specs[sc.scenario_id]
        e = evaluate_opf_scenario(sc, spec, spec.label_dispatch,
                                  model_at_state=reader.state_model(sc))  # fmt: skip
        assert e.feasible, (sc.scenario_id, e)
