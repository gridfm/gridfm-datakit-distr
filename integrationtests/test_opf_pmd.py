"""Cross-check of the OPF against PowerModelsDistribution (IVREN) on small CSIRO feeders, with the
PV reactive power free within a bound (Julia; run with DISTR_RUN_JULIA=1).

Both solve the same problem: PMD's model of the feeder, read by its own parser, whose source is a
four-conductor source with the phase impedances repeated on the neutral; the own formulation is
given that source. PV units at every fourth load, reactive power free within ±44 % of their peak
power (PMD's generator bounds; no capability circle on either side), phase-to-neutral voltages
within 216.2 to 253.0 V, cost `economic` without tie-break, the source's power behind its
impedance as PMD's reference generator's (``source_power_at="ideal"``), storage without reactive
power. The objectives must agree within 1e-6 relative.

The same check runs with each of three options on, then with all three: storage units at every
eighth load at fixed set-points, half discharging and half charging (PMD: generators with
``pmin = pmax`` and no cost); a weaker upstream grid (``variants.source_impedance_scale``: the
source's sequence impedances times :data:`SOURCE_SCALE`, given to both through the same OpenDSS
command); a negative-sequence source voltage (PMD: the ideal voltages of its virtual source bus
set to the own :func:`scenario_e`).
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.source import Source, scenario_e
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.compile import compile_network
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.opf.problem import SOLVED, OPFProblem, OPFResult, economic
from gridfm_datakit_distr.variants.targets import collect_targets

pytestmark = [pytest.mark.julia, pytest.mark.network_data, pytest.mark.slow]

PV_KW = 30.0
Q_FRACTION = 0.44
BESS_KW = 5.0
U2, U2_ANGLE_RAD = 0.02, 1.1
SOURCE_SCALE = 10.0
"""Factor on the CSIRO sources' impedance: from about 72 MVA of short-circuit power to 7.2."""
REL_TOL = 1e-6
JULIA = r"""
function opf_pmd(path::String, vmin_kv::Float64, vmax_kv::Float64, qmax::Float64,
                 bess_names, bess_kw, source_vm, source_va)
    PMD = PowerModelsDistribution
    eng = PMD.parse_file(path; transformations=[PMD.transform_loops!])
    eng["settings"]["sbase_default"] = 1.0
    vbase = first(values(eng["settings"]["vbases_default"]))
    PMD.add_bus_pn_pp_ng_vbounds!(eng, [1, 2, 3], 4;
                                  pn_lb_pu=vmin_kv / vbase, pn_ub_pu=vmax_kv / vbase)
    math = PMD.transform_data_model(eng; kron_reduce=false, phase_project=false)
    bess = Dict(string(name) => Float64(p) for (name, p) in zip(bess_names, bess_kw))
    for (_, gen) in math["gen"]
        if startswith(gen["name"], "pv_")
            gen["cost"] = [0.0, 0.0]
            gen["qmin"] = fill(-qmax, length(gen["qmin"]))
            gen["qmax"] = fill(qmax, length(gen["qmax"]))
        elseif haskey(bess, gen["name"])  # fixed at its set-point (kW, discharging positive)
            gen["cost"] = [0.0, 0.0]
            p = bess[gen["name"]] / length(gen["pmax"])
            gen["pmin"] = fill(p, length(gen["pmax"]))
            gen["pmax"] = fill(p, length(gen["pmax"]))
            gen["qmin"] = zeros(length(gen["qmin"]))
            gen["qmax"] = zeros(length(gen["qmax"]))
        else
            gen["cost"] = [1.0, 0.0]
        end
    end
    if !isempty(source_vm)  # the ideal voltages of the source's phases (pu, rad)
        bus = only(b for (_, b) in math["bus"] if b["name"] == "_virtual_bus.voltage_source.source")
        for k in 1:3  # the reference bus is held at vm, va and bounded by vmin, vmax
            bus["vm"][k] = bus["vmin"][k] = bus["vmax"][k] = source_vm[k]
            bus["va"][k] = source_va[k]
        end
    end
    PMD.add_start_voltage!(math; coordinates=:rectangular, epsilon=0)
    opt = JuMP.optimizer_with_attributes(Ipopt.Optimizer, "print_level" => 0, "tol" => 1e-9,
                                        "max_iter" => 3000, "max_cpu_time" => 300.0)
    pm = PMD.instantiate_mc_model(math, PMD.IVRENPowerModel, PMD.build_mc_opf)
    res = PMD._IM.optimize_model!(pm; optimizer=opt)
    return string(res["termination_status"]), res["objective"]
end
"""


def pv_loads(network_id: str) -> list[tuple[str, str]]:
    """(load, bus spec) of every fourth load in definition order, read from the engine."""
    ctx = DssContext.new()
    compile_network(ctx, load_catalog().network(network_id))
    out = []
    for k, name in enumerate(ctx.api.Loads.AllNames(), start=1):
        if k % 4 == 0:
            ctx.activate_element(f"Load.{name}")
            out.append((name, str(ctx.api.CktElement.BusNames()[0])))
    return out


def pmd_source(source: Source, model: object) -> Source:
    """PMD's source: the 3x3 impedance repeated on a fourth conductor to the source bus's neutral,
    with E = 0 on it."""
    z3 = np.linalg.inv(source.y_s)
    zs, zm = z3[0, 0], z3[0, 1]
    z4 = zm + (zs - zm) * np.eye(4)
    nodes = model.nodes  # type: ignore[attr-defined]
    bus = nodes[int(source.nodes[0])].bus
    (neutral,) = [n.idx for n in nodes if n.bus == bus and n.conductor == "n"]
    return Source(
        nodes=np.r_[source.nodes, neutral].astype(np.int64),
        y_s=np.linalg.inv(z4),
        e_v=np.r_[source.e_v, 0.0],
    )


def source_commands(network_id: str) -> list[str]:
    """The edit giving the network's source :data:`SOURCE_SCALE` times its impedance."""
    source = collect_targets(prepare_network(load_catalog().network(network_id))).source
    assert source is not None
    return [source.edit(SOURCE_SCALE)]


def without_short_circuit_levels(dss: str) -> str:
    """``dss`` without the circuit's ISC3, ISC1, MVAsc3 and MVAsc1: PMD's parser lets them take
    precedence over a later ``Edit`` of Z1, Z2 and Z0 (OpenDSS takes the last one given)."""
    drop = re.compile(r"\s+(?:isc|mvasc)[13]=\S+", re.IGNORECASE)
    circuit = re.compile(r"^new circuit\..*$", re.IGNORECASE | re.MULTILINE)
    return circuit.sub(lambda m: drop.sub("", m[0]), dss)


def cross_check(
    julia: object,
    master: Path,
    network_id: str,
    tmp_path: Path,
    *,
    storage: bool = False,
    source_impedance: bool = False,
    u2: float = 0.0,
) -> tuple[float, Callable[[float], OPFResult]]:
    """PMD's objective (W) on the feeder with the options on, and the own solve of the same
    problem at a negative-sequence ratio of the source (``U2_ANGLE_RAD``)."""
    loads = pv_loads(network_id)
    commands = [
        f"New Generator.pv_{name} Bus1={bus} Phases=1 kV=0.23 kW={PV_KW} kvar=0 Model=1 "
        "vminpu=0.6 vmaxpu=1.5"
        for name, bus in loads
    ]
    bess_kw = {}
    if storage:  # every eighth load, alternately discharging and charging
        for j, (name, bus) in enumerate(loads[1::2]):
            bess_kw[f"bess_{name}"] = BESS_KW if j % 2 == 0 else -BESS_KW
            commands.append(
                f"New Generator.bess_{name} Bus1={bus} Phases=1 kV=0.23 kW=0 kvar=0 Model=1 "
                "vminpu=0.6 vmaxpu=1.5"
            )
    dss = master.read_text()
    if source_impedance:
        commands += source_commands(network_id)
        dss = without_short_circuit_levels(dss)
    copy = tmp_path / "feeder"
    shutil.copytree(master.parent, copy)
    (copy / "master_pv.dss").write_text(dss + "\n" + "\n".join(commands) + "\n", encoding="utf-8")

    prepared = prepare_network(load_catalog().network(network_id), edits=commands)
    model = prepared.model
    source = read_source(prepared.ctx, model)
    vm = va = np.zeros(0)
    if u2:
        e = scenario_e(source.e_v, 1.0, u2, U2_ANGLE_RAD)
        vm, va = np.abs(e) / np.abs(source.e_v), np.angle(e)
    pmd = julia.opf_pmd  # type: ignore[attr-defined]
    status, objective_kw = pmd(
        str(copy / "master_pv.dss"), 0.2162, 0.253, Q_FRACTION * PV_KW,
        list(bess_kw), np.array(list(bess_kw.values()), dtype=np.float64), vm, va,
    )  # fmt: skip
    # PMD's IVREN model can stall just above tol=1e-9 on ill-conditioned feeders (still within
    # Ipopt's 1e-6 acceptable level); the objective agreement check below still guards accuracy.
    assert str(status) in {"LOCALLY_SOLVED", "ALMOST_LOCALLY_SOLVED"}

    # PMD's cost is its reference generator's power, at the ideal voltages behind the source;
    # its transformer bound is on apparent power, as the coils' share of the rating here
    problem = OPFProblem(model, pmd_source(source, model), 0.94, 1.10, source_power_at="ideal",
                         trafo_thermal_mode="power")  # fmt: skip
    customers = customers_of(prepared)
    assert problem.load_names == tuple(c.element for c in customers)
    bess_w = [bess_kw[name.split(".", 1)[1].lower()] * 1e3 for name in problem.bess_names]
    n = len(problem.pv_names)

    def own(source_u2: float) -> OPFResult:
        return problem.solve(
            source_v_pu=1.0,
            load_p_w=[c.p_w for c in customers],
            load_q_var=[c.q_var for c in customers],
            pv_p_avail_w=[PV_KW * 1e3] * n,
            pv_s_rated_va=[1e9] * n,  # no capability circle: PMD's IVREN generators have none
            costs=economic(n, n_bess=len(bess_w)),  # linear: no tie-break, as PMD's
            pv_q_max_var=[Q_FRACTION * PV_KW * 1e3] * n,
            bess_p_w=bess_w,  # no bess_q_max_var: q = 0, as PMD's qmin = qmax = 0
            source_u2=source_u2,
            source_u2_angle_rad=U2_ANGLE_RAD,
        )

    return float(objective_kw) * 1e3, own


def agrees(objective: float, reference: float) -> bool:
    return abs(objective - reference) <= REL_TOL * max(abs(reference), 1e3)


@pytest.fixture(scope="module")
def julia() -> object:
    from integrationtests.julia_env import load_packages

    jl = load_packages()
    jl.PowerModelsDistribution.silence_b()
    jl.seval("import JuMP")
    jl.seval(JULIA)
    return jl


@pytest.mark.parametrize(
    "network_id",
    [
        "csiro_enwl/n14_f6",
        "csiro_enwl/n05_f8",
        # with the reactive power free the two solvers stop at different local optima here: the
        # own objective is 2.2 kW (6.0e-3 relative) below PMD's, curtailing 21.1 kW against 24.0
        # (measured 2026-11-17; with the reactive power at zero they agreed to 1.6e-9)
        pytest.param(
            "csiro_enwl/n21_f3", marks=pytest.mark.xfail(strict=True, reason="local optima")
        ),
    ],
)
def test_the_own_opf_matches_pmd_with_free_reactive_power(
    julia: object, network_master: Callable[[str], Path], network_id: str, tmp_path: Path
) -> None:
    reference, own = cross_check(julia, network_master(network_id), network_id, tmp_path)
    result = own(0.0)
    assert result.status == SOLVED
    assert agrees(result.objective, reference)


OPTIONS: dict[str, dict[str, Any]] = {
    "storage": {"storage": True},
    "source_impedance": {"source_impedance": True},
    "unbalance": {"u2": U2},
    "combined": {"storage": True, "source_impedance": True, "u2": U2},
}


@pytest.mark.parametrize("case", list(OPTIONS))
@pytest.mark.parametrize("network_id", ["csiro_enwl/n14_f6", "csiro_enwl/n05_f8"])
def test_the_own_opf_matches_pmd_with_storage_source_impedance_and_unbalance(
    julia: object,
    network_master: Callable[[str], Path],
    network_id: str,
    case: str,
    tmp_path: Path,
) -> None:
    options = OPTIONS[case]
    master = network_master(network_id)
    reference, own = cross_check(julia, master, network_id, tmp_path, **options)
    u2 = float(options.get("u2", 0.0))
    result = own(u2)
    assert result.status == SOLVED
    assert agrees(result.objective, reference)
    if u2:  # the negative sequence moves the optimum, so both solvers saw it
        balanced = own(0.0)
        assert balanced.status == SOLVED
        assert not agrees(balanced.objective, reference)
