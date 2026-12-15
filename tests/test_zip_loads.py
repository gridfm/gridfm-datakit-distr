"""ZIP loads (``loads.zip``): the config, OpenDSS's model 8 on every connection, the set-point
check, the stored weights, the closed loop and the Kron view, the OPF's ZIP rows and labels, and
the positive-sequence view."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp
from pydantic import ValidationError

from gridfm_datakit_distr.config.schema import GenerationConfig, LoadZIP
from gridfm_datakit_distr.config.value_spec import Uniform
from gridfm_datakit_distr.engine.context import DssContext, complex_from_interleaved
from gridfm_datakit_distr.engine.setpoints import setpoint_report
from gridfm_datakit_distr.extract.extract_electrical import load_zips
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.normalize.loads import normalize_loads
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop, fixed_point
from gridfm_datakit_distr.views.kron import kron_solve
from tests.circuits import LATERAL, OPF_DEVICES, SPLIT_PHASE, VARIANT_FEEDER, write_circuit

SQRT3 = math.sqrt(3.0)
# Every load connection: MV delta, MV three-wire wye, MV phase to ground, LV four-wire wye on
# three and two phases, phase to neutral, delta and phase to phase (OPF_DEVICES without its PV),
# and the 120 V and 240 V loads of a split-phase service.
DEVICES = {
    "master.dss": "\n".join(
        row
        for row in OPF_DEVICES["master.dss"].splitlines()
        if "Generator" not in row and not row.startswith("~ vminpu")
    ).replace(
        "New Load.mvphase",
        "New Load.mvwye bus1=mv2.1.2.3 phases=3 kV=11 kW=40 kvar=10 model=1\nNew Load.mvphase",
    )
    + "\n"
}
CIRCUITS = {"devices": DEVICES, "split": SPLIT_PHASE}
V_RATED = {  # OpenDSS's VBase of model 8 (V): kV, over √3 for a wye of two or three phases
    "Load.mvdelta": 11e3, "Load.mvwye": 11e3 / SQRT3, "Load.mvphase": 6351.0,
    "Load.wye3": 400 / SQRT3, "Load.wye2": 400 / SQRT3, "Load.house": 230.0,
    "Load.delta3": 400.0, "Load.pp": 400.0, "Load.l120": 120.0, "Load.l240": 240.0,
    "Load.h1": 230.0, "Load.h2": 230.0, "Load.h3": 230.0, "Load.h4": 230.0, "Load.h5": 230.0,
    "Load.l3": 11e3 / SQRT3, "Load.l1": 6351.0,
}  # fmt: skip
MIXES = {  # (z_p, i_p, p_p, z_q, i_q, p_q)
    "z": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "i": (0.0, 1.0, 0.0, 0.0, 1.0, 0.0),
    "p": (0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
    "mixed": (0.3, 0.5, 0.2, 0.6, 0.1, 0.3),
}


def loads_of(files: dict[str, str]) -> list[str]:
    return [f"Load.{name}" for name in re.findall(r"New Load\.(\w+)", files["master.dss"])]


def zip_edit(load: str, w: tuple[float, ...]) -> str:
    return f"Edit {load} model=8 zipv=[{' '.join(map(repr, w))} 0]"


# ------------------------------------------------------------------------------------- config


def base_config(**sections: Any) -> dict[str, Any]:
    return {
        "dataset_name": "z",
        "networks": {"include": ["t/*"]},
        "scenarios": {"n_scenarios_per_variant": 3},
        "settings": {"seed": 3, "num_processes": 1},
        **sections,
    }


def test_the_zip_section_is_optional_and_its_shares_are_checked() -> None:
    assert GenerationConfig.model_validate(base_config()).loads.zip is None
    default = GenerationConfig.model_validate(base_config(loads={"zip": {}})).loads.zip
    assert default == LoadZIP()
    shares = (default.z_p, default.i_p, default.z_q, default.i_q)
    assert shares == (Uniform(0.0, 0.5),) * 4
    pure = {"z_p": 1.0, "i_p": 0.0, "z_q": 0.0, "i_q": 1.0}
    assert GenerationConfig.model_validate(base_config(loads={"zip": pure})).loads.zip
    loadshapes = {"provider": "network_loadshapes", "zip": {}}
    assert GenerationConfig.model_validate(base_config(loads=loadshapes)).loads.zip == default
    too_much = {"z_p": 0.6, "i_p": {"distribution": "uniform", "low": 0.0, "high": 0.5}}
    with pytest.raises(ValidationError, match=r"z_p \+ i_p reaches 1\.1"):
        GenerationConfig.model_validate(base_config(loads={"zip": too_much}))
    with pytest.raises(ValidationError, match="i_q"):
        GenerationConfig.model_validate(base_config(loads={"zip": {"i_q": -0.1}}))


# ------------------------------------------------------------- OpenDSS's model 8, set-point check


@pytest.mark.parametrize("mix", sorted(MIXES))
@pytest.mark.parametrize("circuit", sorted(CIRCUITS))
def test_model_8_draws_the_zip_polynomial_on_every_connection(
    tmp_path: Path, circuit: str, mix: str
) -> None:
    """Per branch (wye: phase to the last conductor; delta: to the next one) OpenDSS draws
    ``(P0/n)(z_p r^2 + i_p r + p_p) + j(Q0/n)(...)``, ``r = |V| / VBase``; extraction reads the
    weights and VBase back, and the set-point check accepts every load."""
    files, w = CIRCUITS[circuit], MIXES[mix]
    names = loads_of(files)
    write_circuit(tmp_path / "src", files)
    prepared = prepare_network(
        Network(id="t/z", source="src", master="master.dss"),
        root=tmp_path,
        edits=[zip_edit(n, w) for n in names],
    )
    zips = {e.name: e.zip for e in prepared.model.elements if e.zip is not None}
    assert sorted(zips) == sorted(names)
    assert load_zips(prepared.ctx) == {n.lower(): z for n, z in zips.items()}  # release 2.2.0's
    for name, z in zips.items():
        assert z.weights == w
        assert z.v_rated_v == pytest.approx(V_RATED[name], rel=1e-12)
    ctx = prepared.ctx
    ctx.command("Edit Vsource.source pu=1.04")  # away from 1 pu: Z, I and P differ
    ctx.set_options(tolerance=1e-12, max_iterations=500)
    assert ctx.solve().converged
    spread = 0.0
    for name in names:
        ctx.activate_element(name)
        v = complex_from_interleaved(ctx.api.CktElement.Voltages())
        s = complex_from_interleaved(ctx.api.CktElement.Powers()).sum() * 1e3
        n = ctx.api.CktElement.NumPhases()
        ctx.api.Loads.Name(name.split(".", 1)[1])
        s0 = complex(ctx.api.Loads.kW(), ctx.api.Loads.kvar()) * 1e3 / n
        k = np.arange(n)
        dv = v[k] - (v[(k + 1) % v.size] if ctx.api.Loads.IsDelta() else v[-1])
        r = np.abs(dv) / V_RATED[name]
        spread = max(spread, float(np.max(np.abs(r - 1))))
        fp, fq = w[0] * r**2 + w[1] * r + w[2], w[3] * r**2 + w[4] * r + w[5]
        expected = (s0.real * fp + 1j * s0.imag * fq).sum()
        assert abs(s - expected) <= 1e-8 * abs(s0) * n, (name, s, expected)
    assert spread > 0.02
    report = setpoint_report(ctx)
    assert report.passes()
    assert report.n_checked == len(names)
    assert report.max_rel < 1e-8


def test_the_setpoint_check_catches_the_switch_outside_the_window(tmp_path: Path) -> None:
    """Outside ``[vminpu, vmaxpu]`` OpenDSS draws a model-8 load as a constant impedance: off its
    ZIP set-point, unless the load is a pure impedance already (the same draw)."""
    ctx = DssContext.new()
    ctx.load(write_circuit(tmp_path, LATERAL))
    ctx.set_options(tolerance=1e-10, max_iterations=200)
    normalize_loads(ctx, vminpu=0.9, vmaxpu=1.05)
    ctx.command(zip_edit("Load.l3", MIXES["mixed"]))
    ctx.command(zip_edit("Load.l1", MIXES["z"]))
    for source_pu, off in ((1.02, ()), (1.10, ("Load.l3",)), (0.85, ("Load.l3",))):
        ctx.command(f"Edit Vsource.source pu={source_pu}")
        assert ctx.solve().converged
        report = setpoint_report(ctx)
        assert (report.n_checked, report.off) == (2, off), source_pu
        assert report.passes() == (not off)


# ------------------------------------------------------------------------- generated datasets


def zip_catalog(root: Path) -> Catalog:
    """Every load connection (``t/devices``, ``t/split``), movable four-wire loads
    (``t/feeder``) and a three-wire feeder without neutral (``t/lateral``)."""
    circuits = {"devices": DEVICES, "split": SPLIT_PHASE, "feeder": VARIANT_FEEDER,
                "lateral": LATERAL}  # fmt: skip
    for name, files in circuits.items():
        write_circuit(root / "src" / name, files)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    networks = {
        f"t/{name}": Network(id=f"t/{name}", source="src", master=f"{name}/master.dss")
        for name in circuits
    }
    return Catalog(sources={"src": source}, networks=networks)


def fixed(w: tuple[float, ...]) -> dict[str, float]:
    return {"z_p": w[0], "i_p": w[1], "z_q": w[3], "i_q": w[4]}


SOURCE_PU = {"distribution": "uniform", "low": 0.96, "high": 1.05}  # Z, I and P differ
ZIP_CONFIGS = {"z": fixed(MIXES["z"]), "i": fixed(MIXES["i"]), "p": fixed(MIXES["p"]),
               "drawn": {}}  # fmt: skip


@pytest.fixture(scope="module", params=sorted(ZIP_CONFIGS))
def zip_dataset(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Path]:
    """(mix, dataset): every network of :func:`zip_catalog` with its loads at ``mix``."""
    root = tmp_path_factory.mktemp(f"zip_{request.param}")
    cfg = GenerationConfig.model_validate(
        base_config(
            loads={"zip": ZIP_CONFIGS[request.param]},
            variants={"n_variants": 1},
            pv={"penetration": 0.5},
            scenarios={"n_scenarios_per_variant": 3, "source_voltage_pu": SOURCE_PU},
        )
    )
    generate(cfg, root / "out", catalog=zip_catalog(root), root=root)
    return request.param, root / "out"


def test_the_dataset_stores_the_drawn_weights(zip_dataset: tuple[str, Path]) -> None:
    """Every power flow converged at its ZIP set-points; ``variants/elements`` stores each load's
    weights (those of the perturbation) and VBase, null for the other elements."""
    mix, out = zip_dataset
    reader = DatasetReader(out)
    assert set(reader.meta.column("pf_status").to_pylist()) == {"converged"}
    elements = pq.read_table(out / "variants" / "elements")
    schema.check_schema(elements, schema.ELEMENTS, "variants/elements")
    perturbations = {
        r["variant_id"]: json.loads(r["perturbation"])
        for r in pq.read_table(out / "variants" / "variants").to_pylist()
    }
    n_loads = 0
    for row in elements.to_pylist():
        w = tuple(row[c] for c in schema.ZIP_COLUMNS[1:])  # the first is VBase
        if row["element_class"] != "load" or not row["enabled"]:
            assert row["load_v_rated_v"] is None
            assert w == (None,) * 6
            continue
        n_loads += 1
        assert row["load_v_rated_v"] == pytest.approx(V_RATED[row["name"]], rel=1e-12)
        assert w == tuple(perturbations[row["variant_id"]]["load_zip"][row["name"]])
        assert w[2] == pytest.approx(1 - w[0] - w[1], abs=1e-15)
        assert w[5] == pytest.approx(1 - w[3] - w[4], abs=1e-15)
        if mix in MIXES:
            assert w == MIXES[mix]
        else:
            assert all(0 <= x < 0.5 for x in (w[0], w[1], w[3], w[4]))
    assert n_loads == 18


def test_the_closed_loop_and_the_kron_view_reproduce_zip_loads(
    zip_dataset: tuple[str, Path],
) -> None:
    """The fixed point with the stored ZIP weights reproduces OpenDSS's voltages; the Kron view
    equals the full model at its limit of neutrals bonded to ground, and the stored voltages
    without neutral."""
    reader = DatasetReader(zip_dataset[1])
    ids = reader.meta.column("scenario_id").to_pylist()
    seen = set()
    for sc in reader.scenarios(ids):
        assert sc.variant.zip
        assert closed_loop(sc).max_dv_pu < 1e-6, sc.scenario_id
        k = kron_solve(sc)
        neutral = np.array([n.conductor == "n" for n in sc.variant.model.nodes])
        assert k.max_dv_pu is not None
        if not neutral.any():
            assert k.max_dv_pu < 1e-6
        else:
            assert sc.y_state is not None
            bonded = replace(sc, y_state=sc.y_state + sp.diags(np.where(neutral, 1e9, 0.0)))
            v, _ = fixed_point(bonded)
            assert np.max(np.abs(v[k.nodes] - k.v) / sc.variant.base_v[k.nodes]) < 1e-6
        seen.add((sc.variant.model.network_id, bool(neutral.any())))
    assert ("t/lateral", False) in seen
    assert ("t/feeder", True) in seen


def test_the_posseq_export_of_zip_loads_balances(
    zip_dataset: tuple[str, Path], tmp_path: Path
) -> None:
    from gridfm_datakit_distr.io import datakit_columns as datakit
    from gridfm_datakit_distr.views.posseq_export import export_posseq
    from tests.balance import power_balance

    networks = ["t/devices", "t/lateral"]
    results = export_posseq(zip_dataset[1], tmp_path / "export", networks=networks)
    for result in results:
        assert result.statuses == {"converged": 3}, result
        bus = pq.read_table(result.raw_dir / datakit.FILES["bus"])
        branch = pq.read_table(result.raw_dir / datakit.FILES["branch"])
        assert power_balance(bus, branch).max() < 1e-6  # MW, MVAr


def test_a_zip_load_at_the_source_bus_closes_the_posseq_balance(tmp_path: Path) -> None:
    """The equivalent demand of the source bus holds its ZIP load at its voltage: demands plus
    losses equal the source's power in the full model."""
    from gridfm_datakit_distr.model.extraction import build_plan
    from tests.balance import power_balance
    from tests.test_posseq import currents, datakit_of, runner_of, stored, view_of

    circuit = {"master.dss": VARIANT_FEEDER["master.dss"].replace(
        "New Load.h1", "New Load.mv bus1=mv.1.2.3 phases=3 kV=11 kW=60 kvar=20 model=1\n"
        "New Load.h1")}  # fmt: skip
    zip_cfg = {"zip": fixed(MIXES["mixed"])}
    scenarios = {"n_scenarios_per_variant": 3, "source_voltage_pu": 1.04}
    runner, cfg = runner_of(tmp_path, circuit, loads=zip_cfg, scenarios=scenarios)
    view = view_of(runner, cfg)
    assert view._source_customers
    realised = {e for g in view.backbone.groups for e in g.elements}
    plan = build_plan(runner.model)
    rows = np.isin(plan.element_idx, sorted(realised))
    pairs = []
    for s in range(3):
        o = runner.run(s)
        runner.ctx.activate_element("Vsource.source")
        supplied = -complex_from_interleaved(runner.ctx.api.CktElement.Powers())[:3].sum() * 1e3
        assert o.v is not None
        losses = ((plan.select @ o.v) * np.conj(currents(runner, o)))[rows].sum()
        so = stored(runner, o)
        assert view.demand(so).sum() + losses == pytest.approx(supplied, rel=1e-9)
        pairs.append((so, view.solve(so)))
    tables = datakit_of(view, pairs)
    assert power_balance(tables["bus"], tables["branch"]).max() < 1e-6 * view.s_base_va / 1e6


# -------------------------------------------------------------------------------------- OPF


@pytest.mark.parametrize("objective", ["import_cost", "loss_aware"])
def test_the_opf_derivatives_with_zip_rows_are_exact(tmp_path: Path, objective: Any) -> None:
    """The ZIP rows of every connection, each with its own weights, and the loss-aware
    objective's term in them: Jacobian and Hessian equal CasADi's AD."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.extract.source import read_source
    from gridfm_datakit_distr.model.pairs import unit_branches
    from gridfm_datakit_distr.opf.problem import OPFProblem
    from tests.test_opf_problem import EVERY_BLOCK, VMAX_PU, VMIN_PU, assert_exact_derivatives

    rng = np.random.default_rng(7)
    edits = []
    for name in loads_of(EVERY_BLOCK):
        z, i = rng.uniform(0, 0.5, 2), rng.uniform(0, 0.5, 2)
        w = (z[0], i[0], 1 - z[0] - i[0], z[1], i[1], 1 - z[1] - i[1])
        edits.append(zip_edit(name, tuple(map(float, w))))
    write_circuit(tmp_path / "src", EVERY_BLOCK)
    prepared = prepare_network(
        Network(id="t/d", source="src", master="master.dss"), root=tmp_path, edits=edits
    )
    problem = OPFProblem(prepared.model, read_source(prepared.ctx, prepared.model), VMIN_PU,
                         VMAX_PU, zip_objective=objective)  # fmt: skip
    model = prepared.model
    branches = sum(len(unit_branches(model, e) or ()) for e in model.elements if e.zip)
    assert problem._zip.size == branches == 14
    nc = 1 + problem._ng
    share = rng.uniform(0.01, 0.1, branches) + 1j * rng.uniform(0.0, 0.05, branches)
    par = problem.parameters(1.02, 0.02, 2.2, rng.uniform(0, 1, nc), rng.uniform(0.1, 1, nc),
                             share)  # fmt: skip
    assert_exact_derivatives(problem, par, rng)
    with pytest.raises(ValueError, match="zip_pu: expected 14 values"):
        problem.parameters(1.02, 0.0, None, np.zeros(nc), np.zeros(nc))


OPF_CONFIG: dict[str, Any] = {
    "dataset_name": "d",
    "networks": {"include": ["t/dg"]},
    "variants": {"n_variants": 1},
    "loads": {"zip": {}},
    "pv": {"penetration": 0.8, "reactive": {"mode": "uniform"}},
    "wind": {"penetration": 0.4},
    "storage": {"share": 0.5},
    "dg": {},
    "scenarios": {"n_scenarios_per_variant": 6},
    "opf": {"costs": {"preset": "sampled"}},
    "settings": {"seed": 5, "num_processes": 1},
}


def test_opf_labels_with_zip_loads_verify_and_evaluate(tmp_path: Path) -> None:
    """PV, wind, DG and storage with ZIP loads: every solved label passes the OpenDSS
    verification, and evaluates feasible from the stored tables as in OpenDSS."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.evaluation import evaluate_opf_scenario
    from gridfm_datakit_distr.evaluation.opf import OPFScenarioSpec, evaluate_opf_dispatch
    from gridfm_datakit_distr.extract.source import read_source
    from gridfm_datakit_distr.model.ids import split_scenario_id
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES, SOLVED
    from gridfm_datakit_distr.solve import executor
    from tests.circuits import dg_catalog

    cfg = GenerationConfig.model_validate(OPF_CONFIG)
    catalog, out = dg_catalog(tmp_path), tmp_path / "out"
    generate(cfg, out, catalog=catalog, root=tmp_path)
    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    rows = reader.rows("opf/opf_meta", ids, ["scenario_id", "opf_status", "verified",
                                             "verify_max_dv_pu"]).to_pylist()  # fmt: skip
    solved = [r for r in rows if r["opf_status"] == SOLVED]
    assert solved
    assert all(r["verified"] and r["verify_max_dv_pu"] < 1e-6 for r in solved), solved
    labelled = sorted(r["scenario_id"] for r in rows if r["opf_status"] in LABEL_STATUSES)
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    (job,) = executor.jobs_of(cfg, catalog)
    dg = reader.manifest.networks[0].get("dg") or {}
    job = replace(job, dg_kw=dg["p_max_w"] / 1e3 if dg.get("p_max_w") else None)
    try:
        runner = executor._slot(job, 0, cfg, tmp_path, "").runner
        assert runner is not None
        assert runner.wind is not None
        assert runner.wind.units
        for sc in reader.scenarios(labelled):
            assert sc.variant.zip
            assert runner.run(split_scenario_id(sc.scenario_id)[2]).state_id == sc.state_id
            spec = specs[sc.scenario_id]
            runner.ctx.api.Vsources.First()  # the stored (float32) source voltage
            runner.ctx.api.Vsources.PU(spec.source_v_pu)
            model = reader.state_model(sc)
            ref = evaluate_opf_dispatch(
                runner.ctx, model, read_source(runner.ctx, runner.model), spec, spec.label_dispatch
            )
            free = evaluate_opf_scenario(sc, spec, spec.label_dispatch, model_at_state=model)
            assert ref.feasible
            assert free.feasible
            for name in ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu"):
                assert abs(getattr(free, name) - getattr(ref, name)) < 1e-6, name
            assert free.objective_pred == pytest.approx(ref.objective_pred, rel=1e-5)
    finally:
        executor._init_worker(None)
