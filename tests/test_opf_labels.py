"""OPF labels in ``generate`` on inline feeders (needs the ``opf`` extra)."""

from __future__ import annotations

import ast
import copy
import importlib
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import read_table
from gridfm_datakit_distr.opf.problem import SOLVED
from gridfm_datakit_distr.opf.support import is_opf_label, source_cost
from gridfm_datakit_distr.opf.verify import Verification
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.opf_labeller import (
    FIXED_FEASIBLE,
    LABEL_STATUSES,
    NO_FREE_VARIABLE,
    OPFLabeller,
    OPFRow,
)
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset, kcl_residual
from tests.circuits import OPF_LOADS, TWO_BUS, dg_catalog, write_circuit
from tests.circuits import opf_catalog as catalog
from tests.test_executor import same_dataset

CONFIG: dict[str, Any] = {
    "dataset_name": "opf",
    "networks": {"include": ["t/*"]},
    "variants": {
        "n_variants": 1,
        "line_length_scale": 1.0,
        "phase_reallocation_fraction": 0.0,
    },  # unperturbed, as before the defaults
    # the load scale these scenarios were chosen at, before the default was lowered and before
    # the per-variant load level
    "loads": {
        "global_scale": {"distribution": "uniform", "low": 0.2, "high": 1.2},
        "variant_scale": 1.0,
    },
    # inverters rated at their kWp: with headroom the reactive power alone clears the overvoltage.
    # The fixed latitude is an explicit choice of strong-PV states (at 10° N the clear sky near
    # noon stays close to kWp all year): the content assertions below (a class-B scenario with
    # curtailment, curtailing limits, one scenario moved by the neutral cap) need them at this
    # seed. The precision checks pass at seeds 0-10 with it.
    "pv": {
        "penetration": 1.0,
        "kwp": 30.0,
        "inverter_kva_per_kwp": 1.0,
        "cloudiness": 0.0,
        "latitude": 10,
    },
    "scenarios": {"n_scenarios_per_variant": 8},
    "opf": {},
    "settings": {"seed": 4, "chunk_size": 4, "num_processes": 1},
}


def config(**changes: Any) -> GenerationConfig:
    data = copy.deepcopy(CONFIG)
    for path, value in changes.items():
        node = data
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return GenerationConfig.model_validate(data)


def run_generate(root: Path, out: Path, data: dict[str, Any]) -> bool:
    """``generate`` in a fresh process; whether CasADi was imported in it. The solver's threads
    are not pinned: setting ``OPENBLAS_NUM_THREADS`` with CasADi loaded crashes OpenDSS contexts
    created in threads, and on this feeder pinned and free threads give the same tables bit for
    bit."""
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.config.schema import GenerationConfig\n"
        "from gridfm_datakit_distr.solve.executor import generate\n"
        "from tests.circuits import opf_catalog as catalog\n"
        "root, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "config = GenerationConfig.model_validate(json.loads(sys.argv[3]))\n"
        "generate(config, out, catalog=catalog(root), root=root)\n"
        "print('casadi' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(root), str(out), json.dumps(data)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1] == "True"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("opf_labels")
    out = root / "out"
    generate(config(), out, catalog=catalog(root), root=root)
    return out


def read(out: Path, table: str) -> Any:
    return read_table(out / table)


def test_the_labeller_module_exports_the_labeller_and_its_row() -> None:
    """The move target :mod:`gridfm_datakit_distr.solve.opf_labeller` exports the labeller, its
    row and the status constants the OPF tables are written from (the labelling orchestrates the
    runner, so it lives with the batch execution in ``solve/``)."""
    from gridfm_datakit_distr.solve import opf_labeller

    for name in ("OPFLabeller", "OPFRow", "LABEL_STATUSES", "FIXED_FEASIBLE", "NO_FREE_VARIABLE"):
        assert hasattr(opf_labeller, name), name
    assert isinstance(opf_labeller.OPFLabeller, type)
    assert isinstance(opf_labeller.OPFRow, type)


def test_the_old_opf_labels_path_resolves_to_the_same_module() -> None:
    """``gridfm_datakit_distr.opf.labels`` keeps working as a transparent alias: importing it
    returns the very module object of :mod:`gridfm_datakit_distr.solve.opf_labeller`, so existing
    imports and attribute patches (``monkeypatch.setattr(labels, "verify", ...)``) reach the
    labeller unchanged."""
    import gridfm_datakit_distr.opf.labels as shim
    from gridfm_datakit_distr.opf import labels as via_package
    from gridfm_datakit_distr.opf.labels import OPFRow as RowViaShim
    from gridfm_datakit_distr.solve import opf_labeller as real

    assert shim is real
    assert via_package is real
    assert sys.modules["gridfm_datakit_distr.opf.labels"] is real
    assert importlib.import_module("gridfm_datakit_distr.opf.labels") is real
    assert RowViaShim is OPFRow
    assert shim.LABEL_STATUSES is LABEL_STATUSES


def test_the_opf_package_has_no_static_import_of_solve() -> None:
    """The layering gate asserts zero cycles among the top-level packages, so ``opf/`` must not
    import ``solve/`` at all, not even under ``TYPE_CHECKING``. The alias in ``opf/labels.py``
    therefore resolves its target with a runtime :func:`importlib.import_module` call, which a
    scan of the import statements does not see."""
    import gridfm_datakit_distr.opf as opf_package

    root = Path(opf_package.__file__).parent
    solve = "gridfm_datakit_distr.solve"
    for path in sorted(root.rglob("*.py")):
        package = ["gridfm_datakit_distr", "opf", *path.relative_to(root).parts[:-1]]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level + 1] if node.level else []
                module = ".".join([*base, *([node.module] if node.module else [])])
                names = [module, *[f"{module}.{a.name}" for a in node.names]]
            else:
                continue
            for name in names:
                where = f"{path.relative_to(root)}:{node.lineno}"
                assert name != solve, f"{where} statically imports {name}"
                assert not name.startswith(f"{solve}."), f"{where} statically imports {name}"


def test_every_scenario_has_an_opf_row(dataset: Path) -> None:
    meta = read(dataset, "scenarios/scenario_meta")
    opf = read(dataset, "opf/opf_meta")
    assert sorted(opf.column("scenario_id").to_pylist()) == sorted(
        meta.column("scenario_id").to_pylist()
    )
    for name in ("opf/opf_meta", "opf/opf_der", "opf/opf_node_results"):
        for part in sorted((dataset / name).glob("part-*.parquet")):
            schema.check_schema(pq.read_table(part), schema.SCENARIO_TABLES[name], name)


def test_the_slice_feeder_is_solved_and_verified(dataset: Path) -> None:
    meta = read(dataset, "scenarios/scenario_meta")
    lv = set(pc.filter(meta, pc.equal(meta["network_id"], "t/lv"))["scenario_id"].to_pylist())
    opf = read(dataset, "opf/opf_meta").to_pylist()
    rows = [r for r in opf if r["scenario_id"] in lv]
    assert rows
    assert {r["opf_status"] for r in rows} == {SOLVED, FIXED_FEASIBLE}  # the night: nothing free
    assert all(r["verified"] and r["verify_reason"] is None for r in rows)
    assert all(r["verify_max_dv_pu"] <= 1e-6 for r in rows)
    assert all((r["cost_preset"], r["source_c1"], r["source_c2"]) == ("economic", 1.0, 0.0)
               for r in rows)  # fmt: skip
    assert {r["opf_class"] for r in rows} == {"A", "B"}
    assert any(r["opf_class"] == "B" and r["curtailment_w"] > 1.0 for r in rows)
    mine = pa.array(sorted(lv), pa.int64())
    der = read(dataset, "opf/opf_der")
    der = der.filter(pc.is_in(der["scenario_id"], mine))
    assert der.num_rows == 3 * len(rows)  # one PV unit per customer
    assert set(der.column("c1").to_pylist()) == {0.0}
    # the tie-break 1e-4 / S of the inverters rated 30 kVA, which splits co-located units
    assert set(der.column("c2").to_pylist()) == {1e-4 / 30e3}
    nodes = read(dataset, "opf/opf_node_results")
    assert nodes.filter(pc.is_in(nodes["scenario_id"], mine)).num_rows == 12 * len(rows)
    assert "casadi" in Manifest.load(dataset).versions  # the dataset's, not per scenario


def test_a_network_with_a_transformer_is_solved_and_verified(dataset: Path) -> None:
    meta = read(dataset, "scenarios/scenario_meta")
    mvlv = set(pc.filter(meta, pc.equal(meta["network_id"], "t/mvlv"))["scenario_id"].to_pylist())
    rows = [r for r in read(dataset, "opf/opf_meta").to_pylist() if r["scenario_id"] in mvlv]
    assert len(rows) == len(mvlv) == 8
    assert {r["opf_status"] for r in rows} <= LABEL_STATUSES
    assert all(r["verified"] for r in rows)


def test_a_network_outside_the_scope_keeps_its_power_flow_labels(dataset: Path) -> None:
    meta = read(dataset, "scenarios/scenario_meta")
    other = pc.filter(meta, pc.equal(meta["network_id"], "t/other"))
    ids = set(other["scenario_id"].to_pylist())
    assert set(other["pf_status"].to_pylist()) == {"converged"}
    pf_nodes = read(dataset, "scenarios/node_results")
    assert ids <= set(pf_nodes.column("scenario_id").to_pylist())
    opf = read(dataset, "opf/opf_meta").to_pylist()
    rows = [r for r in opf if r["scenario_id"] in ids]
    assert len(rows) == len(ids)
    assert {r["opf_status"] for r in rows} == {"not_supported"}
    refusal = "generator of OpenDSS model=7, not the constant power (model=1) the OPF holds it at"
    assert all(f"{refusal}: Generator.g" == r["opf_message"] for r in rows)
    assert all(r["objective"] is None and r["verified"] is None for r in rows)
    counts = Counter(r["opf_status"] for r in opf)
    card = (dataset / "README.md").read_text(encoding="utf-8")
    listed = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    assert f"- OPF labels: {listed}" in card
    networks = {n["network_id"]: n for n in Manifest.load(dataset).networks}
    assert networks["t/lv"]["opf_not_supported"] is None
    assert networks["t/mvlv"]["opf_not_supported"] is None
    assert networks["t/other"]["opf_not_supported"] == f"{refusal}: Generator.g"


def local_config(root: Path, master: str, **changes: Any) -> GenerationConfig:
    path = write_circuit(root / "network", {**TWO_BUS, "master.dss": master})
    return config(
        **{
            "networks": {
                "include": ["local/test"],
                "custom": [{"id": "local/test", "master": str(path)}],
            },
            "scenarios.n_scenarios_per_variant": 2,
            "pv.penetration": 0.0,
            **changes,
        }
    )


@pytest.mark.parametrize("name", ["inverter", "pv_native", "wind_x", "bess_x", "dg_x"])
def test_native_generators_do_not_become_placed_units(tmp_path: Path, name: str) -> None:
    """A network's own generator, whatever its name, is held at its power-flow output: no
    control, no ``opf_der`` row; with nothing placed each scenario is ``fixed_feasible``, its
    power flow the label."""
    native = f"New Generator.{name} bus1=load.1.2.3 phases=3 kV=0.4 kW=6 kvar=0 model=1\n"
    master = TWO_BUS["master.dss"].replace("Set VoltageBases", native + "Set VoltageBases")
    out = tmp_path / "out"
    manifest = generate(local_config(tmp_path, master), out)
    assert set(read(out, "scenarios/scenario_meta")["pf_status"].to_pylist()) == {"converged"}
    assert manifest.networks[0]["opf_not_supported"] is None
    opf = read(out, "opf/opf_meta")
    assert opf["opf_status"].to_pylist() == [FIXED_FEASIBLE] * 2
    assert all(opf["verified"].to_pylist())
    assert read(out, "opf/opf_der").num_rows == 0


@pytest.mark.parametrize("kind", ["pv", "wind"])
@pytest.mark.parametrize("online", [False, True])
def test_an_outage_differs_from_zero_resource_at_zero_threshold(
    tmp_path: Path, kind: str, online: bool
) -> None:
    unit = {"penetration": 1.0, "availability": float(online), "reactive_threshold": 0.0}
    if kind == "pv":
        unit.update(kwp=2.0, reactive={"mode": "uniform"})
    else:
        unit.update(kw=2.0, capacity_factor=0.0)
    cfg = local_config(tmp_path, TWO_BUS["master.dss"], **{kind: unit})
    out = tmp_path / "out"
    generate(cfg, out)
    pf = read(out, "scenarios/der")
    opf = read(out, "opf/opf_der")
    assert pf.num_rows == opf.num_rows == 2
    if online:
        assert np.all(opf["q_max_var"].to_numpy() > 0)
    else:
        assert pf["q_var"].to_pylist() == [0.0, 0.0]
        assert opf["q_max_var"].to_pylist() == [0.0, 0.0]
        assert opf["q_var"].to_pylist() == [0.0, 0.0]
        assert read(out, "opf/opf_meta")["opf_status"].to_pylist() == [FIXED_FEASIBLE] * 2


def test_a_variant_without_pv_is_labelled_without_a_solve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Class A with nothing free: the power flow is the label, verified in OpenDSS, and no NLP is
    built."""

    def no_problem(self: OPFLabeller, state_id: str, split: bool) -> Any:
        pytest.fail("no OPF problem is built for a class-A scenario with nothing free")

    monkeypatch.setattr(OPFLabeller, "_problem", no_problem)
    out = tmp_path / "out"
    data = config(**{"pv.penetration": 0.0, "networks.include": ["t/lv"]})
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    opf = read(out, "opf/opf_meta").to_pylist()
    assert len(opf) == 8  # a raise in the labeller fails its unit: no rows
    assert {(r["opf_status"], r["opf_class"]) for r in opf} == {(FIXED_FEASIBLE, "A")}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= 1e-6 for r in opf)
    assert all(r["curtailment_w"] == 0.0 and r["iterations"] == 0 for r in opf)
    assert all(r["opf_start"] is None and r["opf_message"] is None for r in opf)
    assert all(r["n_vmin_active"] is not None for r in opf)
    assert read(out, "opf/opf_der").num_rows == 0
    nodes = read(out, "opf/opf_node_results")
    assert set(nodes.column("scenario_id").to_pylist()) == {r["scenario_id"] for r in opf}
    pf = read(out, "scenarios/node_results").sort_by([("scenario_id", "ascending"),
                                                      ("node_idx", "ascending")])  # fmt: skip
    nodes = nodes.sort_by([("scenario_id", "ascending"), ("node_idx", "ascending")])
    assert nodes.column("v_re").equals(pf.column("v_re"))  # the power flow's voltages
    # with nothing to dispatch, the objective is the power the source delivers in the power flow
    assert all(np.isfinite(r["objective"]) and r["objective"] > 0 for r in opf)


def spy_fixed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[Verification, Verification, int]], Counter[str]]:
    """While ``generate`` runs: per ``fixed_feasible`` row, its verification, ``verify``'s of the
    same dispatch afterwards (re-solved in OpenDSS) and the OpenDSS solves ``label`` made; and
    the ``solved_dispatch`` calls made inside ``label`` (``counts["dispatch"]``)."""
    from gridfm_datakit_distr.engine.context import DssContext
    from gridfm_datakit_distr.opf import verify as verify_module

    counts = Counter[str]()
    real_solve, real_dispatch, real_label = (
        DssContext.solve, verify_module.solved_dispatch, OPFLabeller.label,
    )  # fmt: skip

    def solve(self: DssContext) -> Any:
        counts["solve"] += 1
        return real_solve(self)

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        counts["dispatch"] += counts["inside"]
        return real_dispatch(*args, **kwargs)

    seen: list[tuple[Verification, Verification, int]] = []

    def label(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        before = counts["solve"]
        counts["inside"] = 1
        try:
            row = real_label(self, o)
        finally:
            counts["inside"] = 0
        n_solves = counts["solve"] - before
        if row.status == FIXED_FEASIBLE and row.result is not None and row.verification:
            model = self.runner.state_model(str(o.state_id))
            ref = verify_module.verify(self.runner.ctx, model, self.bounds, row.result)
            seen.append((row.verification, ref, n_solves))
        return row

    monkeypatch.setattr(DssContext, "solve", solve)
    monkeypatch.setattr(verify_module, "solved_dispatch", dispatch)
    monkeypatch.setattr(OPFLabeller, "label", label)
    return seen, counts


def test_a_fixed_label_is_not_solved_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without controls, a ``fixed_feasible`` row costs no OpenDSS solve: the power flow is
    already OpenDSS's solution at the dispatch, and its verification is what ``verify`` finds."""
    seen, counts = spy_fixed_rows(monkeypatch)
    data = config(**{"pv.penetration": 0.0, "networks.include": ["t/lv"]})
    generate(data, tmp_path / "out", catalog=catalog(tmp_path), root=tmp_path)
    assert len(seen) == 8
    assert counts["dispatch"] == 0
    for check, ref, n_solves in seen:
        assert n_solves == 0
        assert check == Verification(True, None, True, 0.0, 0.0, None)
        assert (ref.verified, ref.controls_hold, ref.max_bound_excess_pu) == (True, None, 0.0)
        assert ref.max_dv_pu <= 1e-12


def test_a_fixed_label_on_a_regulated_network_reports_controls_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With regulators, a ``fixed_feasible`` row's only solve is the controls' check, and it finds
    what ``verify`` finds after re-solving the dispatch."""
    from tests.test_executor import CONFIG as EXECUTOR_CONFIG
    from tests.test_executor import catalog as executor_catalog

    seen, counts = spy_fixed_rows(monkeypatch)
    data = copy.deepcopy(EXECUTOR_CONFIG)
    data["opf"] = {}
    data["networks"] = {"include": ["t/reg"]}
    data["pv"] = {"penetration": 0.0}
    generate(GenerationConfig.model_validate(data), tmp_path / "out",
             catalog=executor_catalog(tmp_path), root=tmp_path)  # fmt: skip
    assert seen
    assert counts["dispatch"] == 0
    for check, ref, n_solves in seen:
        assert n_solves == 1  # ControlMode=STATIC, the controls' check
        assert isinstance(check.controls_hold, bool)
        assert check == Verification(True, None, True, 0.0, 0.0, ref.controls_hold)
        assert (ref.verified, ref.max_bound_excess_pu) == (True, 0.0)
        assert ref.max_dv_pu <= 1e-12


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {
            "opf.costs": {
                "preset": "sampled",
                "source_c2": {"distribution": "uniform", "low": 1e-5, "high": 1e-4},
            },
            "scenarios.source_unbalance": 0.02,
        },
    ],
    ids=["economic", "sampled_unbalanced"],
)
def test_a_fixed_label_is_the_solution_of_the_nlp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    """A ``fixed_feasible`` row holds what the NLP gives: Ipopt, solving the square system, lands
    on the power-flow voltages, and the row's source power is the NLP's there to the power flow's
    accuracy."""
    checked: list[dict[str, Any]] = []  # asserted below: a raise in the labeller fails a unit only
    real = OPFLabeller.label

    def spy(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        row = real(self, o)
        if row.status != FIXED_FEASIBLE or row.result is None or row.costs is None or o.v is None:
            return row
        problem = self._problem(str(o.state_id), row.costs.export_split)
        s = problem.s_base_va
        x = np.zeros(problem._p_source.size1_in(0))
        v = o.v / problem._vb
        v[problem._grounded] = 0.0  # an ideal ground, as the NLP has it
        x[: v.size], x[v.size : 2 * v.size] = v.real, v.imag
        export = (row.costs.c1_export, row.costs.source_c2_export * s)
        par = problem.parameters(o.source_v_pu, o.source_u2, o.source_u2_angle_rad,
                                 row.costs.c1, row.costs.c2 * s, export=export)  # fmt: skip
        # I_s from the network's side of the source rows, (Y_state V)_s: no load or switch there
        src = problem._source.nodes
        i_s = problem._vb[src] * (self.runner.state_model(str(o.state_id)).ybus() @ o.v)[src] / s
        k, at = i_s.size, problem._o_s
        x[at : at + k], x[at + k : at + 2 * k] = i_s.real, i_s.imag
        result = problem.solve(
            source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
            pv_p_avail_w=np.zeros(len(self.units)), pv_s_rated_va=self.s_rated_va,
            costs=row.costs, pv_q_max_var=np.zeros(len(self.units)),
            bess_p_w=o.bess_p_w if o.bess_p_w is not None else np.zeros(0),
            dg_p_max_w=np.zeros(len(self.dg_units)), source_u2=o.source_u2,
            source_u2_angle_rad=o.source_u2_angle_rad,
        )  # fmt: skip
        base = np.array([n.kv_base_ln for n in self.runner.model.nodes]) * 1e3
        checked.append({
            "p": row.result.source_p_w, "p_nlp": float(problem._p_source(x, par)) * s,
            "objective": row.result.objective, "status": result.status,
            "objective_ipopt": result.objective, "dv_pu": np.max(np.abs(result.v - o.v) / base),
            "p_ipopt": result.source_p_w,
        })  # fmt: skip
        return row

    monkeypatch.setattr(OPFLabeller, "label", spy)
    out = tmp_path / "out"
    data = config(**{"pv.penetration": 0.0, "networks.include": ["t/lv"], **changes})
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    assert len(checked) == 8
    for c in checked:
        # the NLP's source power at the power flow's voltages and the network's source current
        # barely moves with the voltages; the row's, Y_s (E - V_s) as the evaluation has it,
        # |Y_s| times as much: 3.5e-10 pu between the power flow's and Ipopt's voltages move it
        # by 0.022 W
        assert c["p_nlp"] == pytest.approx(c["p_ipopt"], rel=1e-9)
        assert c["p"] == pytest.approx(c["p_ipopt"], abs=0.05)
        assert c["status"] == SOLVED
        assert c["dv_pu"] <= 1e-8
        assert c["objective"] == pytest.approx(c["objective_ipopt"], rel=1e-4)
    if changes:
        meta = read(out, "opf/opf_meta").to_pylist()
        assert all(r["source_c2"] > 0 for r in meta)
        drawn = read(out, "scenarios/scenario_meta").column("source_u2").to_numpy()
        assert np.allclose(drawn, 0.02)  # stored as float32


def test_a_label_meets_kcl_at_an_ideal_ground(tmp_path: Path) -> None:
    """The source neutral grounded through 1e-10 ohm, as a CSIRO feeder's, is an ideal ground of
    the NLP (V = 0, no KCL row), but the stored ``Y_state`` keeps the reactor: each stored label
    meets Kirchhoff's law at every node, that neutral included, its voltage the ground current
    times 1e-10 ohm. Storage on every customer leaves its reactive power free in every scenario,
    night included: each is solved, at any seed."""
    master = OPF_LOADS["master.dss"].replace("R=0 X=0.01", "R=1e-10 X=0")
    assert master != OPF_LOADS["master.dss"]
    out = tmp_path / "out"
    changes = {"scenarios.n_scenarios_per_variant": 4, "pv.penetration": 1.0,
               "storage": {"share": 1.0, "kw": 20.0}}  # fmt: skip
    generate(local_config(tmp_path, master, **changes), out)
    statuses = read(out, "opf/opf_meta")["opf_status"].to_pylist()
    assert SOLVED in statuses, statuses
    ds = FactorGraphDataset(out, task="opf")
    seen = 0
    for g in ds:
        assert g.opf is not None
        assert kcl_residual(g, g.opf.v_pu, *g.opf_device_power()).backward() <= 1e-6
        seen += 1
    assert seen == sum(s in LABEL_STATUSES for s in statuses)


def test_storage_keeps_its_setpoint_and_dispatches_reactive_power(tmp_path: Path) -> None:
    """Storage charging and discharging stays at its power-flow set-point in the OPF and
    dispatches its reactive power within ``min(0.44 S, sqrt(S² - p²))`` (``S`` 1.1 kVA per kW):
    every scenario is solved, verified in OpenDSS, and has its storage rows in ``opf/opf_der``
    at no cost."""
    common = {"networks.include": ["t/lv"]}
    out, without = tmp_path / "out", tmp_path / "without"
    data = config(**{
        **common, "storage": {"share": 1.0, "kw": 20.0},
    })  # fmt: skip
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    generate(config(**common), without, catalog=catalog(tmp_path), root=tmp_path)
    der = read(out, "scenarios/der").to_pylist()
    bess = [r for r in der if r["der_type"] == "bess"]
    assert len(bess) == 3 * 8  # one unit per PV customer
    assert max(abs(r["p_w"]) for r in bess) > 10e3
    opf = {r["scenario_id"]: r for r in read(out, "opf/opf_meta").to_pylist()}
    solved = [r for r in opf.values() if r["opf_status"] in LABEL_STATUSES]
    # at night the storage's reactive power is free: a violation it causes is solved too
    assert {r["opf_status"] for r in opf.values()} == {SOLVED}
    # OpenDSS holds the storage set-points: the OPF's voltages agree only if it used them too
    assert all(r["verified"] and r["verify_max_dv_pu"] <= 1e-6 for r in solved)
    rows = read(out, "opf/opf_der").to_pylist()
    pv_idx = {r["element_idx"] for r in der if r["der_type"] == "pv"}
    assert {r["element_idx"] for r in rows} == pv_idx | {r["element_idx"] for r in bess}
    pf = {(r["scenario_id"], r["element_idx"]): r for r in bess}
    dispatched = [(r, pf[r["scenario_id"], r["element_idx"]]) for r in rows
                  if (r["scenario_id"], r["element_idx"]) in pf]  # fmt: skip
    assert len(dispatched) == len(bess)
    assert all(r["p_w"] == d["p_w"] and r["c1"] == r["c2"] == 0.0 for r, d in dispatched)
    for r, d in dispatched:
        s, p = d["s_rated_va"], float(d["p_w"])
        assert s == np.float32(1.1 * 20e3)
        limit = min(0.44 * s, float(np.sqrt(max(s**2 - p**2, 0.0))))
        assert r["q_max_var"] == pytest.approx(limit, rel=1e-6)
        assert abs(r["q_var"]) <= r["q_max_var"] * (1 + 1e-6)
    assert any(abs(r["q_var"]) > 100.0 for r, _ in dispatched)  # the reactive power is used
    # discharging relieves the source, charging loads it
    base = {r["scenario_id"]: r for r in read(without, "opf/opf_meta").to_pylist()}
    net = Counter[int]()
    for r in bess:
        net[r["scenario_id"]] += r["p_w"]
    moved = [
        (base[sid]["source_p_w"] - opf[sid]["source_p_w"], p)
        for sid, p in net.items()
        if abs(p) > 5e3
        and opf[sid]["opf_status"] in LABEL_STATUSES
        and base[sid]["opf_status"] in LABEL_STATUSES
    ]
    assert moved
    assert all(np.sign(d) == np.sign(p) for d, p in moved)


def test_a_drawn_pv_reactive_power_meets_its_setpoints(tmp_path: Path) -> None:
    """With `pv.reactive.mode: uniform` every power flow delivers the drawn q (the setpoint
    check reads it from the engine), at night too without a threshold, within its limits; the
    OPF, whose class and fallback start come from that power flow, solves and verifies."""
    out = tmp_path / "out"
    pv = {"penetration": 1.0, "kwp": 5.0, "reactive": {"mode": "uniform"},
          "reactive_threshold": 0.0}  # fmt: skip
    data = config(**{
        "networks.include": ["t/lv"], "pv": pv, "scenarios.n_scenarios_per_variant": 12,
    })  # fmt: skip
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    meta = read(out, "scenarios/scenario_meta").to_pylist()
    assert {(r["pf_status"], r["n_off_setpoint"]) for r in meta} == {("converged", 0)}
    rows = [r for r in read(out, "scenarios/der").to_pylist() if r["der_type"] == "pv"]
    q = np.array([r["q_var"] for r in rows])
    assert (q > 0).any()  # both directions
    assert (q < 0).any()
    assert any(r["p_w"] == 0 and r["q_var"] != 0 for r in rows)  # at night, without threshold
    for r in rows:  # threshold 0: L = min(0.44 S, the circle)
        s = r["s_rated_va"]
        limit = min(0.44 * s, float(np.sqrt(max(s**2 - r["p_w"] ** 2, 0.0))))
        assert abs(r["q_var"]) <= limit * (1 + 1e-9)
    opf = read(out, "opf/opf_meta").to_pylist()
    solved = [r for r in opf if r["opf_status"] in LABEL_STATUSES]
    assert SOLVED in {r["opf_status"] for r in solved}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= 1e-6 for r in solved)


DG_ONLY: dict[str, Any] = {
    "networks.include": ["t/dg"],
    "pv.penetration": 0.0,
    # a lower bound the uncontrolled loads cross: class B scenarios without DG
    "networks.voltage_limits": {"vmin_pu": 0.97, "vmax_pu": 1.10},
}


def test_dg_are_dispatched_until_a_bound_is_active(tmp_path: Path) -> None:
    """Geth et al.'s setup: DG ten times cheaper than the source raise their output until an
    operational bound is active or they run out of capacity, within the capability circle of
    1.1 kVA per kW and ``|q| <= 0.44 S``. Every scenario is solved and verified in OpenDSS,
    including the class-B ones that had nothing to move without DG."""
    out, without = tmp_path / "out", tmp_path / "without"
    generate(config(**DG_ONLY, **{"dg": {}}), out,
             catalog=dg_catalog(tmp_path), root=tmp_path)  # fmt: skip
    generate(config(**DG_ONLY), without, catalog=dg_catalog(tmp_path), root=tmp_path)
    base = {r["scenario_id"]: r for r in read(without, "opf/opf_meta").to_pylist()}
    assert NO_FREE_VARIABLE in {r["opf_status"] for r in base.values()}
    opf = {r["scenario_id"]: r for r in read(out, "opf/opf_meta").to_pylist()}
    assert opf.keys() == base.keys()
    assert {r["opf_status"] for r in opf.values()} == {SOLVED}
    assert all(r["verified"] and r["verify_max_dv_pu"] <= 1e-6 for r in opf.values())
    assert all(r["curtailment_w"] == 0.0 for r in opf.values())  # PV only
    (net,) = Manifest.load(out).networks
    p_max = net["dg"]["p_max_w"]
    s_rated = float(np.float32(1.1 * p_max))  # the tie-break's scale, as stored
    q_max32 = float(np.float32(0.44 * 1.1 * p_max))  # q_max_var is stored as float32
    der = read(out, "scenarios/der").to_pylist()
    dg_idx = {r["element_idx"] for r in der if r["der_type"] == "dg"}
    assert len(dg_idx) == 2
    rows = read(out, "opf/opf_der").to_pylist()
    avail = {(r["scenario_id"], r["element_idx"]): r["p_avail_w"] for r in der}
    active = ("n_vmin_active", "n_vmax_active", "n_rating_active")
    for sid, r in opf.items():
        dg = [d for d in rows if d["scenario_id"] == sid]
        at_capacity = all(d["p_w"] >= avail[(sid, d["element_idx"])] * (1 - 1e-4) for d in dg)
        assert at_capacity or sum(r[k] for k in active) >= 1
    assert {r["element_idx"] for r in rows} == dg_idx
    assert len(rows) == 2 * len(opf)
    assert {(r["c1"], r["c2"], r["q_max_var"]) for r in rows} == {(0.1, 1e-4 / s_rated, q_max32)}
    tol = 1e-6 * p_max
    assert all(-tol <= r["p_w"] <= p_max + tol and abs(r["q_var"]) <= q_max32 + tol for r in rows)
    assert all(r["p_w"] ** 2 + r["q_var"] ** 2 <= (s_rated + tol) ** 2 for r in rows)
    assert sum(r["p_w"] for r in rows) > 0.1 * p_max
    for sid, r in opf.items():  # the source's power, a tenth of the DG's and the tie-breaks
        dg = [d for d in rows if d["scenario_id"] == sid]
        cost = sum(0.1 * d["p_w"] + (1e-4 * d["p_w"] ** 2 + 1e-5 * d["q_var"] ** 2) / s_rated
                   for d in dg)  # fmt: skip
        assert r["objective"] == pytest.approx(r["source_p_w"] + cost, rel=1e-6, abs=1e-3)


def test_dg_out_of_service_are_fixed_at_zero_in_the_opf(tmp_path: Path) -> None:
    """Availability 0: every DG is fixed at p = q = 0, so each scenario gets the class, the status
    and the objective it has without DG: class A ``fixed_feasible`` (its power flow, verified),
    class B ``no_free_variable`` with the DG named in the message."""
    out, without = tmp_path / "out", tmp_path / "without"
    dg = {"dg": {"availability": 0.0}}
    generate(config(**DG_ONLY, **dg), out, catalog=dg_catalog(tmp_path), root=tmp_path)
    generate(config(**DG_ONLY), without, catalog=dg_catalog(tmp_path), root=tmp_path)
    base = {r["scenario_id"]: r for r in read(without, "opf/opf_meta").to_pylist()}
    opf = {r["scenario_id"]: r for r in read(out, "opf/opf_meta").to_pylist()}
    key = ("opf_class", "opf_status")
    assert {s: tuple(r[k] for k in key) for s, r in opf.items()} == {
        s: tuple(r[k] for k in key) for s, r in base.items()
    }
    assert {r["opf_status"] for r in opf.values()} == {FIXED_FEASIBLE, NO_FREE_VARIABLE}
    solved = [s for s, r in opf.items() if r["opf_status"] in LABEL_STATUSES]
    assert all(opf[s]["verified"] for s in solved)
    for s in solved:
        assert opf[s]["objective"] == pytest.approx(base[s]["objective"], rel=1e-6)
    assert all(
        "dispatchable generators" in r["opf_message"]
        for r in opf.values()
        if r["opf_status"] == NO_FREE_VARIABLE
    )
    der = [r for r in read(out, "scenarios/der").to_pylist() if r["der_type"] == "dg"]
    assert der
    assert all(r["p_w"] == r["p_avail_w"] == 0.0 < r["s_rated_va"] for r in der)
    rows = read(out, "opf/opf_der").to_pylist()
    assert len(rows) == 2 * len(solved)
    assert all(r["p_w"] == r["q_var"] == r["q_max_var"] == 0.0 for r in rows)


def test_a_derated_dg_is_bounded_by_its_available_capacity(tmp_path: Path) -> None:
    """Availability 0 or 0.5 per unit and scenario: a unit out of service stays at zero while the
    others are dispatched up to half their capacity, the bound then active for some; the
    capability circle and ``opf_der.q_max_var`` (0.44 of it) scale with the availability."""
    out = tmp_path / "out"
    spec = {"distribution": "choice", "values": [0.0, 0.5], "weights": [0.5, 0.5]}
    dg = {"dg": {"availability": spec}}
    generate(config(**DG_ONLY, **dg), out, catalog=dg_catalog(tmp_path), root=tmp_path)
    avail = {
        (r["scenario_id"], r["element_idx"]): r["p_avail_w"]
        for r in read(out, "scenarios/der").to_pylist()
        if r["der_type"] == "dg"
    }
    rows = read(out, "opf/opf_der").to_pylist()
    assert rows
    for r in rows:
        q_max = 0.44 * 1.1 * avail[r["scenario_id"], r["element_idx"]]
        assert r["q_max_var"] == pytest.approx(q_max, rel=1e-6)
    off = [r for r in rows if r["q_max_var"] == 0.0]
    on = [r for r in rows if r["q_max_var"] > 0.0]
    assert off
    assert on
    assert all(r["p_w"] == r["q_var"] == 0.0 for r in off)
    (net,) = Manifest.load(out).networks
    half = 0.5 * net["dg"]["p_max_w"]
    assert {r["q_max_var"] for r in on} == {float(np.float32(0.484 * half))}  # stored as float32
    tol = 1e-6 * half
    assert all(-tol <= r["p_w"] <= half + tol and abs(r["q_var"]) <= 0.484 * half + tol
               for r in on)  # fmt: skip
    assert all(r["p_w"] ** 2 + r["q_var"] ** 2 <= (1.1 * half + tol) ** 2 for r in on)
    assert any(r["p_w"] >= half - tol for r in on)  # the derated bound is active
    meta = read(out, "opf/opf_meta").to_pylist()
    assert all(r["verified"] for r in meta if r["opf_status"] in LABEL_STATUSES)


def test_sampled_dg_costs_come_after_the_pv_costs(tmp_path: Path) -> None:
    """``sampled`` draws the DG costs after those of the source and the PV units: enabling DG
    leaves every other coefficient as it was."""
    common = {
        "networks.include": ["t/dg"], "pv.penetration": 1.0, "pv.kwp": 3.0,
        "opf.costs": {
            "preset": "sampled", "dg_c1": {"distribution": "uniform", "low": 0.05, "high": 0.2},
        },
    }  # fmt: skip
    out, without = tmp_path / "out", tmp_path / "without"
    generate(config(**common, **{"dg": {}}), out,
             catalog=dg_catalog(tmp_path), root=tmp_path)  # fmt: skip
    generate(config(**common), without, catalog=dg_catalog(tmp_path), root=tmp_path)
    der = read(out, "scenarios/der").to_pylist()
    dg_idx = {r["element_idx"] for r in der if r["der_type"] == "dg"}
    rows = read(out, "opf/opf_der").to_pylist()
    dg = [r for r in rows if r["element_idx"] in dg_idx]
    assert dg
    assert all(0.05 <= r["c1"] < 0.2 and r["c2"] == 0.0 for r in dg)
    assert len({r["c1"] for r in dg}) == len(dg)  # per unit and scenario
    pv = {(r["scenario_id"], r["element_idx"]): r["c1"] for r in rows if r not in dg}
    pv_without = {
        (r["scenario_id"], r["element_idx"]): r["c1"]
        for r in read(without, "opf/opf_der").to_pylist()
    }
    both = pv.keys() & pv_without.keys()
    assert both
    assert all(pv[k] == pv_without[k] for k in both)
    meta = {r["scenario_id"]: r for r in read(out, "opf/opf_meta").to_pylist()}
    meta_without = {r["scenario_id"]: r for r in read(without, "opf/opf_meta").to_pylist()}
    assert all(meta[s]["source_c1"] == meta_without[s]["source_c1"] for s in meta)


def test_without_opf_labels_casadi_is_not_imported(tmp_path: Path) -> None:
    data = config().model_dump(mode="json")
    data["opf"] = None
    assert not run_generate(tmp_path, tmp_path / "out", data)
    assert not (tmp_path / "out" / "opf").exists()


def test_the_opf_tables_do_not_depend_on_the_process_count(tmp_path: Path) -> None:
    data = config(**{"settings.chunk_size": 2}).model_dump(mode="json")
    one, four = tmp_path / "one", tmp_path / "four"
    run_generate(tmp_path, one, data)
    data["settings"]["num_processes"] = 4
    run_generate(tmp_path, four, data)
    assert (one / "opf" / "opf_meta").is_dir()
    same_dataset(one, four)  # every table bit for bit, but the timing columns


def test_a_class_b_scenario_with_nothing_to_dispatch_is_not_solved(tmp_path: Path) -> None:
    """Without a PV unit nothing can remove a violation: a class-B scenario gets its own status,
    and no solve (Ipopt would solve the square power-flow equations and ignore the bounds)."""
    out = tmp_path / "out"
    data = config(**{
        "pv.penetration": 0.0, "networks.include": ["t/lv"],
        "networks.voltage_limits": {"vmin_pu": 0.80, "vmax_pu": 0.95},  # every scenario above
    })  # fmt: skip
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    opf = read(out, "opf/opf_meta").to_pylist()
    assert {(r["opf_class"], r["opf_status"]) for r in opf} == {("B", "no_free_variable")}
    assert all(r["iterations"] is None and r["verified"] is None for r in opf)
    assert all("nothing can move" in r["opf_message"] for r in opf)


def test_without_violations_every_scenario_is_class_a_at_full_output(tmp_path: Path) -> None:
    out = tmp_path / "out"
    data = config(**{
        "pv.kwp": 2.0, "networks.include": ["t/lv"],
    })  # fmt: skip
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    opf = read(out, "opf/opf_meta").to_pylist()
    assert {r["opf_status"] for r in opf} <= LABEL_STATUSES
    assert {r["opf_class"] for r in opf} == {"A"}
    avail = {  # full output: the available power up to the rating (the clear sky can exceed kWp)
        (r["scenario_id"], r["element_idx"]): min(r["p_avail_w"], r["s_rated_va"])
        for r in read(out, "scenarios/der").to_pylist()
    }
    for r in read(out, "opf/opf_der").to_pylist():
        expected = avail[(r["scenario_id"], r["element_idx"])]
        # Ipopt ends within its tolerance of the bound, not on it (up to 7e-6 relative seen)
        assert r["p_w"] == pytest.approx(expected, rel=1e-4, abs=1e-6)


DISPATCH: dict[int, Any] = {}
"""The ``sampled`` dataset's OPF dispatch per scenario in float64 (PV units, then DG), as the
labeller held it before storage (``opf_der.p_w`` is float32)."""


@pytest.fixture(scope="module")
def sampled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from gridfm_datakit_distr.solve.opf_labeller import OPFLabeller

    root = tmp_path_factory.mktemp("opf_sampled")
    out = root / "out"
    data = config(**{
        "opf.costs": {"preset": "sampled"}, "networks.include": ["t/lv"],
    })  # fmt: skip
    tables = OPFLabeller.tables

    def spy(self: OPFLabeller, rows: Any) -> Any:
        for r in rows:
            if r.result is not None and r.status in LABEL_STATUSES:
                DISPATCH[r.scenario_id] = np.r_[r.result.pv_p_w, r.result.dg_p_w]
        return tables(self, rows)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(OPFLabeller, "tables", spy)
        generate(data, out, catalog=catalog(root), root=root)
    return out


def test_stored_costs_reproduce_the_objective(sampled: Path) -> None:
    """The stored costs, source power and objective with the dispatch before storage (float64);
    the stored dispatch is its float32 rounding."""
    meta = {r["scenario_id"]: r for r in read(sampled, "opf/opf_meta").to_pylist()}
    der = read(sampled, "opf/opf_der").to_pylist()
    assert DISPATCH
    for sid, m in meta.items():
        assert m["cost_preset"] == "sampled"
        mine = [r for r in der if r["scenario_id"] == sid]
        p = DISPATCH[sid]
        assert [r["p_w"] for r in mine] == np.float32(p).tolist()
        p0 = m["source_p_w"]
        cost = source_cost(p0, m["source_c1"], m["source_c2"], m["source_c1_export"],
                           m["source_c2_export"])  # fmt: skip
        cost += sum(r["c1"] * pk + r["c2"] * pk**2 for r, pk in zip(mine, p, strict=True))
        assert cost == pytest.approx(m["objective"], rel=1e-9, abs=1e-6)


def test_sampled_costs_differ_by_unit_and_scenario(sampled: Path) -> None:
    der = read(sampled, "opf/opf_der").to_pylist()
    c1 = [r["c1"] for r in der]
    assert len(set(c1)) == len(c1)  # one draw per unit and scenario
    assert all(0.0 <= c < 1.0 for c in c1)
    assert {r["source_c1"] for r in read(sampled, "opf/opf_meta").to_pylist()} == {1.0}


def test_active_limits_are_counted(dataset: Path) -> None:
    opf = read(dataset, "opf/opf_meta").to_pylist()
    solved = [r for r in opf if r["opf_status"] in LABEL_STATUSES]
    assert all(r["n_vmin_active"] is not None for r in solved)
    curtailing = [r for r in solved if r["curtailment_w"] > 1.0]
    assert curtailing
    # PV curtailed for an overvoltage: an upper voltage bound (or a rating) binds
    assert all(r["n_vmax_active"] + r["n_rating_active"] >= 1 for r in curtailing)
    assert all(r["controls_hold"] is None for r in solved)  # no regulator in these networks
    by_status = {
        s: {r["opf_start"] for r in solved if r["opf_status"] == s} for s in LABEL_STATUSES
    }
    assert by_status == {SOLVED: {"flat"}, FIXED_FEASIBLE: {None}}  # no second start needed here


def test_controls_hold_is_reported_on_a_regulated_network(tmp_path: Path) -> None:
    from tests.test_executor import CONFIG as EXECUTOR_CONFIG
    from tests.test_executor import catalog as executor_catalog

    data = copy.deepcopy(EXECUTOR_CONFIG)
    data["opf"] = {}
    data["networks"] = {"include": ["t/reg"]}
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=executor_catalog(tmp_path),
             root=tmp_path)  # fmt: skip
    opf = read(out, "opf/opf_meta").to_pylist()
    solved = [r for r in opf if r["opf_status"] in LABEL_STATUSES]
    assert solved
    assert all(r["verified"] for r in solved)
    assert all(isinstance(r["controls_hold"], bool) for r in solved)


def test_curtailment_leaves_out_what_the_inverters_clip(tmp_path: Path) -> None:
    """``curtailment_w`` of a label is ``sum(min(p_avail, s_rated) - p_opf)`` over its PV units:
    with inverters rated below their panels the power clipped at the rating is the hardware's,
    not the OPF's; never below the round-off; null without a label. Without trips and voltage
    controls (barred with the OPF) the power flow injects ``min(p_avail, s_rated)`` too."""
    out = tmp_path / "out"
    data = config(**{"networks.include": ["t/lv"], "pv.inverter_kva_per_kwp": 0.5,
                     "scenarios.n_scenarios_per_variant": 12})  # fmt: skip
    generate(data, out, catalog=catalog(tmp_path), root=tmp_path)
    der = [r for r in read(out, "scenarios/der").to_pylist() if r["der_type"] in ("pv", "wind")]
    units = {(r["scenario_id"], r["element_idx"]): r for r in der}
    p_opf = {(r["scenario_id"], r["element_idx"]): r["p_w"]
             for r in read(out, "opf/opf_der").to_pylist()}  # fmt: skip
    clipped = 0
    for r in read(out, "opf/opf_meta").to_pylist():
        if not is_opf_label(r["opf_status"], r["verified"]):
            assert r["curtailment_w"] is None
            continue
        mine = [units[k] | {"p_opf": p_opf[k]} for k in units if k[0] == r["scenario_id"]]
        expected = sum(min(u["p_avail_w"], u["s_rated_va"]) - u["p_opf"] for u in mine)
        assert r["curtailment_w"] == pytest.approx(expected, abs=0.05)  # float32 values
        assert r["curtailment_w"] >= -0.05
        assert sum(u["p_w"] - u["p_opf"] for u in mine) == pytest.approx(expected, abs=0.05)
        unclipped = sum(u["p_avail_w"] - u["p_opf"] for u in mine)  # against the panels' power
        clipped += unclipped - expected > 1.0
    assert clipped  # some label's panels deliver more than their inverters can


def test_an_unverified_solve_is_no_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A solve whose dispatch fails the OpenDSS verification keeps its ``opf_meta`` row and its
    diagnostics, but is no label: no curtailment, no active-limit counts, no rows in ``opf_der``
    or ``opf_node_results``, and no OPF split or statistic counts it."""
    from gridfm_datakit_distr.evaluation import make_splits
    from gridfm_datakit_distr.solve import opf_labeller as module
    from gridfm_datakit_distr.stats.compute import summary

    def failed(*args: Any) -> Verification:
        return Verification(False, "set points: forced", True, 1.0, 0.5, None)

    monkeypatch.setattr(module, "verify", failed)
    out = tmp_path / "out"
    generate(config(**{"networks.include": ["t/lv"]}), out, catalog=catalog(tmp_path),
             root=tmp_path)  # fmt: skip
    opf = read(out, "opf/opf_meta").to_pylist()
    solved = [r for r in opf if r["opf_status"] == SOLVED]
    fixed = {r["scenario_id"] for r in opf if r["opf_status"] == FIXED_FEASIBLE}  # no verify call
    assert solved
    assert fixed
    for r in solved:
        assert (r["verified"], r["verify_reason"]) == (False, "set points: forced")
        assert (r["verify_max_dv_pu"], r["verify_max_bound_excess_pu"]) == (1.0, 0.5)
        assert r["objective"] is not None
        assert r["source_p_w"] is not None
        assert r["iterations"] > 0
        assert r["opf_start"] == "flat"
        assert r["curtailment_w"] is None
        assert (r["n_vmin_active"], r["n_vmax_active"], r["n_rating_active"]) == (None,) * 3
    for name in ("opf/opf_der", "opf/opf_node_results"):
        assert set(read(out, name).column("scenario_id").to_pylist()) == fixed, name
    assert set(make_splits(out, task="opf").column("scenario_id").to_pylist()) == fixed
    o = summary(out).opf["t/lv"]
    assert (o.verified_true, o.verified_false) == (len(fixed), len(solved))
    assert (o.n_curtailed, o.curtailment_total_w) == (0, 0.0)  # fixed labels curtail nothing


def test_the_problem_cache_stays_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A regulated network meets a new state in most scenarios: the labeller keeps only the most
    recent states' problems, and a rebuilt problem gives the same labels."""
    from gridfm_datakit_distr.solve import opf_labeller as labels
    from tests.test_executor import CONFIG as EXECUTOR_CONFIG
    from tests.test_executor import catalog as executor_catalog

    data = copy.deepcopy(EXECUTOR_CONFIG)
    data["opf"] = {}
    data["networks"] = {"include": ["t/reg"]}
    data["variants"]["n_variants"] = 1
    data["settings"]["seed"] = 12  # some scenarios in daylight: OPF problems to build
    cfg = GenerationConfig.model_validate(data)
    cat = executor_catalog(tmp_path)
    generate(cfg, tmp_path / "a", catalog=cat, root=tmp_path)
    sizes: list[int] = []
    real = labels.OPFLabeller._problem

    def recording(self: Any, state_id: str, split: bool) -> Any:
        problem = real(self, state_id, split)
        sizes.append(len(self._problems))
        return problem

    monkeypatch.setattr(labels, "MAX_CACHED_PROBLEMS", 1, raising=False)
    monkeypatch.setattr(labels.OPFLabeller, "_problem", recording)
    generate(cfg, tmp_path / "b", catalog=cat, root=tmp_path)
    states = read(tmp_path / "b", "scenarios/scenario_meta").column("state_id").to_pylist()
    assert len(set(states) - {None}) > 1  # the cap is exercised
    assert sizes
    assert max(sizes) == 1
    same_dataset(tmp_path / "a", tmp_path / "b")


NEV_CAP_V = 5.0
"""A neutral-to-earth cap the uncontrolled 15 kWp units cross on one scenario (7.2 V), every
phase voltage within its bounds there."""


def test_a_neutral_to_earth_cap_is_labelled_evaluated_and_exported(tmp_path: Path) -> None:
    """``networks.voltage_limits.v_nev_max_v``: a scenario whose power flow keeps every phase
    within its bounds but lifts a neutral above the cap is class B by its neutral alone; the OPF
    curtails until the neutral sits at the cap, an active upper bound, and the label verifies.
    The evaluation reads the cap from the manifest: the uncontrolled dispatch violates it by the
    neutral's excess, which uncapped it would not. The factor graph adds each capped neutral as a
    bounded pair to ground, from 0 to the cap; uncapped there is none."""
    from gridfm_datakit_distr.evaluation import OPFDispatch, OPFScenarioSpec, evaluate_opf_scenario
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.model.electrical import GROUND
    from gridfm_datakit_distr.opf.support import TOLERANCE_PU, nev_nodes
    from gridfm_datakit_distr.views import factor_graph as fg
    from gridfm_datakit_distr.views.factor_graph import BOUNDED_PAIR, FactorGraphDataset

    def run(name: str, cap: float | None) -> Path:
        limits = {"vmin_pu": 0.94, "vmax_pu": 1.10, "v_nev_max_v": cap}
        changes = {"networks.include": ["t/lv"], "pv.kwp": 15.0, "networks.voltage_limits": limits}
        generate(config(**changes), tmp_path / name, catalog=catalog(tmp_path), root=tmp_path)
        return tmp_path / name

    free, capped = run("free", None), run("capped", NEV_CAP_V)
    before = {r["scenario_id"]: r for r in read(free, "opf/opf_meta").to_pylist()}
    after = {r["scenario_id"]: r for r in read(capped, "opf/opf_meta").to_pylist()}
    moved = [s for s in after if (before[s]["opf_class"], after[s]["opf_class"]) == ("A", "B")]
    assert len(moved) == 1
    (sid,) = moved
    assert {s for s in after if after[s]["opf_class"] == "B"} == {sid}
    r = after[sid]
    assert r["opf_status"] == SOLVED
    assert r["verified"]
    assert r["verify_max_bound_excess_pu"] <= TOLERANCE_PU
    assert (before[sid]["n_vmax_active"], r["n_vmax_active"]) == (0, 1)
    assert r["n_vmin_active"] == before[sid]["n_vmin_active"]  # a capped neutral has no lower bound
    assert all(after[s]["verified"] for s in after if after[s]["opf_status"] in LABEL_STATUSES)
    reader = DatasetReader(capped)
    sc = next(iter(reader.scenarios([sid])))
    model = reader.state_model(sc)
    nev = nev_nodes(model)
    assert sc.v is not None
    assert np.abs(sc.v[nev]).max() > 1.4 * NEV_CAP_V
    nodes = read(capped, "opf/opf_node_results").to_pylist()
    v = {n["node_idx"]: complex(n["v_re"], n["v_im"]) for n in nodes if n["scenario_id"] == sid}
    assert max(abs(v[int(i)]) for i in nev) == pytest.approx(NEV_CAP_V, rel=1e-6)
    spec = OPFScenarioSpec.from_dataset(reader, [sid])[sid]
    assert spec.v_nev_max_v == NEV_CAP_V
    assert evaluate_opf_scenario(sc, spec, spec.label_dispatch, model_at_state=model).feasible
    n_pv = len(spec.pv_names)
    # the power flow's start: the available power clipped at the rating
    uncontrolled = OPFDispatch(
        pv_p_w=np.minimum(spec.pv_p_avail_w, spec.pv_s_rated_va), pv_q_var=np.zeros(n_pv)
    )
    e = evaluate_opf_scenario(sc, spec, uncontrolled, model_at_state=model)
    nominal = model.nodes[int(nev[0])].nominal_v_ln
    excess = (np.abs(sc.v[nev]).max() - NEV_CAP_V) / nominal
    assert not e.feasible
    assert e.voltage_excess_pu == pytest.approx(excess, rel=1e-3)  # the stored scenario's v
    uncapped = replace(spec, v_nev_max_v=None)
    assert evaluate_opf_scenario(sc, uncapped, uncontrolled, model_at_state=model).feasible
    for root, cap in ((free, None), (capped, NEV_CAP_V)):
        ds = FactorGraphDataset(root, task="opf")
        assert ds.v_nev_max_v == cap
        g = ds[0]
        st = g.static
        index, attr = fg.edges(g)[BOUNDED_PAIR]
        on_neutral = st.conductors.conductor[index[0]] == fg.CONDUCTOR_CLASSES.index("n")
        if cap is None:
            assert not on_neutral.any()
            continue
        assert np.array_equal(np.sort(index[0, on_neutral]), np.sort(nev))
        assert np.array_equal(index[0, on_neutral], index[1, on_neutral])  # to ground
        assert (st.bounded_pairs[on_neutral, 1] == GROUND).all()
        np.testing.assert_array_equal(attr[on_neutral, :2], [[1.0, 0.0]] * on_neutral.sum())
        np.testing.assert_allclose(attr[on_neutral, 2], cap / st.base_v[index[0, on_neutral]])
