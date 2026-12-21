"""The OPF's features together (needs the ``opf`` extra): closed switches in impedance form, rated
transformers and the source's export price in one NLP; verified labels next to class-C labels;
storage's reactive power next to the renewable curtailment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_predictions, make_splits
from gridfm_datakit_distr.evaluation.factor_graph import evaluate_opf
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.source import SourcePowerAt, source_active_power
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf import labels as labels_module
from gridfm_datakit_distr.opf.labels import OPFLabeller, OPFRow
from gridfm_datakit_distr.opf.problem import Costs, OPFProblem, economic
from gridfm_datakit_distr.opf.support import (
    SOLVED,
    TrafoThermalMode,
    is_opf_label,
    line_loading,
    rated_lines,
    rated_transformers,
    transformer_loading,
)
from gridfm_datakit_distr.opf.verify import Verification, verify
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner
from gridfm_datakit_distr.stats.compute import summary
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from tests.circuits import mv_lv, opf_catalog, write_circuit
from tests.test_opf_labels import catalog, config
from tests.test_opf_problem import assert_exact_derivatives
from tests.test_opf_transformer import with_pv

ROUND_OFF_W = 0.05
"""``curtailment_w`` and the dispatch are float32: a sum of a few units' kW, to about 1e-3 W."""

# ------------------------------------------- switches, transformer ratings and export price

# A closed, rated three-phase switch at the source bus, then a 250 kVA Dyn transformer and 400 kW
# of PV on its secondary: the export loads the transformer to its rating. The source's
# current-law rows carry the switch's current I_e, outside Y_state.
SWITCHED_MV_LV = with_pv(
    {
        "master.dss": mv_lv("Rneut=5 Xneut=0.01")["master.dss"].replace(
            "New Line.mv bus1=mv.1.2.3 bus2=mv2.1.2.3",
            "New Line.sw bus1=mv.1.2.3 bus2=mvs.1.2.3 phases=3 switch=yes normamps=20\n"
            "New Line.mv bus1=mvs.1.2.3 bus2=mv2.1.2.3",
        )
    },
    "lv",
    "lv.1.2.3.4",
    3,
    0.4,
)
EXPORT_RATIO = 0.05
PV_AVAIL_W = 400e3


@pytest.fixture(scope="module")
def switched(tmp_path_factory: pytest.TempPathFactory) -> PreparedNetwork:
    root = tmp_path_factory.mktemp("switched")
    write_circuit(root / "src", SWITCHED_MV_LV)
    prepared = prepare_network(Network(id="t/sw", source="src", master="master.dss"), root=root)
    assert prepared.solve.converged
    return prepared


def switched_problem(
    prepared: PreparedNetwork, mode: TrafoThermalMode, at: SourcePowerAt = "terminal"
) -> OPFProblem:
    """Wide voltage bounds: the transformer's rating binds."""
    source = read_source(prepared.ctx, prepared.model)
    problem = OPFProblem(prepared.model, source, 0.5, 1.5, trafo_thermal_mode=mode,
                         export_split=True, source_power_at=at)  # fmt: skip
    assert [e.name for e in problem._switches] == ["Line.sw"]
    assert problem._ne == 3
    assert problem.export_split
    assert set(source.nodes.tolist()) <= set(problem._ends[:, 0].tolist())  # at the source
    assert [e.name for e in rated_lines(prepared.model)] == ["Line.sw"]
    return problem


def test_switch_rows_transformer_rows_and_export_variables_share_one_nlp(
    switched: PreparedNetwork,
) -> None:
    """The rated-current block holds the switch's conductors in every mode and the transformer's
    coils and delta terminals in ``current`` and ``both``; the power rows come with ``power`` and
    ``both``; the variables end with the switch currents, then import and export. The Jacobian
    and Hessian Ipopt receives are exact on this NLP (all of them at once)."""
    by_mode = {m: switched_problem(switched, m) for m in ("current", "power", "both")}
    n_switch = by_mode["power"]._nl_lim
    assert n_switch > 0
    assert by_mode["power"]._nt > 0
    assert by_mode["current"]._nt == 0
    assert by_mode["current"]._nl_lim > n_switch
    assert by_mode["both"]._nt == by_mode["power"]._nt
    assert by_mode["both"]._nl_lim == by_mode["current"]._nl_lim
    rng = np.random.default_rng(3)
    for problem in by_mode.values():
        n, ng = problem._n, problem._ng
        nx = 2 * n + 2 * problem._nlb + 2 * problem._ngb + 2 * ng + 2 * problem._ne + 2
        nx += 2 * problem._source.nodes.size  # I_s
        assert problem._solver.size1_in("x0") == nx
        c1, c2, cq = rng.uniform(0, 1, 1 + ng), rng.uniform(0.1, 1, 1 + ng), rng.uniform(0.1, 1, ng)
        par = problem.parameters(1.02, 0.02, 2.2, c1, c2, cq=cq, export=(0.3, 0.2))
        assert_exact_derivatives(problem, par, rng)


@pytest.mark.parametrize("mode", ["current", "power", "both"])
@pytest.mark.parametrize("at", ["terminal", "ideal"])
def test_a_switched_export_through_a_rated_transformer_solves_and_verifies(
    switched: PreparedNetwork, mode: TrafoThermalMode, at: SourcePowerAt
) -> None:
    """Export priced at 0.05 of import, the PV units free: the export stops at the transformer's
    rating in ``mode``. The NLP's source power, from its source current ``I_s``, is
    ``source_active_power`` of the solution; the objective is its export price; OpenDSS
    reproduces the dispatch within 1e-6 pu, the switch within its ampacity."""
    problem = switched_problem(switched, mode, at)
    customers = customers_of(switched)
    costs = replace(economic(1), source_c1_export=EXPORT_RATIO)
    assert costs.export_split
    r = problem.solve(
        source_v_pu=1.0, load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=[PV_AVAIL_W],
        pv_s_rated_va=[1.1 * PV_AVAIL_W], pv_q_max_var=[0.0], costs=costs,
    )  # fmt: skip
    assert r.status == SOLVED
    model = switched.model
    (xf,) = rated_transformers(model)
    assert transformer_loading(xf, r.v, mode) == pytest.approx(1.0, abs=1e-6)
    assert r.pv_p_w[0] < 0.9 * PV_AVAIL_W  # held by the rating, not by the PV
    (sw,) = rated_lines(model)
    assert 0.1 < line_loading(sw, r.v) < 1.0
    source = read_source(switched.ctx, model)
    assert r.source_p_w < -100e3
    assert r.source_p_w == pytest.approx(source_active_power(source, r.v, 1.0, at=at), rel=1e-8)
    assert r.objective == pytest.approx(EXPORT_RATIO * r.source_p_w, rel=1e-6)
    check = verify(switched.ctx, model, problem.bounds, r)
    assert check.verified, check.reason
    assert check.max_dv_pu <= 1e-6


def test_a_negative_source_c2_is_refused() -> None:
    """The source's import cost ``c2 p² + c1 p`` is convex: a direct caller's ``c2 < 0`` is a
    ``ValueError``, as an export price outside ``[0, c1]``."""
    with pytest.raises(ValueError, match="source c2"):
        Costs(c1=np.array([1.0, 0.0]), c2=np.array([-1.0, 0.0]))
    with pytest.raises(ValueError, match="source c2"):
        replace(economic(1), c2=np.array([-1e-9, 0.0]))
    assert Costs(c1=np.array([1.0, 0.0]), c2=np.array([0.0, -1.0])).c2[1] == -1.0  # PV: not checked


# ------------------------------------------------ verified labels next to class-C labels

UNSETTLED = 3
"""Scenarios ``s % 4 == UNSETTLED`` are made to fail their controls: ``not_converged`` without a
state, solved at the state their controls reach with every PV unit at zero (class C)."""


@dataclass
class Mixed:
    out: Path
    unverified: int
    """The scenario whose dispatch was made to fail the verification."""
    moving: int
    """A class-C label whose controls were made to move (``controls_hold`` False)."""

    @property
    def reader(self) -> DatasetReader:
        return DatasetReader(self.out)

    def meta(self) -> dict[int, dict[str, Any]]:
        return {r["scenario_id"]: r for r in read_table(self.out / "opf/opf_meta").to_pylist()}

    def labels(self) -> list[int]:
        return sorted(s for s, r in self.meta().items()
                      if is_opf_label(r["opf_status"], r["verified"]))  # fmt: skip


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> Mixed:
    """30 kW of PV per customer, the loads' constant-power window up to 1.12 pu (above the OPF's
    1.10): daytime scenarios are ``off_setpoint`` at their own state, and those of
    :data:`UNSETTLED` reach theirs with the PV at zero, both class C. The first solved dispatch
    fails the verification; the first verified class-C label's controls would move."""
    root = tmp_path_factory.mktemp("mixed")
    run, label, real_verify = VariantRunner.run, OPFLabeller.label, labels_module.verify
    current: dict[str, Any] = {}
    picked: dict[str, int] = {}

    def unsettled(self: VariantRunner, s: int) -> ScenarioOutcome:
        o = run(self, s)
        if s % 4 != UNSETTLED:
            return o
        return replace(o, pf_status="not_converged", state_id=None, origin=None, v=None,
                       residual_rel=None, message="controls did not settle")  # fmt: skip

    def tracked(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        current["o"] = o
        return label(self, o)

    def checked(*args: Any) -> Verification:
        o = current["o"]
        if "unverified" not in picked:
            picked["unverified"] = o.scenario_id
            return Verification(False, "set points: forced", True, 1.0, 0.5, None)
        check = real_verify(*args)
        if "moving" not in picked and o.pf_status != "converged" and check.verified:
            picked["moving"] = o.scenario_id
            return replace(check, controls_hold=False)
        return check

    data = config(**{"networks.include": ["t/lv"], "networks.load_vmaxpu": 1.12,
                     "scenarios.n_scenarios_per_variant": 12})  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(VariantRunner, "run", unsettled)
        mp.setattr(OPFLabeller, "label", tracked)
        mp.setattr(labels_module, "verify", checked)
        generate(data, root / "out", catalog=catalog(root), root=root)
    return Mixed(root / "out", picked["unverified"], picked["moving"])


def test_class_c_labels_and_an_unverified_solve_are_told_apart_everywhere(mixed: Mixed) -> None:
    """The unverified ``Solve_Succeeded`` row keeps its ``opf_meta`` row but has no curtailment,
    no rows in ``opf_der`` or ``opf_node_results``, no split, graph, spec, evaluation or label
    statistic; the verified class-C labels have them all, at their OPF's state, without
    power-flow voltages, with a curtailment of at least 0 to round-off."""
    meta, labels = mixed.meta(), mixed.labels()
    u = meta[mixed.unverified]
    assert (u["opf_status"], u["verified"], u["curtailment_w"]) == (SOLVED, False, None)
    assert (u["n_vmin_active"], u["n_vmax_active"], u["n_rating_active"]) == (None,) * 3
    class_c = [s for s in labels if (meta[s]["opf_class"], meta[s]["opf_status"]) == ("C", SOLVED)]
    assert len(class_c) >= 2
    pf_meta = read_table(mixed.out / "scenarios/scenario_meta").to_pylist()
    pf = {r["scenario_id"]: r for r in pf_meta}
    assert any(pf[s]["pf_status"] == "not_converged" for s in class_c)  # its own settled state
    assert any(pf[s]["pf_status"] == "off_setpoint" for s in class_c)
    for s in class_c:
        assert meta[s]["opf_state_id"] is not None
        assert meta[s]["curtailment_w"] >= -ROUND_OFF_W
    der = read_table(mixed.out / "scenarios/der").to_pylist()
    renewable = [r for r in der if r["der_type"] in ("pv", "wind")]
    units = {(r["scenario_id"], r["element_idx"]): r for r in renewable}
    opf_der = read_table(mixed.out / "opf/opf_der").to_pylist()
    for s in labels:  # min(p_avail, s_rated) - p_opf over the PV units, class C included
        mine = [r for r in opf_der if r["scenario_id"] == s and (s, r["element_idx"]) in units]
        unit = [units[s, r["element_idx"]] for r in mine]
        expected = sum(
            min(u["p_avail_w"], u["s_rated_va"]) - r["p_w"] for u, r in zip(unit, mine, strict=True)
        )
        assert meta[s]["curtailment_w"] == pytest.approx(expected, abs=ROUND_OFF_W)
    for name in ("opf/opf_der", "opf/opf_node_results"):
        found = set(read_table(mixed.out / name).column("scenario_id").to_pylist())
        assert mixed.unverified not in found, name
        assert set(class_c) <= found, name
    # splits, with and without the controls' hold
    ids = make_splits(mixed.out, task="opf").column("scenario_id").to_pylist()
    assert sorted(ids) == labels
    held = make_splits(mixed.out, task="opf", require_controls_hold=True)
    assert sorted(held.column("scenario_id").to_pylist()) == sorted(set(labels) - {mixed.moving})
    # factor graphs
    graphs = FactorGraphDataset(mixed.out, task="opf")
    assert graphs.scenario_ids.tolist() == labels
    held_graphs = FactorGraphDataset(mixed.out, task="opf", require_controls_hold=True)
    assert held_graphs.scenario_ids.tolist() == sorted(set(labels) - {mixed.moving})
    for g in graphs.load(class_c):
        assert g.v_pf_pu is None
        assert g.opf is not None
        assert g.opf.state_id == meta[g.scenario_id]["opf_state_id"]
        assert g.opf.controls_hold is (False if g.scenario_id == mixed.moving else None)
        assert evaluate_opf(graphs, g, g.opf.p_pu, g.opf.q_pu).feasible
    with pytest.raises(ValueError, match="without a opf label"):
        FactorGraphDataset(mixed.out, task="opf", scenario_ids=[mixed.unverified])
    # specs and the reader
    reader = mixed.reader
    specs = OPFScenarioSpec.from_dataset(reader, labels)
    assert sorted(specs) == labels
    assert specs[mixed.moving].controls_hold is False
    with pytest.raises(ValueError, match="no OPF label for scenarios"):
        OPFScenarioSpec.from_dataset(reader, [mixed.unverified])
    by_id = {d.scenario_id: d for d in reader.opf_scenarios([mixed.unverified, *class_c])}
    assert by_id[mixed.unverified].der_p_w.size == 0
    assert by_id[mixed.unverified].v is None
    for s in class_c:
        assert by_id[s].der_p_w.size > 0
        assert by_id[s].v is not None
        assert by_id[s].opf_state_id == meta[s]["opf_state_id"]


def test_the_evaluation_and_the_statistics_count_the_labels_alone(
    mixed: Mixed, tmp_path: Path
) -> None:
    """The labels' own dispatch evaluates feasible over every label, class C included, one of
    them with controls that would move; a prediction for the unverified scenario is refused.
    The statistics count it unverified and leave it out of the curtailment."""
    labels, meta = mixed.labels(), mixed.meta()
    opf_der = read_table(mixed.out / "opf/opf_der")
    labelled = tmp_path / "labels.parquet"
    pq.write_table(opf_der.select(["scenario_id", "element_idx", "p_w", "q_var"]), labelled)
    result = evaluate_predictions(mixed.out, labelled, "opf")
    with_units = sorted(set(opf_der.column("scenario_id").to_pylist()))
    assert result.n_scenarios == len(with_units)
    assert set(with_units) & {s for s in labels if meta[s]["opf_class"] == "C"}
    m = result.metrics.to_dict()
    assert m["feasibility_rate"] == 1.0
    assert (m["controls_hold_true"], m["controls_hold_false"]) == (0, 1)
    der = read_table(mixed.out / "scenarios/der")
    der = der.filter(pc.equal(der["scenario_id"], pa.scalar(mixed.unverified, pa.int64())))
    der = der.filter(pc.equal(der["der_type"], pa.scalar("pv")))
    assert der.num_rows
    p = der["p_avail_w"]
    guess = pa.table({"scenario_id": der["scenario_id"], "element_idx": der["element_idx"],
                      "p_w": p, "q_var": pc.multiply(p, 0.0)})  # fmt: skip
    both = tmp_path / "both.parquet"
    pq.write_table(pa.concat_tables([opf_der.select(guess.column_names), guess.cast(
        opf_der.select(guess.column_names).schema)]), both)  # fmt: skip
    with pytest.raises(ValueError, match="no opf label"):
        evaluate_predictions(mixed.out, both, "opf")
    o = summary(mixed.out).opf["t/lv"]
    verified = [r["verified"] for r in meta.values()]
    assert (o.verified_true, o.verified_false) == (verified.count(True), verified.count(False))
    assert o.verified_false >= 1
    assert o.controls_hold_false == 1
    curtailment = [meta[s]["curtailment_w"] for s in labels]
    assert o.curtailment_total_w == pytest.approx(sum(curtailment), abs=ROUND_OFF_W)


# ------------------------------------------- storage's reactive power and the curtailment


def test_the_curtailment_counts_pv_and_wind_never_storage(tmp_path: Path) -> None:
    """PV, wind and storage units whose reactive power the OPF dispatches: a label's
    ``curtailment_w`` is ``Σ (min(p_avail, s_rated) - p_opf)`` over its PV and wind units alone;
    its storage units keep their set-points, their reactive power dispatched."""
    data = {
        "dataset_name": "c", "networks": {"include": ["t/lv"]}, "variants": {"n_variants": 1},
        "pv": {"penetration": 1.0, "kwp": 30.0, "inverter_kva_per_kwp": 0.8},
        "wind": {"penetration": 1.0, "kw": 10.0},
        "storage": {"share": 1.0, "kw": 20.0},
        "scenarios": {"n_scenarios_per_variant": 8}, "opf": {},
        "settings": {"seed": 4, "chunk_size": 4, "num_processes": 1},
    }  # fmt: skip
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=opf_catalog(tmp_path),
             root=tmp_path)  # fmt: skip
    rows = read_table(out / "scenarios/der").to_pylist()
    der = {(r["scenario_id"], r["element_idx"]): r for r in rows}
    opf_der = read_table(out / "opf/opf_der").to_pylist()
    kinds = {der[r["scenario_id"], r["element_idx"]]["der_type"] for r in opf_der}
    assert kinds == {"pv", "wind", "bess"}
    bess = [r for r in opf_der if der[r["scenario_id"], r["element_idx"]]["der_type"] == "bess"]
    assert sum(abs(r["q_var"]) > 100.0 for r in bess) >= 3  # dispatched
    for r in bess:
        assert r["p_w"] == der[r["scenario_id"], r["element_idx"]]["p_w"]  # at the set-point
    meta = read_table(out / "opf/opf_meta").to_pylist()
    labels = [m for m in meta if is_opf_label(m["opf_status"], m["verified"])]
    assert sum(m["opf_status"] == SOLVED for m in labels) >= 3
    curtailed = 0
    for m in labels:
        mine = [r for r in opf_der if r["scenario_id"] == m["scenario_id"]]
        renewable = [r for r in mine if der[r["scenario_id"], r["element_idx"]]["der_type"]
                     in ("pv", "wind")]  # fmt: skip

        def unused(rows: list[dict[str, Any]]) -> float:
            d = [der[r["scenario_id"], r["element_idx"]] for r in rows]
            return sum(
                min(u["p_avail_w"], u["s_rated_va"]) - r["p_w"]
                for u, r in zip(d, rows, strict=True)
            )

        assert m["curtailment_w"] == pytest.approx(unused(renewable), abs=ROUND_OFF_W)
        assert m["curtailment_w"] >= -ROUND_OFF_W
        curtailed += m["curtailment_w"] > 1.0
    assert curtailed  # some label curtails
