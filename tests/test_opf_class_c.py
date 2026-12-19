"""OPF labels of class C (needs the ``opf`` extra): scenarios whose power flow gave no label are
solved at a network state of their own, verified, and read by the evaluation, the factor graph
and the splits at that state."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario, make_splits
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.opf.support import NO_FREE_VARIABLE, SOLVED
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from tests.test_opf_labels import catalog, config

UNSETTLED = 3
"""Scenarios ``s % 4 == UNSETTLED`` are made to fail their controls: ``not_converged`` without a
state, as :meth:`VariantRunner.run` records one whose controls do not settle."""
RAISED = 1
"""Scenario ``s == RAISED`` is made to raise after its draws: ``error``."""


@dataclass
class ClassC:
    out: Path
    settled: dict[int, tuple[str, np.ndarray]]
    """Per scenario ``settle_no_der`` ran for: the state and the PV units' kW it left set."""

    @property
    def reader(self) -> DatasetReader:
        return DatasetReader(self.out)


@pytest.fixture(scope="module")
def class_c(tmp_path_factory: pytest.TempPathFactory) -> ClassC:
    """30 kW of PV per customer on the LV feeder and the loads' constant-power window up to
    1.12 pu, above the OPF's 1.10: daytime scenarios are ``off_setpoint`` (their loads an
    impedance at the uncontrolled overvoltage) at the scenario's state."""
    root = tmp_path_factory.mktemp("class_c")
    settled: dict[int, tuple[str, np.ndarray]] = {}
    run, settle = VariantRunner.run, VariantRunner.settle_no_der

    def unsettled(self: VariantRunner, s: int) -> ScenarioOutcome:
        o = run(self, s)
        if s == RAISED:
            return replace(o, pf_status="error", state_id=None, origin=None, v=None,
                           residual_rel=None, message="RuntimeError: raised")  # fmt: skip
        if s % 4 != UNSETTLED:
            return o
        return replace(o, pf_status="not_converged", state_id=None, origin=None, v=None,
                       residual_rel=None, message="controls did not settle")  # fmt: skip

    def spy(self: VariantRunner, s: int, o: ScenarioOutcome) -> Any:
        state, model = settle(self, s, o)
        api = self.ctx.api
        kw = []
        for name in self.der_generators:
            api.Generators.Name(name.split(".", 1)[1])
            kw.append(api.Generators.kW())
        settled[o.scenario_id] = (state.state_id, np.array(kw))
        assert isinstance(state, NetworkState)
        return state, model

    data = config(**{"networks.include": ["t/lv"], "networks.load_vmaxpu": 1.12})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(VariantRunner, "run", unsettled)
        mp.setattr(VariantRunner, "settle_no_der", spy)
        from gridfm_datakit_distr.solve.executor import generate

        generate(data, root / "out", catalog=catalog(root), root=root)
    return ClassC(root / "out", settled)


def rows(reader: DatasetReader, table: str) -> dict[int, dict[str, Any]]:
    ids = reader.meta["scenario_id"].to_pylist()
    return {r["scenario_id"]: r for r in reader.rows(table, ids).to_pylist()}


def test_class_c_scenarios_are_solved_from_a_flat_start_and_verified(class_c: ClassC) -> None:
    """``off_setpoint`` at the scenario's state, ``not_converged`` without one at the state of
    ``settle_no_der`` (every PV unit at 0 kW in OpenDSS), stored in ``states/``; flat start,
    verified in OpenDSS."""
    reader = class_c.reader
    meta, opf = rows(reader, "scenarios/scenario_meta"), rows(reader, "opf/opf_meta")
    states = set(read_table(class_c.out / "states" / "states")["state_id"].to_pylist())
    statuses = {r["pf_status"] for r in meta.values()}
    assert {"converged", "off_setpoint", "not_converged"} <= statuses
    c = [s for s, r in meta.items() if r["pf_status"] not in ("converged", "error")]
    for s in c:
        m, o = meta[s], opf[s]
        assert o["opf_class"] == "C"
        if o["opf_status"] == NO_FREE_VARIABLE:  # at night: nothing to move, no state needed
            assert o["opf_state_id"] == m["state_id"]
            continue
        assert o["opf_status"] == SOLVED, o["opf_message"]
        assert o["verified"] is True
        assert o["opf_start"] == "flat"
        assert o["opf_state_id"] in states
        if m["pf_status"] == "off_setpoint":
            assert o["opf_state_id"] == m["state_id"]
            assert s not in class_c.settled
        else:
            assert m["state_id"] is None
            state_id, kw = class_c.settled[s]
            assert o["opf_state_id"] == state_id
            assert kw.size
            assert np.all(kw == 0.0)
    solved = [s for s in c if opf[s]["opf_status"] == SOLVED]
    assert {meta[s]["pf_status"] for s in solved} == {"off_setpoint", "not_converged"}
    for s, r in meta.items():  # class A and B: the scenario's own state
        if r["pf_status"] == "converged":
            assert opf[s]["opf_state_id"] == r["state_id"]


def test_class_c_labels_are_read_at_their_state(class_c: ClassC) -> None:
    """The splits of task ``opf`` keep them, the factor graph gives them without power-flow
    voltages, and the evaluation finds their label feasible at the OPF's state."""
    reader = class_c.reader
    opf = rows(reader, "opf/opf_meta")
    c = sorted(s for s, r in opf.items() if r["opf_class"] == "C" and r["opf_status"] == SOLVED)
    assert c
    splits = make_splits(class_c.out, task="opf", allow_empty=True)  # a few labels
    assert set(c) <= set(splits["scenario_id"].to_pylist())
    pf_splits = make_splits(class_c.out, task="pf", allow_empty=True)
    assert not set(c) & set(pf_splits["scenario_id"].to_pylist())
    graphs = {g.scenario_id: g for g in FactorGraphDataset(class_c.out, task="opf",
                                                          scenario_ids=c)}  # fmt: skip
    assert set(graphs) == set(c)
    for s, g in graphs.items():
        assert g.v_pf_pu is None
        assert g.opf is not None
        assert g.opf.state_id == opf[s]["opf_state_id"]
    if importlib.util.find_spec("torch_geometric") is not None:
        from gridfm_datakit_distr.views.torch_graph import to_hetero_data

        data = to_hetero_data(graphs[c[0]])
        assert not bool(data.has_pf_label)
        assert bool(np.isnan(data["conductor"].y.numpy()).all())
    specs = OPFScenarioSpec.from_dataset(reader, c)
    for sc in reader.scenarios(c, opf_state=True):
        assert sc.state_id == opf[sc.scenario_id]["opf_state_id"]
        spec = specs[sc.scenario_id]
        e = evaluate_opf_scenario(sc, spec, spec.label_dispatch,
                                  model_at_state=reader.state_model(sc))  # fmt: skip
        assert e.feasible, e
        assert abs(e.objective_gap_rel) <= 1e-5


def test_a_power_flow_that_raised_is_no_label(class_c: ClassC) -> None:
    """A power flow that raised after its draws is ``no_pf_label``, not solved, without a state;
    it alone of the class-C rows."""
    reader = class_c.reader
    meta, opf = rows(reader, "scenarios/scenario_meta"), rows(reader, "opf/opf_meta")
    raised = [s for s, r in meta.items() if r["pf_status"] == "error"]
    assert len(raised) == 1
    o = opf[raised[0]]
    assert (o["opf_status"], o["opf_class"], o["opf_state_id"]) == ("no_pf_label", "C", None)
    no_label = [s for s, r in opf.items() if r["opf_status"] == "no_pf_label"]
    assert no_label == raised
