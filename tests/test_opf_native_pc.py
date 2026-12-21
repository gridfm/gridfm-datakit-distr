"""The OPF with a network's own generators, PV systems and storage units (needs the ``opf``
extra): fixed injections at the power OpenDSS gives them in the scenario's power flow, never
controls, never set. Labels next to placed PV, wind, storage and DG units, a closed switch and a
rated transformer, of classes A, B and C; a network with nothing but its own units; own units at
the source bus, whose current enters the source's power."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.load import validate_config
from gridfm_datakit_distr.engine.context import DssContext, complex_from_interleaved
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_predictions
from gridfm_datakit_distr.evaluation.factor_graph import denormalize_opf_dispatch
from gridfm_datakit_distr.evaluation.opf import evaluate_opf_scenario
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.opf import labels as labels_module
from gridfm_datakit_distr.opf.labels import OPFLabeller, OPFRow
from gridfm_datakit_distr.opf.problem import OPFProblem, OPFResult, economic
from gridfm_datakit_distr.opf.support import (
    FIXED_FEASIBLE,
    NO_FREE_VARIABLE,
    SOLVED,
    OPFBounds,
    is_opf_label,
    live_source,
)
from gridfm_datakit_distr.opf.verify import Verification, solved_dispatch
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.factor_graph import (
    DEVICE_KINDS,
    FactorGraphDataset,
    kcl_residual,
    opf_objective,
    source_power_pu,
)
from tests.circuits import FOUR_WIRE, OPF_FEEDER, OPF_LOADS, write_circuit
from tests.test_native_pv_storage import OWN_UNITS
from tests.test_native_pv_storage import config as own_config
from tests.test_opf_problem import assert_exact_derivatives

OWN_CLASSES = ("generator", "pvsystem", "storage")
ENGINE_CLASSES = ("Generator", "PVSystem", "Storage")
TOLERANCE_PU = 1e-6

# An 11/0.4 kV Dyn transformer rated 100 kVA, a 4-wire LV feeder through a closed switch, ten
# single-phase customers and the network's own units: a three-phase wye generator on the
# neutral, PV systems (one phase to the neutral with an efficiency curve, a delta at a power
# factor, an open delta) and storage units discharging (wye on the neutral), charging (delta)
# and idling (open delta), each with a voltage window from 0.8 to 1.2 pu.
MIXED = {
    "master.dss": """\
Clear
New Circuit.mix basekv=11 pu=1.0 phases=3 bus1=mv angle=0 MVAsc3=100 MVAsc1=100
New Transformer.t windings=2 Buses=[mv.1.2.3 lv.1.2.3.4] Conns=[Delta Wye] kVs=[11 0.4]
~ kVAs=[100 100] XHL=4 %Rs=[0.5 0.5] Rneut=1 Xneut=0
New Linecode.lc4 nphases=4 units=km
~ rmatrix=(0.5 | 0.1 0.5 | 0.1 0.1 0.5 | 0.1 0.1 0.1 0.6)
~ xmatrix=(0.3 | 0.1 0.3 | 0.1 0.1 0.3 | 0.1 0.1 0.1 0.35)
~ cmatrix=(0 | 0 0 | 0 0 0 | 0 0 0 0)
New Line.l1 bus1=lv.1.2.3.4 bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.15 units=km
New Line.sw bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 switch=yes
New Line.l3 bus1=b2.1.2.3.4 bus2=b3.1.2.3.4 phases=4 linecode=lc4 length=0.3 units=km
New Load.h5 bus1=b2.2.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h1 bus1=b1.1.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h10 bus1=b3.1.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New Load.h2 bus1=b1.2.4 phases=1 kV=0.23 kW=4 kvar=1 model=1
New Load.h9 bus1=b3.3.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h3 bus1=b1.3.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New Load.h8 bus1=b3.2.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h4 bus1=b2.1.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h7 bus1=b3.1.4 phases=1 kV=0.23 kW=4 kvar=1 model=1
New Load.h6 bus1=b2.3.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New XYCurve.eff npts=4 xarray=[0.1 0.2 0.4 1.0] yarray=[0.86 0.9 0.93 0.97]
New Generator.g bus1=b1.1.2.3.4 phases=3 kV=0.4 kW=3 kvar=1 model=1 vminpu=0.8 vmaxpu=1.2
New PVSystem.pv_w1 bus1=b2.2.4 phases=1 kV=0.23 kVA=4 Pmpp=3 irradiance=0.9 EffCurve=eff
~ vminpu=0.8 vmaxpu=1.2
New PVSystem.pv_d3 bus1=b3.1.2.3 phases=3 conn=delta kV=0.4 kVA=5 Pmpp=4 irradiance=0.8
~ pf=0.95 vminpu=0.8 vmaxpu=1.2
New PVSystem.pv_d2 bus1=b3.3.1.2 phases=2 conn=delta kV=0.4 kVA=3 Pmpp=3 irradiance=0.6
~ vminpu=0.8 vmaxpu=1.2
New Storage.st_dis bus1=b2.1.2.3.4 phases=3 kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=DISCHARGING %Discharge=50 kvar=1 vminpu=0.8 vmaxpu=1.2
New Storage.st_chg bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=CHARGING %Charge=50 vminpu=0.8 vmaxpu=1.2
New Storage.st_idl bus1=b3.2.3.1 phases=2 conn=delta kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=IDLING vminpu=0.8 vmaxpu=1.2
Set VoltageBases=[11 0.4]
CalcVoltageBases
""",
}
OWN_NAMES = ("Generator.g", "PVSystem.pv_d2", "PVSystem.pv_d3", "PVSystem.pv_w1",
             "Storage.st_chg", "Storage.st_dis", "Storage.st_idl")  # fmt: skip
"""The network's own units in stored order: generators, PV systems, storage units, by name."""
UNSETTLED = 2
"""Scenarios ``s`` with ``s % 6 == UNSETTLED`` (two daytime scenarios, the placed PV curtailed in
the others) are made to end unsettled, without a state: class C at the state
:meth:`VariantRunner.settle_no_der` reaches with the placed units at zero."""


def mixed_config(master: Path) -> dict[str, Any]:
    return {
        "dataset_name": "own_opf",
        "networks": {"include": ["own/mix"], "custom": [{"id": "own/mix", "master": str(master)}]},
        "variants": {"n_variants": 1},
        "scenarios": {"n_scenarios_per_variant": 12, "source_voltage_pu": 1.0},  # exact in float32
        "pv": {"penetration": 0.6, "kwp": 25.0},
        "wind": {"penetration": 0.3, "kw": 5.0},
        "storage": {"share": 0.4, "kw": 3.0},
        "dg": {},
        "opf": {},
        "settings": {"seed": 3, "chunk_size": 6, "num_processes": 1},
    }


@dataclass(frozen=True)
class Held:
    """One verified dispatch: the own units' output the OPF held fixed (VA, generation positive),
    the power each delivers in OpenDSS at that dispatch, and its engine ``kW + j kvar`` before
    and after the verification."""

    fixed: np.ndarray
    delivered: np.ndarray
    before: np.ndarray
    after: np.ndarray


@dataclass(frozen=True)
class Mixed:
    out: Path
    held: dict[int, Held]
    settled: dict[int, np.ndarray]
    """Class-C scenarios: the own units' output after ``settle_no_der`` (VA)."""


def own_power(ctx: DssContext, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Each own unit's engine ``kW + j kvar`` and the power it delivers (VA, generation
    positive), in ``names`` order."""
    out: dict[str, tuple[complex, complex]] = {}
    for cls in ENGINE_CLASSES:
        s_set, taken = ctx.enabled_setpoints(cls)
        for name, a, b in zip(ctx.enabled_names(cls), s_set, taken, strict=True):
            out[name.lower()] = (1e3 * complex(a), -1e3 * complex(b))
    return (np.array([out[n.lower()][0] for n in names]),
            np.array([out[n.lower()][1] for n in names]))  # fmt: skip


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> Mixed:
    """The dataset, every verification checked against the own units in OpenDSS: at the dispatch,
    after the label's own verification, each delivers the output the OPF held it at."""
    root = tmp_path_factory.mktemp("mixed")
    master = write_circuit(root / "circuit", MIXED)
    run, label, solve = VariantRunner.run, OPFLabeller.label, OPFProblem.solve
    settle, real_verify = VariantRunner.settle_no_der, labels_module.verify
    current: dict[str, Any] = {}
    held: dict[int, Held] = {}
    settled: dict[int, np.ndarray] = {}

    def unsettled(self: VariantRunner, s: int) -> ScenarioOutcome:
        o = run(self, s)
        if s % 6 != UNSETTLED:
            return o
        return replace(o, pf_status="not_converged", state_id=None, origin=None, v=None,
                       residual_rel=None, message="controls did not settle")  # fmt: skip

    def tracked(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        current["sid"] = o.scenario_id
        return label(self, o)

    def settling(self: VariantRunner, s: int, o: ScenarioOutcome) -> Any:
        found = settle(self, s, o)
        p, q = self.native_outputs()
        assert p is not None
        assert q is not None
        settled[o.scenario_id] = p + 1j * q
        return found

    def solving(self: OPFProblem, **kwargs: Any) -> OPFResult:
        current["fixed"] = np.asarray(kwargs["p_fixed_w"]) + 1j * np.asarray(kwargs["q_fixed_var"])
        assert self.fixed_names == OWN_NAMES
        return solve(self, **kwargs)

    def checked(
        ctx: DssContext, model: ElectricalModel, bounds: OPFBounds, result: OPFResult
    ) -> Verification:
        before, _ = own_power(ctx, OWN_NAMES)
        check = real_verify(ctx, model, bounds, result)
        p = np.r_[result.pv_p_w, result.wind_p_w, result.bess_p_w, result.dg_p_w]
        q = np.r_[result.pv_q_var, result.wind_q_var, result.bess_q_var, result.dg_q_var]
        with solved_dispatch(ctx, model, bounds.control_names, p, q) as solved:
            assert solved is not None
            _, delivered = own_power(ctx, OWN_NAMES)
        after, _ = own_power(ctx, OWN_NAMES)
        held[current["sid"]] = Held(current["fixed"], delivered, before, after)
        return check

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(VariantRunner, "run", unsettled)
        mp.setattr(VariantRunner, "settle_no_der", settling)
        mp.setattr(OPFLabeller, "label", tracked)
        mp.setattr(OPFProblem, "solve", solving)
        mp.setattr(labels_module, "verify", checked)
        generate(validate_config(mixed_config(master)), root / "out")
    return Mixed(root / "out", held, settled)


def meta_of(out: Path) -> dict[int, dict[str, Any]]:
    return {r["scenario_id"]: r for r in read_table(out / "opf/opf_meta").to_pylist()}


def own_rows(out: Path) -> dict[int, np.ndarray]:
    """Per scenario, the own units' stored ``p_w + j q_var`` (float32), in stored order."""
    reader = DatasetReader(out)
    variant = dict(zip(reader.meta["scenario_id"].to_pylist(),
                       reader.meta["variant_id"].to_pylist(), strict=True))  # fmt: skip
    found: dict[int, list[complex]] = {}
    for r in read_table(out / "scenarios/der").to_pylist():
        if r["der_type"] in OWN_CLASSES:
            name = reader.variant(variant[r["scenario_id"]]).model.elements[r["element_idx"]].name
            assert name == OWN_NAMES[len(found.get(r["scenario_id"], []))]
            found.setdefault(r["scenario_id"], []).append(complex(r["p_w"], r["q_var"]))
    return {s: np.array(v) for s, v in found.items()}


def test_the_own_units_are_fixed_injections_of_verified_labels(mixed: Mixed) -> None:
    """Every scenario, of class A, B or C, is solved and verified; the own units are no controls
    (no ``opf_der`` row) and, in OpenDSS at each verified dispatch, deliver the output the OPF
    held them at: their power flow's, stored in ``scenarios/der``, or for class C the output after
    ``settle_no_der``, which is the same. The verification leaves their engine values as they
    were. The stored tables replay each label's voltages, own units included."""
    assert Manifest.load(mixed.out).networks[0]["opf_not_supported"] is None
    meta = meta_of(mixed.out)
    assert {r["opf_class"] for r in meta.values()} == {"A", "B", "C"}
    assert all(r["opf_status"] == SOLVED and r["verified"] for r in meta.values())
    assert max(r["verify_max_dv_pu"] for r in meta.values()) <= TOLERANCE_PU  # measured 3.4e-10
    assert mixed.held.keys() == meta.keys()
    stored = own_rows(mixed.out)
    worst = 0.0
    for sid, h in mixed.held.items():
        assert h.fixed == pytest.approx(stored[sid], rel=1e-6, abs=1e-3)  # float32
        np.testing.assert_array_equal(h.before, h.after)
        assert h.before == pytest.approx(h.fixed, rel=1e-12)
        scale = np.maximum(np.abs(h.fixed), 1.0)
        worst = max(worst, float(np.max(np.abs(h.delivered - h.fixed) / scale)))
    assert worst <= 1e-6, worst  # the setpoint check's tolerance; measured 9.4e-11
    c = sorted(s for s, r in meta.items() if r["opf_class"] == "C")
    assert sorted(mixed.settled) == c
    assert len(c) == 2
    for sid in c:
        np.testing.assert_array_equal(mixed.settled[sid], mixed.held[sid].fixed)
        assert meta[sid]["opf_start"] == "flat"
    reader = DatasetReader(mixed.out)
    variant = reader.variant(reader.meta["variant_id"][0].as_py())
    own = {e.idx for e in variant.model.elements if e.name in OWN_NAMES}
    assert len(own) == len(OWN_NAMES)
    der = read_table(mixed.out / "scenarios/der").to_pylist()
    kinds = {(r["scenario_id"], r["element_idx"]): r["der_type"] for r in der}
    opf_der = read_table(mixed.out / "opf/opf_der").to_pylist()
    assert not own & {r["element_idx"] for r in opf_der}
    assert {kinds[r["scenario_id"], r["element_idx"]] for r in opf_der} == {"pv", "wind", "bess",
                                                                            "dg"}  # fmt: skip
    placed = Counter(r["scenario_id"] for r in der if r["der_type"] not in OWN_CLASSES)
    assert Counter(r["scenario_id"] for r in opf_der) == placed
    assert label_replay(mixed.out) <= TOLERANCE_PU


def label_replay(out: Path) -> float:
    """Largest closed-loop error of the OPF labels (pu): each scenario's stored tables, its own
    units at their stored output, the placed ones at the label's dispatch, against the label's
    voltages."""
    reader = DatasetReader(out)
    ids = reader.meta["scenario_id"].to_pylist()
    opf = reader.opf(ids)
    der: dict[int, dict[int, complex]] = {}
    for r in opf["opf/opf_der"].to_pylist():
        der.setdefault(r["scenario_id"], {})[r["element_idx"]] = -complex(r["p_w"], r["q_var"])
    nodes = opf["opf/opf_node_results"].sort_by([("scenario_id", "ascending"),
                                                 ("node_idx", "ascending")])  # fmt: skip
    v_of: dict[int, list[complex]] = {}
    for r in nodes.to_pylist():
        v_of.setdefault(r["scenario_id"], []).append(complex(r["v_re"], r["v_im"]))
    worst = 0.0
    for sc in reader.scenarios(sorted(v_of), opf_state=True):
        drawn = {**sc.s_drawn, **der.get(sc.scenario_id, {})}
        labelled = replace(sc, s_drawn=drawn, v=np.array(v_of[sc.scenario_id]))
        worst = max(worst, closed_loop(labelled).max_dv_pu)
    return worst


def test_the_curtailment_counts_the_placed_pv_and_wind_alone(mixed: Mixed) -> None:
    """``curtailment_w`` is ``Σ (min(p_avail, s_rated) - p_opf)`` over the placed PV and wind
    units, never an own PV system, generator or storage unit; the daytime labels curtail."""
    der = read_table(mixed.out / "scenarios/der").to_pylist()
    units = {(r["scenario_id"], r["element_idx"]): r for r in der}
    opf_der = read_table(mixed.out / "opf/opf_der").to_pylist()
    curtailed = 0
    for sid, m in meta_of(mixed.out).items():
        unused = sum(
            min(u["p_avail_w"], u["s_rated_va"]) - r["p_w"]
            for r in opf_der
            if r["scenario_id"] == sid
            and (u := units[sid, r["element_idx"]])["der_type"] in ("pv", "wind")
        )
        assert m["curtailment_w"] == pytest.approx(unused, abs=0.05)  # float32 rows
        curtailed += m["curtailment_w"] > 1e3
    assert curtailed >= 3


def test_the_labels_evaluate_feasible_at_their_objective(mixed: Mixed, tmp_path: Path) -> None:
    """The labels' dispatches, as predictions: feasible at the label's objective, by
    ``evaluate_predictions`` and by ``evaluate_opf_scenario`` scenario by scenario; the own units
    are no controls of the spec and replay at their stored output."""
    reader = DatasetReader(mixed.out)
    ids = reader.meta["scenario_id"].to_pylist()
    specs = OPFScenarioSpec.from_dataset(reader, ids)
    gaps = []
    for sc in reader.scenarios(ids, opf_state=True):
        spec = specs[sc.scenario_id]
        assert not set(spec.names) & set(OWN_NAMES)
        e = evaluate_opf_scenario(sc, spec, spec.label_dispatch,
                                  model_at_state=reader.state_model(sc))  # fmt: skip
        assert e.feasible, e
        gaps.append(abs(e.objective_gap_rel))
    assert max(gaps) <= 1e-5, max(gaps)  # float32 set-points; measured 2.3e-6
    predictions = tmp_path / "pred.parquet"
    columns = ["scenario_id", "element_idx", "p_w", "q_var"]
    pq.write_table(read_table(mixed.out / "opf/opf_der").select(columns), predictions)
    result = evaluate_predictions(mixed.out, predictions, "opf")
    m = result.metrics.to_dict()
    assert result.n_scenarios == len(ids)
    assert m["feasibility_rate"] == 1.0
    assert max(abs(m["objective_gap_rel"]["min"]), abs(m["objective_gap_rel"]["max"])) <= 1e-5


def test_the_factor_graph_reads_the_labels(mixed: Mixed) -> None:
    """The own units are devices of their kind at their stored output, no controls of the OPF
    targets; the dispatch goes back to the spec's label; Kirchhoff holds at the OPF's voltages
    with the own units at their output; the objective follows from the stored values."""
    reader = DatasetReader(mixed.out)
    graphs = list(FactorGraphDataset(mixed.out, task="opf"))
    assert len(graphs) == len(reader.meta)
    stored = own_rows(mixed.out)
    worst_kcl = worst_objective = 0.0
    for g in graphs:
        o, dev = g.opf, g.static.devices
        assert o is not None
        kinds = [DEVICE_KINDS[k] for k in dev.kind]
        mine = [d for d, name in enumerate(dev.names) if name in OWN_NAMES]
        assert sorted(dev.names[d] for d in mine) == sorted(OWN_NAMES)
        assert {kinds[d] for d in mine} == set(OWN_CLASSES)
        assert not set(mine) & set(o.unit_device.tolist())
        p, q = g.opf_device_power()
        drawn = -(p[mine] + 1j * q[mine]) * g.static.s_base_va
        by_name = dict(zip(OWN_NAMES, stored[g.scenario_id], strict=True))
        assert drawn == pytest.approx([by_name[dev.names[d]] for d in mine], abs=1e-6)
        spec = OPFScenarioSpec.from_dataset(reader, [g.scenario_id])[g.scenario_id]
        assert tuple(dev.names[d] for d in o.unit_device) == spec.names
        d = denormalize_opf_dispatch(g, o.p_pu, o.q_pu)
        for name in ("pv", "wind", "bess", "dg"):
            for part in ("p_w", "q_var"):
                label = getattr(spec.label_dispatch, f"{name}_{part}")
                assert np.allclose(getattr(d, f"{name}_{part}"), label, rtol=1e-15, atol=0)
        worst_kcl = max(worst_kcl, kcl_residual(g, o.v_pu, p, q).backward())
        f = opf_objective(g, o.v_pu, o.p_pu, o.q_pu)
        worst_objective = max(worst_objective, abs(f - o.objective) / max(abs(o.objective), 1.0))
    assert worst_kcl <= 1e-7, worst_kcl  # measured 3.3e-9: float32 set-points
    assert worst_objective <= 1e-6, worst_objective  # measured 1.2e-7


# ----------------------------------------------------------- nothing but the own units


def test_with_only_its_own_units_a_scenario_is_fixed_or_has_nothing_free(tmp_path: Path) -> None:
    """No placed unit, the network's own generator, PV systems and storage units fixed: a class-A
    scenario is ``fixed_feasible``, its power flow the label (verified, voltages the power
    flow's), a class-B one (the source just below the bounds) ``no_free_variable``, as is one of
    class C (an own unit below its window); no ``opf_der`` row."""
    master = write_circuit(tmp_path / "circuit", FOUR_WIRE)
    master.write_text(
        master.read_text().replace("Set VoltageBases", OWN_UNITS + "Set VoltageBases")
    )
    raw = own_config(master, opf={}, pv={"penetration": 0.0})
    raw["scenarios"] = {
        "n_scenarios_per_variant": 6,
        "source_voltage_pu": {"distribution": "choice", "values": [1.0, 0.935]},
    }
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    assert Manifest.load(out).networks[0]["opf_not_supported"] is None
    meta = meta_of(out)
    found = {(r["opf_status"], r["opf_class"]) for r in meta.values()}
    assert {(FIXED_FEASIBLE, "A"), (NO_FREE_VARIABLE, "B")} <= found
    assert found <= {(FIXED_FEASIBLE, "A"), (NO_FREE_VARIABLE, "B"), (NO_FREE_VARIABLE, "C")}
    fixed = [s for s, r in meta.items() if r["opf_status"] == FIXED_FEASIBLE]
    assert all(meta[s]["verified"] and meta[s]["verify_max_dv_pu"] == 0.0 for s in fixed)
    assert read_table(out / "opf/opf_der").num_rows == 0
    nodes = read_table(out / "opf/opf_node_results")
    pf = read_table(out / "scenarios/node_results")
    keys = [("scenario_id", "ascending"), ("node_idx", "ascending")]
    assert set(nodes["scenario_id"].to_pylist()) == set(fixed)
    pf = pf.filter(pc.is_in(pf["scenario_id"], nodes["scenario_id"].unique())).sort_by(keys)
    assert nodes.sort_by(keys)["v_re"].equals(pf["v_re"])
    assert label_replay(out) <= TOLERANCE_PU


# ----------------------------------------------------------- own units at the source bus

AT_SOURCE = """\
New Generator.g_src bus1=src.1.2.3.4 phases=3 kV=0.4 kW=3 kvar=1 model=1 vminpu=0.5 vmaxpu=1.5
New PVSystem.pv_src bus1=src.1.2.3 phases=3 conn=delta kV=0.4 kVA=5 Pmpp=5 irradiance=0.8
~ vminpu=0.5 vmaxpu=1.5
New Storage.st_src bus1=src.1.2.3 phases=3 kV=0.4 kWrated=4 kWhrated=10 %stored=50
~ State=DISCHARGING %Discharge=75 kvar=-1 vminpu=0.5 vmaxpu=1.5
"""
"""A generator (wye on the source's neutral), a PV system (delta) and a storage unit (wye to
ground) on the source's own nodes: 10 kW, more than the loads draw."""


def at_source(circuit: dict[str, str]) -> dict[str, str]:
    master = circuit["master.dss"]
    return {"master.dss": master.replace("Set VoltageBases", AT_SOURCE + "Set VoltageBases")}


def dss_source_power(ctx: DssContext, e_v: np.ndarray) -> tuple[float, float]:
    """The power the solved circuit's source delivers (W): at its terminal, and at its ideal
    voltages ``e_v`` (V), ``Re(E^H I_s)``, ``I_s`` the current it sends into the network."""
    ctx.activate_element("Vsource.source")
    i_s = -complex_from_interleaved(ctx.api.CktElement.Currents())[: e_v.size]
    terminal = -1e3 * complex_from_interleaved(ctx.api.CktElement.Powers())[: e_v.size].sum()
    return float(terminal.real), float(np.real(np.vdot(e_v, i_s)))


@pytest.mark.parametrize("at", ["terminal", "ideal"])
def test_own_units_at_the_source_bus_enter_the_source_power(tmp_path: Path, at: str) -> None:
    """Own units on the source's nodes: their branch currents are in the source rows' ``I_s``,
    so the source's power the OPF prices, at its terminal or at its ideal voltages, is OpenDSS's
    at the verified dispatch and the evaluation's at the OPF's voltages (10 kW of own output
    missing from it would be off by more than the source delivers). The Jacobian and Hessian
    Ipopt receives are exact with them. Then a dataset of the network: each label's
    ``source_p_w`` is the evaluation's and the factor graph's from its stored voltages."""
    write_circuit(tmp_path / "src", at_source(OPF_FEEDER))
    prepared = prepare_network(Network(id="t/s", source="src", master="master.dss"), root=tmp_path)
    model, ctx = prepared.model, prepared.ctx
    source = read_source(ctx, model)
    problem = OPFProblem(model, source, 0.5, 1.5, source_power_at=at,  # type: ignore[arg-type]
                         export_split=True)  # fmt: skip
    assert problem.fixed_names == ("Generator.g_src", "PVSystem.pv_src", "Storage.st_src")
    assert problem.pv_names == ("Generator.pv_h2", "Generator.pv_h3")
    own_nodes = set(problem._lb[problem._lb[:, 2] >= len(problem.load_names), :2].ravel())
    assert set(source.nodes.tolist()) <= own_nodes
    rng = np.random.default_rng(5)
    ng = problem._ng
    c1, c2, cq = rng.uniform(0, 1, 1 + ng), rng.uniform(0.1, 1, 1 + ng), rng.uniform(0.1, 1, ng)
    par = problem.parameters(1.02, 0.02, 2.2, c1, c2, cq=cq, export=(0.3 * c1[0], 0.4))
    assert_exact_derivatives(problem, par, rng)
    own, _ = own_power(ctx, problem.fixed_names)
    assert own.real.sum() == pytest.approx(10e3, rel=1e-3)
    customers = customers_of(prepared)
    costs = economic(2)
    costs = replace(costs, source_c1_export=0.5)
    result = problem.solve(
        source_v_pu=1.0, load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=[2e3, 2e3],
        pv_s_rated_va=[2.5e3, 2.5e3], costs=costs, p_fixed_w=own.real, q_fixed_var=own.imag,
    )  # fmt: skip
    assert result.solved, result.status
    assert result.source_p_w < 0  # the own units export through the source
    p = np.r_[result.pv_p_w]
    q = np.r_[result.pv_q_var]
    with solved_dispatch(ctx, model, problem.bounds.control_names, p, q) as solved:
        assert solved is not None
        v, report = solved
        assert report.passes()
        terminal, ideal = dss_source_power(ctx, source.e_v)
    assert np.max(np.abs(v - result.v) / model.base_v()) <= TOLERANCE_PU
    dss = terminal if at == "terminal" else ideal
    assert ideal - terminal > 0  # the source impedance's loss
    assert result.source_p_w == pytest.approx(dss, rel=1e-9)  # measured 4.3e-11
    evaluated = source_active_power(live_source(model, source), result.v, 1.0, 0.0, None,
                                    at=at)  # type: ignore[arg-type]  # fmt: skip
    assert result.source_p_w == pytest.approx(evaluated, rel=1e-9)  # measured 2.0e-12

    master = write_circuit(tmp_path / "circuit", at_source(OPF_LOADS))
    raw = {
        "dataset_name": "src", "variants": {"n_variants": 1},
        "networks": {"include": ["own/s"], "custom": [{"id": "own/s", "master": str(master)}]},
        "scenarios": {"n_scenarios_per_variant": 4, "source_voltage_pu": 1.0},
        "pv": {"penetration": 1.0, "kwp": 6.0}, "opf": {"source_power_at": at},
        "settings": {"seed": 2, "num_processes": 1},
    }  # fmt: skip
    out = tmp_path / "out"
    generate(validate_config(raw), out)
    meta = meta_of(out)
    assert all(is_opf_label(r["opf_status"], r["verified"]) for r in meta.values())
    reader = DatasetReader(out)
    graphs = {g.scenario_id: g for g in FactorGraphDataset(out, task="opf")}
    assert graphs.keys() == meta.keys()
    for sc in reader.scenarios(sorted(meta), opf_state=True):
        stored = meta[sc.scenario_id]["source_p_w"]
        g = graphs[sc.scenario_id]
        assert g.opf is not None
        var = sc.variant
        v_opf = g.opf.v_pu[:, 0] + 1j * g.opf.v_pu[:, 1]
        stored_source = Source(nodes=var.source_nodes, y_s=var.y_s, e_v=var.e_v)
        found = source_active_power(stored_source, v_opf * var.base_v, 1.0, 0.0, None,
                                    at=at)  # type: ignore[arg-type]  # fmt: skip
        assert found == pytest.approx(stored, rel=1e-9)  # measured 1.4e-12
        graph = source_power_pu(g, g.opf.v_pu) * g.static.s_base_va
        assert graph == pytest.approx(stored, rel=1e-9)  # measured 1.0e-12
