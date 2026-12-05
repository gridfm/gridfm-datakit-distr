"""A class-A power flow is a feasible point of its OPF (needs the ``opf`` extra).

Class A says that the uncontrolled power flow keeps every bounded voltage, transformer and rated
line within the OPF's limits; the power flow is then the OPF's fallback start and, with nothing
free, its label. That holds only if the power flow's dispatch also lies within the units' own limits
(available power, reactive range, rating, DG capacity). Each class-A scenario's power flow is
taken as the NLP's point and checked against every variable bound and constraint row of the
NLP the labeller builds, over the reactive modes, storage, dispatchable generators, an
unbalanced source and a line ampacity.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.opf.labels import OPFLabeller, OPFRow
from gridfm_datakit_distr.opf.problem import PowerFlowStart
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome
from tests.circuits import dg_catalog, line_catalog, opf_catalog
from tests.test_opf_labels import config

TOL = 1e-6
"""Largest violation accepted, in the NLP's per-unit scaling (the verification's tolerance)."""

CONFIGS: dict[str, tuple[Any, dict[str, Any]]] = {
    # tan(acos 0.85) = 0.62 > 0.44: the reactive limit, not the power factor, sets q at high output
    "power_factor": (opf_catalog, {"der.pv.kwp": 5.0, "der.pv.power_factor": 0.85}),
    "uniform": (
        opf_catalog,
        {"der.pv.kwp": 5.0, "der.pv.reactive_mode": "uniform", "der.pv.reactive_threshold": 0.0},
    ),
    "storage_dg": (
        dg_catalog,
        {
            "networks.include": ["t/dg"], "der.pv.kwp": 3.0, "der.storage": {"share": 0.5},
            "der.dg": {"enabled": True},
            "scenarios.dg_profile": {"availability": {"distribution": "choice",
                                                      "values": [0.0, 0.5, 1.0],
                                                      "weights": [0.3, 0.3, 0.4]}},
        },
    ),
    "unbalanced_source": (opf_catalog, {"der.pv.kwp": 5.0, "scenarios.source_unbalance": 0.02}),
    # Line.l2 at 15 A: binding in a quarter of the scenarios, class A in the others
    "rated_line": (partial(line_catalog, amps=15.0), {"der.pv.kwp": 5.0}),
}  # fmt: skip


class _Captured(Exception):
    pass


def violation(labeller: OPFLabeller, o: ScenarioOutcome, row: OPFRow) -> float:
    """The largest violation of the NLP's bounds and rows at ``o``'s power flow (per unit)."""
    assert o.v is not None
    assert row.costs is not None
    problem = labeller._problem(str(o.state_id))
    n_pv, n_dg = len(labeller.units), len(labeller.dg_units)
    p_avail = o.pv_p_avail_w if o.pv_p_avail_w is not None else np.zeros(n_pv)
    start = PowerFlowStart(
        v=o.v,
        pv_p_w=o.pv_p_w if o.pv_p_w is not None else np.zeros(n_pv),
        pv_q_var=o.pv_q_var if o.pv_q_var is not None else np.zeros(n_pv),
        dg_p_w=o.dg_p_w if o.dg_p_w is not None else np.zeros(n_dg),
        dg_q_var=np.zeros(n_dg),
    )
    nlp: dict[str, Any] = {}

    def capture(**kwargs: Any) -> Any:  # the solver's inputs, without solving
        nlp.update(kwargs)
        raise _Captured

    solver, problem._solver = problem._solver, capture
    try:
        problem.solve(
            source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
            pv_p_avail_w=p_avail, pv_s_rated_va=labeller.s_rated_va, costs=row.costs,
            pv_q_max_var=[u.q_max_var(float(p)) for u, p in zip(labeller.units, p_avail,
                                                                 strict=True)],
            start=start, bess_p_w=o.bess_p_w if o.bess_p_w is not None else np.zeros(0),
            dg_p_max_w=o.dg_p_avail_w if o.dg_p_avail_w is not None else np.zeros(n_dg),
            source_u2=o.source_u2, source_u2_angle_rad=o.source_u2_angle_rad,
        )  # fmt: skip
    except _Captured:
        pass
    finally:
        problem._solver = solver
    x = nlp["x0"]  # the power flow in the NLP's variables, ideal grounds at 0
    g = np.asarray(solver.get_function("nlp_g")(x=x, p=nlp["p"])["g"], dtype=np.float64).ravel()
    gaps = (nlp["lbx"] - x, x - nlp["ubx"], nlp["lbg"] - g, g - nlp["ubg"])
    return float(max(np.max(gap, initial=-np.inf) for gap in gaps))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_class_a_power_flow_is_a_feasible_point_of_the_opf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    make_catalog, changes = CONFIGS[name]
    worst: list[float] = []
    errors: list[str] = []  # a raise in the labeller would only fail its unit
    real = OPFLabeller.label

    def spy(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        row = real(self, o)
        if row.opf_class == "A":
            try:
                worst.append(violation(self, o, row))
            except Exception as exc:
                errors.append(repr(exc))
        return row

    monkeypatch.setattr(OPFLabeller, "label", spy)
    data = config(**{"networks.include": ["t/lv"], "scenarios.n_scenarios_per_variant": 16,
                     **changes})  # fmt: skip
    generate(data, tmp_path / "out", catalog=make_catalog(tmp_path), root=tmp_path)
    assert not errors
    assert len(worst) >= 4
    assert max(worst) <= TOL
