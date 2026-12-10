"""The Kron view of stored scenarios: the phase-node principal submatrix, solved engine-free."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp

from gridfm_datakit_distr.io.reader import DatasetReader, ScenarioData
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import fixed_point
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve, phase_nodes
from tests.test_executor import catalog, config


@pytest.fixture(scope="module")
def scenarios(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[ScenarioData]]:
    """The converged scenarios of t/feeder (four-wire) and t/reg (three-wire), by network."""
    root = tmp_path_factory.mktemp("kron")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    reader = DatasetReader(root / "out")
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    out: dict[str, list[ScenarioData]] = {"t/feeder": [], "t/reg": []}
    for sc in reader.scenarios(ids):
        out[sc.variant.model.network_id].append(sc)
    assert all(out.values())
    return out


def is_neutral(sc: ScenarioData) -> np.ndarray:
    return np.array([n.conductor == "n" for n in sc.variant.model.nodes])


def test_the_view_keeps_every_node_but_the_neutrals_in_order(
    scenarios: dict[str, list[ScenarioData]],
) -> None:
    sc = scenarios["t/feeder"][0]
    model = sc.variant.model
    p = phase_nodes(model)
    assert p.tolist() == [n.idx for n in model.nodes if n.conductor != "n"]
    assert 0 < p.size < model.n_nodes
    view = kron_reduce(sc)
    names = [n.opendss_node for n in view.variant.model.nodes]
    assert names == [model.nodes[k].opendss_node for k in p]
    assert [n.idx for n in view.variant.model.nodes] == list(range(p.size))
    assert sc.y_state is not None
    assert view.y_state is not None
    assert (view.y_state != sc.y_state[p][:, p]).nnz == 0
    assert view.v is not None
    assert sc.v is not None
    assert np.array_equal(view.v, sc.v[p])


def test_a_network_without_neutral_is_its_own_view(
    scenarios: dict[str, list[ScenarioData]],
) -> None:
    for sc in scenarios["t/reg"]:
        assert not is_neutral(sc).any()
        assert kron_reduce(sc) is sc
        k = kron_solve(sc)
        assert np.array_equal(k.nodes, np.arange(sc.variant.model.n_nodes))
        assert k.max_dv_pu is not None
        assert k.max_dv_pu <= 1e-6  # the stored truth, as the closed loop


def test_the_view_is_the_limit_of_a_neutral_bonded_to_ground(
    scenarios: dict[str, list[ScenarioData]],
) -> None:
    """A conductance ``G`` from every neutral node to ground in the full model moves its phase
    voltages to the view's as ``1/G``: ``V_n = 0`` is the principal submatrix."""
    for sc in scenarios["t/feeder"]:
        neutral = is_neutral(sc)
        assert sc.y_state is not None
        k = kron_solve(sc)
        p, base = k.nodes, sc.variant.base_v[k.nodes]
        errors = []
        for g in (1e7, 1e9):
            bonded = replace(sc, y_state=sc.y_state + sp.diags(np.where(neutral, g, 0.0)))
            v, _ = fixed_point(bonded)
            errors.append(float(np.max(np.abs(v[p] - k.v) / base)))
        assert errors[1] < 1e-9, errors
        assert errors[0] / errors[1] == pytest.approx(100, rel=0.05)  # measured 99.9-100.0
        # the view differs from the four-wire truth by the neutral's voltage rise: 4e-4..2e-3 pu
        assert k.max_dv_pu is not None
        assert 1e-5 < k.max_dv_pu < 0.05


def test_a_source_or_unit_on_a_neutral_is_refused(
    scenarios: dict[str, list[ScenarioData]],
) -> None:
    sc = scenarios["t/feeder"][0]
    neutral = np.flatnonzero(is_neutral(sc))
    on_neutral = np.full(sc.variant.source_nodes.size, neutral[0])
    with pytest.raises(ValueError, match="source has a terminal on a neutral"):
        kron_reduce(replace(sc, variant=replace(sc.variant, source_nodes=on_neutral)))
    idx = next(iter(sc.variant.branches))
    flipped = {**sc.variant.branches, idx: [(int(neutral[0]), sc.variant.branches[idx][0][0])]}
    with pytest.raises(ValueError, match="starts on a neutral"):
        kron_reduce(replace(sc, variant=replace(sc.variant, branches=flipped)))


def test_the_view_imports_no_engine() -> None:
    code = (
        "import sys, gridfm_datakit_distr.views.kron\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('opendssdirect', 'dss', 'casadi')"
        " or m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
