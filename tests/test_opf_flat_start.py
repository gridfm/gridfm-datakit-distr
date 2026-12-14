"""The OPF's flat start on split-phase and delta-wye networks (needs the ``opf`` extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.opf.problem import SOLVED, OPFProblem, economic
from gridfm_datakit_distr.opf.support import unsupported_reason
from tests.circuits import SPLIT_PHASE, write_circuit


def flat_solve(
    root: Path, files: dict[str, str], edits: tuple[str, ...] = ()
) -> tuple[float, int, str]:
    """Solve the network's OPF from the flat start only (no power-flow start), without PV:
    the label is the power flow. Returns (largest voltage error, pu of the node's base, against
    OpenDSS), Ipopt's iterations and its status."""
    write_circuit(root / "src", files)
    prepared = prepare_network(
        Network(id="t/x", source="src", master="master.dss"), root=root, edits=list(edits)
    )
    model = prepared.model
    if edits:
        assert sum(e.zip is not None for e in model.elements) == 2
    assert unsupported_reason(model) is None
    problem = OPFProblem(model, read_source(prepared.ctx, model), 0.5, 1.5)
    customers = customers_of(prepared)
    result = problem.solve(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=[],
        pv_s_rated_va=[],
        costs=economic(0),
    )
    order = {name: j for j, name in enumerate(prepared.ctx.ynode_order())}
    v_dss = prepared.ctx.ynode_voltages()[[order[n.opendss_node.lower()] for n in model.nodes]]
    base = np.array([n.kv_base_ln * 1e3 for n in model.nodes])
    err = float(np.max(np.abs(result.v - v_dss) / base)) if result.solved else np.inf
    return err, result.iterations, result.status


@pytest.mark.parametrize("zip_loads", [False, True])
def test_a_split_phase_service_solves_from_the_flat_start(tmp_path: Path, zip_loads: bool) -> None:
    """The split-phase halves start at their no-load voltage, not at 0 V with no current, where
    the power rows of their loads have a zero Jacobian."""
    edits = tuple(
        f"Edit Load.{name} model=8 zipv=[.3 .3 .4 .3 .3 .4 0]" for name in ("l120", "l240")
    )
    err, _, status = flat_solve(tmp_path, SPLIT_PHASE, edits if zip_loads else ())
    assert status == SOLVED
    assert err < 1e-6
