"""A jittered second settling that does not converge leaves the first settled state."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfm_datakit_distr.engine.context import DssContext, SolveStatus
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.scenarios.controls import apply_state, read_state, settle
from gridfm_datakit_distr.scenarios.seeds import ScenarioStream, scenario_rng
from tests.circuits import CONTROLLED, write_circuit

VID = "t/ctrl/v0000"


def test_a_diverged_jitter_keeps_the_settled_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first settling converges; the solve from the jittered taps (fault-injected) does
    not: the scenario keeps the first settling, a state the controls hold, and its status."""
    write_circuit(tmp_path / "src", CONTROLLED)
    ctx = prepare_network(
        Network(id="t/ctrl", source="src", master="master.dss"), root=tmp_path
    ).ctx
    ctx.command("Edit Load.ld kW=900 kvar=300")
    settled, first = settle(ctx, "static_settle", VID)
    assert first is not None
    assert first.converged
    solve = DssContext.solve
    calls = []

    def second_fails(self: DssContext) -> SolveStatus:
        status = solve(self)
        calls.append(status)
        return SolveStatus(False, status.iterations) if len(calls) == 2 else status

    for s in range(20):  # a draw that moves the tap
        apply_state(ctx, settled)
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(DssContext, "solve", second_fails)
            rng = scenario_rng(1, 0, 0, s, ScenarioStream.TAP_JITTER)
            state, status = settle(ctx, "static_settle", VID, jitter_steps=4, rng=rng)
        if len(calls) == 2:
            break
    else:
        pytest.fail("no draw moved the tap")
    assert state.state_id == settled.state_id
    assert status is not None
    assert status.converged
    assert read_state(ctx, VID, "as_is").state_id == settled.state_id  # applied, frozen
