"""Sampling and reporting separated (B13 D03): an output every ``M`` input rows.

Thinning only chooses which instants are reported: the live path (inputs keyed by source row,
controls, taps, voltages) is the one of ``M = 1``, and each output's energies integrate the whole
interval it closes, so an event strictly between two reporting instants leaves the end values
unchanged and shows in the energies.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.solve.qsts import QstsOutput, QstsPath
from tests.test_qsts_drivers import DER, DRIVERS, NOON
from tests.test_qsts_runner import PLAIN, build, qsts_config, regulated, taps_of

D = 60  # input step (s)


def thinned(cfg: dict[str, Any], m: int) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["scenarios"]["trajectories"]["output_step_s"] = m * D
    return out


def energy(o: QstsOutput) -> tuple[float, float]:
    assert o.energy_j is not None
    return o.energy_j


@pytest.mark.parametrize("m", [2, 3])
def test_thinning_reports_instants_of_the_same_path(tmp_path: Path, m: int) -> None:
    """``M = 2`` and ``M = 3`` observe, at their instants, exactly the ``M = 1`` path of a
    regulated feeder driven by PV, wind and a varying unbalanced source: same rows and times,
    states and taps, live and label voltages, power-balance residual and drawn inputs; each
    output's energies are the sums of the ``M`` finer ones."""
    rows = [100.0, 600.0, 600.0, 200.0, 600.0, 600.0, 200.0, 100.0]  # W = 2, then 6 rows
    base = qsts_config(step_s=10, steps=6, warmup=2, extra_scenarios=copy.deepcopy(DRIVERS),
                       extra=copy.deepcopy(DER))  # fmt: skip
    fine_cfg, coarse_cfg = thinned(base, 1), thinned(base, m)
    coarse_cfg["scenarios"]["trajectories"]["steps"] = 6 // m
    fine_runner, _, _ = build(tmp_path, regulated(50), fine_cfg, rows, name="f", start_time_s=NOON)
    coarse_runner, _, _ = build(tmp_path, regulated(50), coarse_cfg, rows, name="c",
                                start_time_s=NOON)  # fmt: skip
    fine, coarse = fine_runner.run_path(0), coarse_runner.run_path(0)
    assert fine.failure is None
    assert coarse.failure is None
    assert len(set(taps_of(fine))) > 1  # the regulator moves along the path
    assert coarse.source_digest == fine.source_digest  # the same rows, drawn the same way
    for j, c in enumerate(coarse.outputs):
        f = fine.outputs[(j + 1) * m - 1]
        assert (c.point.source_row, c.point.profile_time_s, c.point.elapsed_s) == (
            f.point.source_row, f.point.profile_time_s, f.point.elapsed_s,
        )  # fmt: skip
        assert c.point.engine_time_s == f.point.engine_time_s
        assert c.clock == f.clock
        assert c.transition == f.transition == "ok"
        assert c.state is not None
        assert f.state is not None
        assert c.state.state_id == f.state.state_id
        assert c.state.taps == f.state.taps
        assert c.live_v is not None
        assert f.live_v is not None
        np.testing.assert_array_equal(c.live_v, f.live_v)
        assert c.outcome.v is not None
        assert f.outcome.v is not None
        np.testing.assert_array_equal(c.outcome.v, f.outcome.v)
        assert c.outcome.residual_rel == f.outcome.residual_rel
        assert c.outcome.source_v_pu == f.outcome.source_v_pu
        assert c.outcome.source_u2 == f.outcome.source_u2
        np.testing.assert_array_equal(c.outcome.pv_p_w, f.outcome.pv_p_w)
        parts = [energy(o) for o in fine.outputs[j * m : (j + 1) * m]]
        for k in range(2):
            assert energy(c)[k] == pytest.approx(sum(e[k] for e in parts), rel=1e-12)


def plain_path(tmp_path: Path, rows: list[float], name: str) -> QstsPath:
    cfg = thinned(qsts_config(step_s=10, steps=2), 2)
    runner, _, _ = build(tmp_path, PLAIN, cfg, rows, name=name)
    path = runner.run_path(0)
    assert path.failure is None
    return path


def test_a_pulse_between_reporting_instants_shows_only_in_the_energies(tmp_path: Path) -> None:
    """``M = 2``: a 900 kW row strictly between two observations leaves the observed end values
    unchanged and adds its energy, ``(900 - 100) kW x 60 s = 48 MJ``, to the delivered
    energy net of losses; over every interval that net energy is the constant-power load's."""
    flat = plain_path(tmp_path, [100.0, 100.0, 100.0, 100.0], "flat")
    pulse = plain_path(tmp_path, [100.0, 100.0, 900.0, 100.0], "pulse")
    for a, b in zip(flat.outputs, pulse.outputs, strict=True):
        assert a.point == b.point
        np.testing.assert_array_equal(a.outcome.load_p_w, b.outcome.load_p_w)  # the end inputs
        assert a.live_v is not None
        assert b.live_v is not None
        np.testing.assert_allclose(b.live_v, a.live_v, rtol=1e-9)  # the end state
        np.testing.assert_array_equal(b.outcome.v, a.outcome.v)  # the frozen label
    assert energy(pulse.outputs[0]) == energy(flat.outputs[0])
    net = [energy(o)[0] - energy(o)[1] for o in (*flat.outputs, *pulse.outputs)]
    loads_j = [200e3 * D, 200e3 * D, 200e3 * D, 1000e3 * D]  # sum of each interval's rows
    np.testing.assert_allclose(net, loads_j, rtol=1e-6)
    assert net[3] - net[1] == pytest.approx(48e6, rel=1e-6)
    assert energy(pulse.outputs[1])[1] > energy(flat.outputs[1])[1] > 0  # more losses
