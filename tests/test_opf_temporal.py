"""The coupling of a horizon's periods without a solve: the monetary units, the screen of
infeasible couplings, the coupling's structure and the tariff's refusals. Engine- and
CasADi-free."""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_datakit_distr.opf.costs import Costs
from gridfm_datakit_distr.opf.layout import CouplingLayout
from gridfm_datakit_distr.opf.temporal import (
    UNCOUPLED,
    Coupling,
    DgRamp,
    Tariff,
    TemporalInputs,
    monetary_costs,
    resolve,
    screen,
    tariff_costs,
)
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH
from tests.test_opf_schedule import unit

# ------------------------------------------------------------------------------ money


def test_importing_one_kilowatt_for_900_s_at_100_eur_per_mwh_costs_0_025_eur() -> None:
    """``dt / 3.6e9 · price · P``: 900 s · 100 EUR/MWh · 1000 W / 3.6e9 = 0.025 EUR; export at
    its own price, throughput and DG energy alike, the terminal value of the energy gained."""
    prices = resolve(
        TemporalInputs(dt_s=[900.0], tariff=Tariff(buy_eur_per_mwh=100.0)), np.array([0.25]), 0, 0
    ).prices
    assert prices is not None
    c = monetary_costs(
        prices,
        np.array([900.0]),
        np.array([1e3]),
        np.zeros(1),
        np.zeros((1, 0)),
        np.zeros(0),
        np.zeros(0),
    )
    assert c.cost_eur == pytest.approx(0.025, rel=1e-15)
    assert c.rate_eur_per_h == pytest.approx([0.1], rel=1e-15)  # the same, unweighted
    tariff = Tariff(
        buy_eur_per_mwh=[100.0, 100.0],
        sell_eur_per_mwh=[40.0, 40.0],
        use_eur_per_mwh=[5.0, 5.0],
        dg_eur_per_mwh=[[60.0], [60.0]],
    )
    p = resolve(
        TemporalInputs(dt_s=[3600.0, 1800.0], tariff=tariff), np.array([1.0, 0.5]), 0, 1
    ).prices
    assert p is not None
    c = monetary_costs(
        p,
        np.array([3600.0, 1800.0]),
        np.array([-2e3, 1e3]),
        np.array([1e3, 0.0]),
        np.array([[2e3], [0.0]]),
        np.array([200.0]),
        np.array([-0.5 * J_PER_KWH]),
    )
    assert c.energy_eur == pytest.approx([-0.08, 0.05], rel=1e-14)  # 2 kWh sold at 40, 0.5 bought
    assert c.throughput_eur == pytest.approx([0.005, 0.0], rel=1e-14)
    assert c.dg_eur == pytest.approx([0.12, 0.0], rel=1e-14)
    assert c.terminal_eur == pytest.approx(0.1, rel=1e-14)  # 0.5 kWh lost at 200 EUR/MWh


# ------------------------------------------------------------------------ the screen


def test_the_screen_names_a_ramp_conflict_and_an_unreachable_target() -> None:
    """A DG at 5 kW that can drop 2 kW per period cannot meet an outage in its first period; a
    band of 9 kWh from 5 kWh beyond 2 kW · 0.9 · 1 h; both named before the solve. Reachable ones
    (an outage after a period, a band met exactly) are not."""
    ramp = DgRamp(up_w_per_s=[2e3 / 900], down_w_per_s=[2e3 / 900], p_prev_w=[5e3], delta0_s=900.0)
    weights = np.array([0.25, 0.25])
    r = resolve(TemporalInputs(dt_s=[900.0, 900.0], dg_ramp=ramp), weights, 0, 1)
    assert screen(r, np.array([[0.0], [5e3]]), (), ("Generator.dg_1",)) == (
        "dg_ramp: Generator.dg_1 cannot reach [0, 0] W in period 0 from 5000 W",
    )
    assert screen(r, np.array([[5e3], [1e3]]), (), ("Generator.dg_1",)) == ()
    lim = unit()
    band = TemporalInputs(
        dt_s=[1800.0, 1800.0],
        storage=lim,
        e0_j=[5 * J_PER_KWH],
        terminal="band",
        terminal_band_j=([9 * J_PER_KWH], [10 * J_PER_KWH]),
    )
    r = resolve(band, np.array([0.5, 0.5]), 1, 0)
    assert screen(r, np.zeros((2, 0)), ("Generator.bess_1",), ()) == (
        "terminal_band: Generator.bess_1 needs [3.24e+07, 3.6e+07] J, reachable "
        "[1e+07, 2.448e+07] J",
    )
    exact = TemporalInputs(
        dt_s=[1800.0, 1800.0],
        storage=lim,
        e0_j=[5 * J_PER_KWH],
        terminal="band",
        terminal_band_j=([6.8 * J_PER_KWH], [10 * J_PER_KWH]),
        charging=[[True], [True]],
    )
    assert screen(resolve(exact, np.array([0.5, 0.5]), 1, 0), np.zeros((2, 0)), ("u",), ()) == ()


# ------------------------------------------------------------- structure and refusals


def test_every_coupling_configuration_is_its_own_key() -> None:
    """Each storage mode, terminal rule, ramp and tariff a structure of its own, hashable; the
    inputs fill the structure they describe; a terminal rule without free storage and a value
    without a tariff are refused."""
    configs = [
        Coupling(s, t, ramp, tariff)
        for s in ("fixed", "prescribed", "relaxed")
        for t in ("free", "cyclic", "cyclic_min", "band", "value")
        for ramp in (False, True)
        for tariff in (False, True)
        if (t == "free" or s != "fixed") and (t != "value" or tariff)
    ]
    assert len(set(configs)) == len(configs) == 2 * 2 + 2 * (4 * 4 + 2)
    assert Coupling() == UNCOUPLED
    assert not UNCOUPLED.block
    lim = unit()
    assert TemporalInputs(dt_s=[1.0], storage=lim, e0_j=[0.0]).coupling == Coupling("relaxed")
    assert TemporalInputs(
        dt_s=[1.0], storage=lim, e0_j=[0.0], charging=[[True]], terminal="cyclic"
    ).coupling == Coupling("prescribed", "cyclic")
    with pytest.raises(ValueError, match="without free storage"):
        Coupling("fixed", "cyclic")
    with pytest.raises(ValueError, match="needs a tariff"):
        Coupling("relaxed", "value")
    with pytest.raises(ValueError, match="unknown storage mode"):
        Coupling("free")  # type: ignore[arg-type]


def test_tariffs_refuse_inversions_mixes_and_prices_hidden_in_costs() -> None:
    """Export above import or below zero, export at import in some periods and below in others,
    a negative throughput price: refused. With a tariff the periods' costs may carry tie-breaks
    alone; the tariff's prices over the scale become the solver's ``c1``."""
    w = np.array([1.0, 1.0])

    def prices(**given: object) -> None:
        resolve(TemporalInputs(dt_s=[3600.0] * 2, tariff=Tariff(**given)), w, 0, 0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="0 <= sell <= buy"):
        prices(buy_eur_per_mwh=[50.0, 50.0], sell_eur_per_mwh=[60.0, 10.0])
    with pytest.raises(ValueError, match="0 <= sell <= buy"):
        prices(buy_eur_per_mwh=[50.0, 50.0], sell_eur_per_mwh=[-1.0, 10.0])
    with pytest.raises(ValueError, match="in some periods"):
        prices(buy_eur_per_mwh=[50.0, 50.0], sell_eur_per_mwh=[50.0, 10.0])
    with pytest.raises(ValueError, match="not be negative"):
        prices(buy_eur_per_mwh=50.0, use_eur_per_mwh=-1.0)
    with pytest.raises(ValueError, match="weights"):
        resolve(TemporalInputs(dt_s=[900.0, 900.0]), w, 0, 0)
    r = resolve(
        TemporalInputs(
            dt_s=[3600.0] * 2,
            tariff=Tariff(
                buy_eur_per_mwh=[20.0, 120.0], sell_eur_per_mwh=[10.0, 10.0], dg_eur_per_mwh=60.0
            ),
        ),
        w,
        0,
        1,
    )
    assert r.prices is not None
    assert r.scale == 120.0
    tiebreak = Costs(c1=np.zeros(4), c2=np.r_[0.0, 1e-6, 0.0, 1e-6], cq=np.full(3, 1e-6))
    period = tariff_costs(tiebreak, r.prices, 0, 2, r.scale)
    assert period.c1 == pytest.approx([20 / 120, 0, 0, 60 / 120])
    assert period.c1_export == pytest.approx(10 / 120)
    assert period.export_split
    np.testing.assert_array_equal(period.c2, tiebreak.c2)
    with pytest.raises(ValueError, match="tie-break terms alone"):
        tariff_costs(Costs(c1=np.r_[1.0, 0, 0, 0], c2=np.zeros(4)), r.prices, 0, 2, r.scale)


def test_the_coupling_layout_is_contiguous() -> None:
    """``z``, ``g_c`` and ``p_c`` covered exactly, period-major rows of ``n`` units."""
    c = CouplingLayout.of(3, 2, 1, cyclic=True)
    assert (c.nz, c.n_g, c.n_par, c.n_dg) == (6 + 6 + 8, 6 + 6 + 6 + 3 + 2, 3 + 2 + 2 + 3 + 2, 1)
    assert (c.ch(1), c.dis(0), c.e(3)) == (slice(2, 4), slice(6, 8), slice(18, 20))
    none = CouplingLayout.of(2, 0, 1, cyclic=False)
    assert (none.nz, none.n_g, none.g_ramp) == (0, 2, slice(0, 2))
