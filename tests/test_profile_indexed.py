"""Tests for the deterministic indexed access of LoadshapeProvider (B13 A04).

``read_index(t)`` reads the customers' setpoints at the series' time index ``t`` without any
random draw: first/last rows, constant (one-point) customers, mixed profile lengths truncated to
the shortest common window, out-of-range rejection (no implicit wrapping), and the IEEE European
LV minute-566 exact match against the engine's own yearly simulation.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_datakit_distr.networks.prepare import Customer
from gridfm_datakit_distr.scenarios.profiles import (
    LoadshapeProvider,
    LoadshapeSeries,
)


def customer(name: str, p_w: float = 1000.0, q_var: float = 200.0) -> Customer:
    """A minimal customer for provider tests."""
    return Customer(element=f"Load.{name}", p_w=p_w, q_var=q_var)


def series(
    names: tuple[str, ...],
    p_w: list[list[float]],
    q_var: list[list[float]],
    constants: dict[str, tuple[float, float]] | None = None,
    interval_s: int = 60,
) -> LoadshapeSeries:
    """A series; ``names`` are bare load names, stored as ``Load.<name>`` like _read_series."""
    return LoadshapeSeries(
        interval_s=interval_s,
        names=tuple(f"Load.{n}" for n in names),
        p_w=np.array(p_w, dtype=np.float64),
        q_var=np.array(q_var, dtype=np.float64),
        constants=constants or {},
    )


def provider(
    customers: list[Customer],
    s: LoadshapeSeries,
) -> LoadshapeProvider:
    return LoadshapeProvider(customers, s, same_timestamp=True)


# ------------------------------------------------------------------ first/last rows


def test_first_row() -> None:
    s = series(
        ("a", "b"),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
    )
    p = provider([customer("a"), customer("b")], s)
    d = p.read_index(0)
    assert d.p_w.tolist() == [1.0, 4.0]
    assert d.q_var.tolist() == [10.0, 40.0]
    assert d.time_s == 60  # first row at 1 * interval


def test_last_row() -> None:
    s = series(
        ("a", "b"),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
    )
    p = provider([customer("a"), customer("b")], s)
    d = p.read_index(2)
    assert d.p_w.tolist() == [3.0, 6.0]
    assert d.q_var.tolist() == [30.0, 60.0]
    assert d.time_s == 180  # third row at 3 * interval


def test_middle_row() -> None:
    s = series(("a",), [[1.0, 2.0, 3.0]], [[10.0, 20.0, 30.0]])
    p = provider([customer("a")], s)
    d = p.read_index(1)
    assert d.p_w.tolist() == [2.0]
    assert d.q_var.tolist() == [20.0]
    assert d.time_s == 120


# ------------------------------------------------------------------ out-of-range rejection


def test_index_past_end_rejected() -> None:
    s = series(("a",), [[1.0, 2.0, 3.0]], [[10.0, 20.0, 30.0]])
    p = provider([customer("a")], s)
    with pytest.raises(IndexError, match="out of range"):
        p.read_index(3)


def test_negative_index_rejected() -> None:
    s = series(("a",), [[1.0, 2.0, 3.0]], [[10.0, 20.0, 30.0]])
    p = provider([customer("a")], s)
    with pytest.raises(IndexError, match="out of range"):
        p.read_index(-1)


def test_no_implicit_wrapping() -> None:
    """A short profile is never wrapped: index n_times is an error, not row 0."""
    s = series(("a",), [[1.0, 2.0]], [[10.0, 20.0]])
    p = provider([customer("a")], s)
    with pytest.raises(IndexError):
        p.read_index(2)  # would wrap to row 0 if wrapping were implicit


# ------------------------------------------------------------------ constant rows


def test_one_point_constant_customer() -> None:
    """A customer with a one-point shape keeps its constant at every index."""
    s = series(
        ("a",),
        [[1.0, 2.0, 3.0]],
        [[10.0, 20.0, 30.0]],
        constants={"Load.b": (500.0, 100.0)},
    )
    p = provider([customer("a"), customer("b")], s)
    for t in range(3):
        d = p.read_index(t)
        assert d.p_w[1] == 500.0
        assert d.q_var[1] == 100.0


def test_unmapped_customer_keeps_nominal() -> None:
    """A customer with no shape at all keeps its nominal P/Q."""
    s = series(("a",), [[1.0, 2.0]], [[10.0, 20.0]])
    p = provider([customer("a"), customer("zzz", p_w=777.0, q_var=88.0)], s)
    d = p.read_index(0)
    assert d.p_w[1] == 777.0
    assert d.q_var[1] == 88.0


# ------------------------------------------------------------------ customer order


def test_customer_order_preserved() -> None:
    """Rows follow the provider's customer order, not the series' name order."""
    s = series(("a", "b"), [[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]])
    # customers in reverse name order
    p = provider([customer("b"), customer("a")], s)
    d = p.read_index(0)
    assert d.p_w.tolist() == [3.0, 1.0]  # b first, then a
    assert d.q_var.tolist() == [30.0, 10.0]


# ------------------------------------------------------------------ mixed profile lengths


def test_shortest_common_window() -> None:
    """The series is truncated to the shortest multi-point shape; read_index respects it."""
    # series p_w has 3 columns (already truncated by _read_series to the shortest)
    s = series(
        ("a", "b"),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
    )
    p = provider([customer("a"), customer("b")], s)
    assert s.p_w.shape[1] == 3
    d = p.read_index(2)  # last valid
    assert d.p_w.tolist() == [3.0, 6.0]
    with pytest.raises(IndexError):
        p.read_index(3)


# ------------------------------------------------------------------ daylight rollover


def test_daylight_rollover() -> None:
    """A full day of 1-minute rows: index 1439 is 23:59, time_s wraps at 86400."""
    n = 1440
    s = series(
        ("a",),
        [[float(i) for i in range(n)]],
        [[float(2 * i) for i in range(n)]],
        interval_s=60,
    )
    p = provider([customer("a")], s)
    first = p.read_index(0)
    assert first.time_s == 60  # 00:01
    last = p.read_index(n - 1)
    assert last.time_s == 1440 * 60  # 24:00 = end of day
    assert last.p_w[0] == float(n - 1)


# ------------------------------------------------------------------ draw() delegates to read_index


def test_draw_same_timestamp_matches_read_index() -> None:
    """draw() with same_timestamp reads the same values as read_index at the drawn time."""
    s = series(
        ("a", "b"),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
    )
    p = provider([customer("a"), customer("b")], s)
    d = p.draw(seed=1, net=12345, k=0, s=0)
    assert d.time_s is not None
    t = d.time_s // s.interval_s - 1
    direct = p.read_index(t)
    assert d.p_w.tolist() == direct.p_w.tolist()
    assert d.q_var.tolist() == direct.q_var.tolist()


# ------------------------------------------------------------------ European LV minute 566


@pytest.mark.network_data
def test_european_lv_minute_566_matches_engine() -> None:
    """read_index at minute 566 reproduces the on-peak snapshot of the integration test."""
    from gridfm_datakit_distr.config.schema import LoadshapeLoads
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
    from gridfm_datakit_distr.scenarios.profiles import make_provider

    network = load_catalog().network("ieee_eulv")
    prepared = prepare_network(network)
    customers = customers_of(prepared)
    prov = make_provider(
        LoadshapeLoads.model_validate({"provider": "network_loadshapes"}), customers, network
    )
    assert isinstance(prov, LoadshapeProvider)
    assert prov.series.interval_s == 60

    # minute 566 -> zero-based index 565 (first row at 60 s = minute 1)
    d = prov.read_index(565)
    assert d.time_s == 566 * 60

    # Cross-check against the engine's own yearly simulation at 09:26 (minute 566).
    ctx = prepared.ctx
    ctx.command("Set mode=yearly stepsize=1m number=1")
    ctx.command("Set time=(9,1500)")  # 09:25: the step solves at 09:26
    assert ctx.solve().converged
    api = ctx.api
    for c, p_w, q_var in zip(customers, d.p_w, d.q_var, strict=True):
        api.Circuit.SetActiveElement(c.element)
        powers = np.asarray(api.CktElement.Powers())
        assert (powers[0::2].sum() * 1e3, powers[1::2].sum() * 1e3) == pytest.approx(
            (p_w, q_var), rel=1e-8
        )
