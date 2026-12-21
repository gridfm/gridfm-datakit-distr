"""The canonical DER order and the structured per-kind containers of ``model/units.py``."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from gridfm_datakit_distr.model.units import (
    DER_ORDER,
    DERControls,
    DERDispatch,
    UnitBounds,
    UnitDispatch,
)


def test_der_order_is_canonical() -> None:
    """The single source of truth for the DER kind order: PV, wind, storage, generators."""
    assert DER_ORDER == ("pv", "wind", "bess", "dg")


def test_unit_dispatch_and_bounds() -> None:
    """One kind's set-points and bounds, in the kind's unit order; empty by default."""
    d = UnitDispatch(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert list(d.p_w) == [1.0, 2.0]
    assert list(d.q_var) == [3.0, 4.0]
    b = UnitBounds(p_avail_w=np.array([5.0]), s_rated_va=np.array([6.0]), q_max_var=np.array([7.0]))
    assert list(b.p_avail_w) == [5.0]
    assert list(b.s_rated_va) == [6.0]
    assert list(b.q_max_var) == [7.0]
    empty = UnitDispatch()
    assert empty.p_w.size == 0
    assert empty.q_var.size == 0
    assert UnitBounds().p_avail_w.size == 0


def test_containers_are_frozen() -> None:
    """The containers are frozen dataclasses."""
    d = DERDispatch()
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.pv = UnitDispatch()  # type: ignore[misc]


def test_der_dispatch_concatenates_in_der_order() -> None:
    """``DERDispatch.p_w``/``q_var`` concatenate the kinds in ``DER_ORDER``; keyword-only."""
    d = DERDispatch(
        pv=UnitDispatch(np.array([1.0]), np.array([10.0])),
        wind=UnitDispatch(np.array([2.0]), np.array([20.0])),
        bess=UnitDispatch(np.array([3.0]), np.array([30.0])),
        dg=UnitDispatch(np.array([4.0]), np.array([40.0])),
    )
    assert list(d.p_w) == [1.0, 2.0, 3.0, 4.0]
    assert list(d.q_var) == [10.0, 20.0, 30.0, 40.0]
    assert [kind for kind, _ in d.items()] == list(DER_ORDER)
    assert list(d.of("wind").p_w) == [2.0]
    with pytest.raises(ValueError, match="not a DER kind"):
        d.of("solar")
    with pytest.raises(TypeError):
        DERDispatch(UnitDispatch(), UnitDispatch(), UnitDispatch(), UnitDispatch())  # type: ignore[call-arg]


def test_der_controls_names_and_bounds() -> None:
    """``DERControls``: per-kind names and bounds, ``names`` concatenated in ``DER_ORDER``."""
    c = DERControls(
        pv_names=("Generator.pv_a",),
        wind_names=("Generator.wind_a", "Generator.wind_b"),
        dg_names=("Generator.dg_a",),
        pv=UnitBounds(
            p_avail_w=np.array([1.0]), s_rated_va=np.array([2.0]), q_max_var=np.array([3.0])
        ),
    )
    assert c.names == ("Generator.pv_a", "Generator.wind_a", "Generator.wind_b", "Generator.dg_a")
    assert c.names_of("wind") == ("Generator.wind_a", "Generator.wind_b")
    assert list(c.of("pv").s_rated_va) == [2.0]
    assert c.of("bess").p_avail_w.size == 0
    with pytest.raises(ValueError, match="not a DER kind"):
        c.names_of("solar")
    with pytest.raises(ValueError, match="not a DER kind"):
        c.of("solar")
    with pytest.raises(TypeError):
        DERControls(("Generator.pv_a",))  # type: ignore[call-arg]
