"""Tests for the mapped feeder input provider (B13 A05).

``MappedSeriesProvider`` maps an external series to each customer explicitly, with provenance
(source ID, checksum, unit conversion, sign, scaling, start-time assumption). Missing or
duplicated assignments are rejected; short profiles are never wrapped implicitly.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_datakit_distr.networks.prepare import Customer
from gridfm_datakit_distr.scenarios.feeder import (
    FeederInputError,
    MappedSeriesProvider,
    SeriesProvenance,
    file_checksum,
)


def cust(name: str, p_w: float = 1000.0, q_var: float = 200.0) -> Customer:
    return Customer(element=f"Load.{name}", p_w=p_w, q_var=q_var)


def prov() -> SeriesProvenance:
    return SeriesProvenance(
        source_id="edp/rural",
        checksum="abc123",
        unit="kW",
        sign=1,
        scale=1.0,
        start_time_s=0,
        interval_s=3600,
    )


def make_provider(
    customers: list[Customer],
    p_w: list[list[float]],
    q_var: list[list[float]],
    assignments: dict[str, int],
) -> MappedSeriesProvider:
    return MappedSeriesProvider(
        customers=tuple(customers),
        provenance=prov(),
        p_w=np.array(p_w, dtype=np.float64),
        q_var=np.array(q_var, dtype=np.float64),
        assignments=assignments,
    )


# ------------------------------------------------------------------ valid construction


def test_read_index_returns_customer_order() -> None:
    customers = [cust("a"), cust("b")]
    p = make_provider(
        customers,
        p_w=[[1.0, 2.0], [3.0, 4.0]],
        q_var=[[10.0, 20.0], [30.0, 40.0]],
        assignments={"Load.a": 0, "Load.b": 1},
    )
    d = p.read_index(0)
    assert d.p_w.tolist() == [1.0, 3.0]
    assert d.q_var.tolist() == [10.0, 30.0]
    assert d.time_s == 3600  # start_time_s + (0+1) * interval_s


def test_read_index_last_row() -> None:
    customers = [cust("a")]
    p = make_provider(
        customers,
        p_w=[[1.0, 2.0, 3.0]],
        q_var=[[10.0, 20.0, 30.0]],
        assignments={"Load.a": 0},
    )
    d = p.read_index(2)
    assert d.p_w.tolist() == [3.0]
    assert d.time_s == 3 * 3600


def test_assignments_can_reorder_rows() -> None:
    """The assignment maps customers to rows explicitly, not by position."""
    customers = [cust("a"), cust("b")]
    p = make_provider(
        customers,
        p_w=[[100.0, 200.0], [300.0, 400.0]],
        q_var=[[1.0, 2.0], [3.0, 4.0]],
        assignments={"Load.a": 1, "Load.b": 0},  # swapped
    )
    d = p.read_index(0)
    assert d.p_w.tolist() == [300.0, 100.0]  # a gets row 1, b gets row 0


# ------------------------------------------------------------------ missing/duplicated assignments


def test_missing_assignment_rejected() -> None:
    with pytest.raises(FeederInputError, match="without an assignment"):
        make_provider(
            [cust("a"), cust("b")],
            p_w=[[1.0]],
            q_var=[[1.0]],
            assignments={"Load.a": 0},  # Load.b missing
        )


def test_unknown_customer_assignment_rejected() -> None:
    with pytest.raises(FeederInputError, match="unknown customers"):
        make_provider(
            [cust("a")],
            p_w=[[1.0]],
            q_var=[[1.0]],
            assignments={"Load.a": 0, "Load.zzz": 0},
        )


def test_duplicated_row_assignment_rejected() -> None:
    """Two customers mapped to the same source row: rejected."""
    with pytest.raises(FeederInputError, match="duplicated"):
        make_provider(
            [cust("a"), cust("b")],
            p_w=[[1.0], [2.0]],
            q_var=[[1.0], [2.0]],
            assignments={"Load.a": 0, "Load.b": 0},  # both row 0
        )


def test_row_out_of_range_rejected() -> None:
    with pytest.raises(FeederInputError, match="out of range"):
        make_provider(
            [cust("a")],
            p_w=[[1.0]],
            q_var=[[1.0]],
            assignments={"Load.a": 5},
        )


def test_shape_mismatch_rejected() -> None:
    with pytest.raises(FeederInputError, match="shapes differ"):
        MappedSeriesProvider(
            customers=(cust("a"),),
            provenance=prov(),
            p_w=np.zeros((1, 3)),
            q_var=np.zeros((1, 5)),
            assignments={"Load.a": 0},
        )


# ------------------------------------------------------------------ no implicit wrapping


def test_short_profile_not_wrapped() -> None:
    """Index past the end is an error, not a wrap to row 0."""
    p = make_provider(
        [cust("a")],
        p_w=[[1.0, 2.0]],
        q_var=[[10.0, 20.0]],
        assignments={"Load.a": 0},
    )
    with pytest.raises(IndexError, match="out of range"):
        p.read_index(2)
    with pytest.raises(IndexError):
        p.read_index(-1)


# ------------------------------------------------------------------ provenance


def test_provenance_unit_conversion() -> None:
    p = SeriesProvenance(
        source_id="s", checksum="c", unit="kW", sign=1, scale=2.0, start_time_s=0, interval_s=60
    )
    w = p.to_watts(np.array([1.0, 2.0]))
    assert w.tolist() == [2000.0, 4000.0]  # kW -> W, scale 2.0


def test_provenance_sign() -> None:
    p = SeriesProvenance(
        source_id="s", checksum="c", unit="W", sign=-1, scale=1.0, start_time_s=0, interval_s=60
    )
    w = p.to_watts(np.array([100.0]))
    assert w.tolist() == [-100.0]  # generation sign flipped to load convention


def test_provenance_mw_conversion() -> None:
    p = SeriesProvenance(
        source_id="s", checksum="c", unit="MW", sign=1, scale=1.0, start_time_s=0, interval_s=60
    )
    w = p.to_watts(np.array([1.5]))
    assert w.tolist() == [1.5e6]


def test_file_checksum_deterministic(tmp_path) -> None:
    f1 = tmp_path / "a.csv"
    f2 = tmp_path / "b.csv"
    f1.write_text("1,2,3")
    f2.write_text("4,5,6")
    c1 = file_checksum([f1, f2])
    c2 = file_checksum([f2, f1])  # order-independent
    assert c1 == c2
    f1.write_text("changed")
    assert file_checksum([f1, f2]) != c1


def test_start_time_assumption_in_time_s() -> None:
    """time_s reflects the declared start-time assumption."""
    provenance = SeriesProvenance(
        source_id="s",
        checksum="c",
        unit="W",
        sign=1,
        scale=1.0,
        start_time_s=3600,
        interval_s=60,
    )
    p = MappedSeriesProvider(
        customers=(cust("a"),),
        provenance=provenance,
        p_w=np.array([[1.0, 2.0]]),
        q_var=np.array([[10.0, 20.0]]),
        assignments={"Load.a": 0},
    )
    assert p.read_index(0).time_s == 3600 + 60  # start + (0+1)*interval
    assert p.read_index(1).time_s == 3600 + 120


def test_provenance_verify_refuses_changed_files(tmp_path) -> None:
    """D01: an explicit assignment pins its source bytes: unchanged files pass, a changed file
    (or a missing one) is refused naming the source."""
    f1, f2 = tmp_path / "a.csv", tmp_path / "b.csv"
    f1.write_text("1,2,3")
    f2.write_text("4,5,6")
    p = SeriesProvenance(
        source_id="edp/rural", checksum=file_checksum([f1, f2]), unit="kW", sign=1, scale=1.0,
        start_time_s=0, interval_s=3600,
    )  # fmt: skip
    p.verify([f1, f2])
    f2.write_text("4,5,7")
    with pytest.raises(FeederInputError, match="edp/rural: source files changed"):
        p.verify([f1, f2])
    with pytest.raises(FeederInputError, match="source files changed"):
        p.verify([f1])
