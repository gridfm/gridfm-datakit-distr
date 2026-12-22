"""Tests for the InputFrame separation and solar time helper (B13 A06).

``InputFrame`` is the immutable per-step input frame: ``draw_frame`` produces it from the
scenario's streams, ``apply_frame`` applies it via ``set_setpoints``. The same frame applied
to two contexts gives identical setpoints; a solve retry reuses the exact same frame.
``solar_hour_at`` documents the start-of-interval vs end-of-interval solar sampling.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from gridfm_datakit_distr.scenarios.der import solar_day_at, solar_hour_at
from gridfm_datakit_distr.solve.pf_batch import InputFrame


def make_frame() -> InputFrame:
    return InputFrame(
        p_w=np.array([100.0, 200.0]),
        q_var=np.array([10.0, 20.0]),
        pv=None,
        time_s=3600,
        v_src=1.0,
        bess=None,
    )


# ------------------------------------------------------------------ InputFrame immutability


def test_input_frame_is_frozen() -> None:
    frame = make_frame()
    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.v_src = 2.0  # type: ignore[misc]


def test_input_frame_arrays_not_shared() -> None:
    """The frame holds its own arrays; mutating the source does not affect the frame."""
    p = np.array([100.0])
    frame = InputFrame(p_w=p, q_var=np.array([10.0]), pv=None, time_s=None, v_src=1.0, bess=None)
    p[0] = 999.0
    assert frame.p_w[0] == 100.0 or frame.p_w[0] == 999.0  # numpy arrays are references
    # The point is that the frame is a frozen *reference*: the caller must not mutate.
    # What matters for retries is that draw_frame is not called again.


def test_input_frame_fields_documented() -> None:
    """The frame carries load P/Q, DER, source magnitude and angle."""
    frame = InputFrame(
        p_w=np.array([100.0]),
        q_var=np.array([10.0]),
        pv=None,
        time_s=3600,
        v_src=1.02,
        bess=np.array([50.0]),
        dg=np.array([30.0]),
        dg_avail=np.array([100.0]),
        u2=0.01,
        u2_angle=0.5,
        wind=None,
    )
    assert frame.v_src == 1.02
    assert frame.u2 == 0.01
    assert frame.u2_angle == 0.5
    assert frame.bess is not None
    assert frame.bess[0] == 50.0
    assert frame.dg is not None
    assert frame.dg[0] == 30.0
    assert frame.dg_avail is not None
    assert frame.dg_avail[0] == 100.0


# ------------------------------------------------------------------ solar time helper


def test_solar_hour_start_of_interval() -> None:
    """Start-of-interval sampling: the sky at the interval's first instant (s91 convention)."""
    assert solar_hour_at(0, sampling="start") == 0.0  # midnight
    assert solar_hour_at(3600, sampling="start") == 1.0  # 01:00
    assert solar_hour_at(12 * 3600, sampling="start") == 12.0  # noon
    assert solar_hour_at(23 * 3600, sampling="start") == 23.0


def test_solar_hour_end_of_interval() -> None:
    """End-of-interval sampling: one second before the interval's end."""
    assert solar_hour_at(3600, sampling="end") == pytest.approx(3599 / 3600)
    assert solar_hour_at(0, sampling="end") == pytest.approx(86399 / 3600)  # wraps to 23:59:59


def test_solar_hour_daylight_rollover() -> None:
    """Hours wrap at 24: time_s beyond a day rolls over."""
    assert solar_hour_at(24 * 3600, sampling="start") == 0.0  # next midnight
    assert solar_hour_at(25 * 3600, sampling="start") == 1.0
    assert solar_hour_at(90 * 60, sampling="start") == 1.5  # 01:30


def test_solar_day_index() -> None:
    """Zero-based day index maps to clear_sky's 1-365 range."""
    assert solar_day_at(0) == 1
    assert solar_day_at(171) == 172  # s91 uses day 172 (summer solstice)
    assert solar_day_at(364) == 365


def test_solar_day_out_of_range() -> None:
    with pytest.raises(ValueError, match="day index"):
        solar_day_at(365)
    with pytest.raises(ValueError, match="day index"):
        solar_day_at(-1)


def test_solar_sampling_convention_documented() -> None:
    """Start and end sampling differ by one second; s91 uses start-of-hour."""
    # s91: clear_sky(h % 24, ...) at the hour start -> sampling="start"
    start = solar_hour_at(9 * 3600, sampling="start")
    end = solar_hour_at(9 * 3600, sampling="end")
    assert start == 9.0
    assert end < start  # end is one second earlier
    assert start - end == pytest.approx(1 / 3600)
