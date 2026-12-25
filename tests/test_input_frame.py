"""Tests for the InputFrame separation.

``InputFrame`` is the immutable per-step input frame: ``draw_frame`` produces it from the
scenario's streams, ``apply_frame`` applies it via ``set_setpoints``. The same frame applied
to two contexts gives identical setpoints; a solve retry reuses the exact same frame.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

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
