"""Tests for the QSTS trajectory plan's time contract (B13 P01).

Pure integer arithmetic over the indexing fixture of
``internal/notes/qsts_implementation.md`` ("A complete indexing fixture"): no OpenDSS
engine and no Parquet I/O are involved. The plan owns ranges, cadences and keys; with
``r`` the zero-based trajectory index, ``a[r]`` its source start, ``W`` the warm-up input
rows, ``T`` the number of outputs per path, ``d`` the input step in seconds, ``h`` the
control tick and ``C`` the maximum scenario rows per part:

    i             = a[r] + W + j          source row of output (r, j)
    profile_time_s = (i + 1) * d          source shape time (first row at d)
    elapsed_s      = (j + 1) * d          since the end of warm-up
    engine_time_s  = (W + j + 1) * d      origin at the trajectory's first tick boundary
    s              = r * T + j            global output index (the scenario's s field)
    chunk          = r * ceil(T / C) + floor(j / C)
    offset         = j % C
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
import pytest

from gridfm_datakit_distr.model.ids import MAX_SCENARIO_INDEX, scenario_id
from gridfm_datakit_distr.model.trajectory import TrajectoryPlan

# The complete indexing fixture: R=2, a=[540, 560], W=2, T=8, d=60 s, h=1 s, C=3.
FIXTURE = TrajectoryPlan(
    start_indices=(540, 560),
    warmup_steps=2,
    steps=8,
    input_step_s=60,
    output_step_s=60,
    control_step_s=1,
    chunk_size=3,
)


def clock_hhmm(time_s: int) -> str:
    """Wall-clock HH:MM of a time in seconds since midnight."""
    hour, rem = divmod(time_s, 3600)
    return f"{hour:02d}:{rem // 60:02d}"


def plan(**overrides: object) -> TrajectoryPlan:
    """The complete fixture with some fields replaced."""
    args: dict[str, object] = {
        "start_indices": (540, 560),
        "warmup_steps": 2,
        "steps": 8,
        "input_step_s": 60,
        "output_step_s": 60,
        "control_step_s": 1,
        "chunk_size": 3,
    }
    args.update(overrides)
    return TrajectoryPlan(**args)  # type: ignore[arg-type]


# ------------------------------------------------------------- the complete fixture


def test_two_short_integer_arrays_encode_customer_and_source_index() -> None:
    """Two short integer arrays whose P and Q values encode customer and source index.

    Per path, one input row is consumed per warm-up step and per output; the P value of
    row ``k`` encodes the customer index ``k`` and the Q value encodes the source row
    ``a[r] + k``. Every output (r, j) must read exactly the row its mapping claims.
    """
    for r in range(FIXTURE.n_paths):
        n_rows = FIXTURE.warmup_steps + FIXTURE.steps
        p_w = np.arange(n_rows, dtype=np.int64)  # P encodes the customer index
        q_var = FIXTURE.start_index(r) + p_w  # Q encodes the source index
        for j in range(FIXTURE.steps):
            k = FIXTURE.warmup_steps + j
            i = FIXTURE.source_row(r, j)
            assert i == int(q_var[k])
            assert int(p_w[k]) == k
            assert FIXTURE.profile_time_s(r, j) == (i + 1) * FIXTURE.input_step_s


@pytest.mark.parametrize(
    ("r", "j", "i", "profile_time_s", "elapsed_s", "engine_time_s", "s", "chunk", "offset"),
    [
        (0, 0, 542, 32580, 60, 180, 0, 0, 0),  # 09:03
        (0, 7, 549, 33000, 480, 600, 7, 2, 1),  # 09:10
        (1, 0, 562, 33780, 60, 180, 8, 3, 0),  # 09:23
        (1, 3, 565, 33960, 240, 360, 11, 4, 0),  # 09:26, minute 566
        (1, 7, 569, 34200, 480, 600, 15, 5, 1),  # 09:30
    ],
)
def test_complete_indexing_fixture_row(
    r: int,
    j: int,
    i: int,
    profile_time_s: int,
    elapsed_s: int,
    engine_time_s: int,
    s: int,
    chunk: int,
    offset: int,
) -> None:
    p = FIXTURE.point(r, j)
    assert p.source_row == i
    assert p.profile_time_s == profile_time_s
    assert p.elapsed_s == elapsed_s
    assert p.engine_time_s == engine_time_s
    assert p.s == s
    assert p.chunk == chunk
    assert p.offset == offset
    assert FIXTURE.source_row(r, j) == i
    assert FIXTURE.output_index(r, j) == s
    assert FIXTURE.chunk_of(r, j) == chunk
    assert FIXTURE.offset_in_part(r, j) == offset


def test_complete_indexing_fixture_clock_labels() -> None:
    assert clock_hhmm(FIXTURE.profile_time_s(0, 0)) == "09:03"
    assert clock_hhmm(FIXTURE.profile_time_s(0, 7)) == "09:10"
    assert clock_hhmm(FIXTURE.profile_time_s(1, 0)) == "09:23"
    assert clock_hhmm(FIXTURE.profile_time_s(1, 3)) == "09:26"
    assert clock_hhmm(FIXTURE.profile_time_s(1, 7)) == "09:30"


def test_minute_566_is_not_naive_integer_division() -> None:
    # s=11 with C=3: naive 11 // 3 == 3, but the correct part is 4 (per-path chunking).
    assert 11 // 3 == 3
    assert FIXTURE.chunk_of(1, 3) == 4
    assert FIXTURE.offset_in_part(1, 3) == 0
    assert FIXTURE.source_row(1, 3) == 565  # the minute-566 input row


def test_complete_indexing_fixture_totals() -> None:
    assert FIXTURE.n_paths == 2
    assert FIXTURE.n_outputs == 16  # reported steps
    assert FIXTURE.parts_per_path == 3
    assert FIXTURE.n_parts == 6
    assert FIXTURE.part_lengths() == (3, 3, 2, 3, 3, 2)
    assert FIXTURE.consumed_input_rows == 20  # R * (W + T)
    assert FIXTURE.ticks_per_input_row == 60
    assert FIXTURE.fixed_ticks == 1200  # R * (W + T) * d / h


def test_fixture_scenario_keys_use_the_s_field() -> None:
    assert FIXTURE.scenario_key(0, 0, 0, 0) == scenario_id(0, 0, 0)
    assert FIXTURE.scenario_key(0, 0, 1, 3) == scenario_id(0, 0, 11)
    assert FIXTURE.scenario_key(2, 1, 1, 7) == scenario_id(2, 1, 15)
    assert scenario_id(0, 0, 11) == 11


# ------------------------------------------------------- non-coinciding chunk count


def test_non_coinciding_chunk_count_r2_t7_c3() -> None:
    p = plan(steps=7)  # R=2, T=7, C=3
    # ceil(R*T/C) = 5 would be a global chunking; the per-path layout gives 6 parts.
    assert math.ceil(p.n_outputs / p.chunk_size) == 5
    assert p.n_parts == p.n_paths * p.parts_per_path == 6
    assert 5 != 6
    assert p.part_lengths() == (3, 3, 1, 3, 3, 1)
    assert p.chunk_of(1, 6) == 5
    assert p.offset_in_part(1, 6) == 0
    assert p.output_index(1, 6) == 13
    assert p.split_output_index(13) == (1, 6)
    assert p.split_chunk_offset(5, 0) == (1, 6)


# ------------------------------------------------------- bidirectional mapping


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # the complete fixture
        {"steps": 1},  # T=1
        {"chunk_size": 1},  # C=1
        {"steps": 3, "chunk_size": 8},  # C > T
        {"steps": 6, "chunk_size": 3},  # exact division
        {"steps": 7, "chunk_size": 3},  # remainder 1
        {"start_indices": (0,), "warmup_steps": 0, "steps": 4, "chunk_size": 2},
    ],
)
def test_bidirectional_mapping_round_trip(kwargs: dict[str, object]) -> None:
    p = plan(**kwargs)
    for s in range(p.n_outputs):  # any order: non-monotone requests included
        r, j = p.split_output_index(s)
        assert p.output_index(r, j) == s
        chunk, offset = p.locate(s)
        assert (chunk, offset) == (p.chunk_of(r, j), p.offset_in_part(r, j))
        assert p.split_chunk_offset(chunk, offset) == (r, j)
        pt = p.point(r, j)
        assert (pt.s, pt.chunk, pt.offset) == (s, chunk, offset)


def test_non_monotone_output_index_requests() -> None:
    # Lookups do not depend on file order or on previous requests.
    assert FIXTURE.split_output_index(15) == (1, 7)
    assert FIXTURE.split_output_index(0) == (0, 0)
    assert FIXTURE.split_output_index(11) == (1, 3)
    assert FIXTURE.locate(11) == (4, 0)


def test_half_open_part_ranges_cover_all_outputs() -> None:
    ranges = list(FIXTURE.part_ranges())
    assert ranges == [
        (0, 0, 3),
        (1, 3, 6),
        (2, 6, 8),
        (3, 8, 11),
        (4, 11, 14),
        (5, 14, 16),
    ]
    assert ranges[0][1] == 0
    assert ranges[-1][2] == FIXTURE.n_outputs
    for (_, _, stop), (_, next_first, _) in itertools.pairwise(ranges):
        assert stop == next_first  # contiguous, half-open [first, stop)
    for chunk, first, stop in ranges:
        assert (first, stop) == FIXTURE.part_s_range(chunk)
        for s in range(first, stop):
            assert FIXTURE.locate(s)[0] == chunk


def test_half_open_part_j_ranges_within_a_path() -> None:
    assert FIXTURE.path_s_range(0) == (0, 8)
    assert FIXTURE.path_s_range(1) == (8, 16)
    assert [FIXTURE.part_j_range(0, part) for part in range(3)] == [(0, 3), (3, 6), (6, 8)]
    assert [FIXTURE.part_j_range(1, part) for part in range(3)] == [(0, 3), (3, 6), (6, 8)]
    # Each (r, j) lands in the half-open j range of its part.
    for r in range(FIXTURE.n_paths):
        for j in range(FIXTURE.steps):
            part = j // FIXTURE.chunk_size
            first, stop = FIXTURE.part_j_range(r, part)
            assert first <= j < stop
            assert FIXTURE.chunk_of(r, j) == r * FIXTURE.parts_per_path + part


# ------------------------------------------------------------------- edge cases


def test_edge_t1() -> None:
    p = plan(start_indices=(10,), steps=1)
    assert p.n_outputs == 1
    assert p.parts_per_path == 1
    assert p.part_lengths() == (1,)
    assert p.point(0, 0).s == 0
    assert p.point(0, 0).chunk == 0
    assert p.point(0, 0).offset == 0
    assert p.source_row(0, 0) == 12
    assert p.profile_time_s(0, 0) == 13 * 60
    assert p.engine_time_s(0, 0) == 3 * 60


def test_edge_c1() -> None:
    p = plan(steps=4, chunk_size=1)
    assert p.parts_per_path == 4
    assert p.n_parts == 8
    assert p.part_lengths() == (1, 1, 1, 1, 1, 1, 1, 1)
    assert p.chunk_of(1, 3) == 4 + 3
    assert p.offset_in_part(1, 3) == 0


def test_edge_c_greater_than_t() -> None:
    p = plan(steps=3, chunk_size=8)
    assert p.parts_per_path == 1
    assert p.n_parts == 2
    assert p.part_lengths() == (3, 3)
    assert p.chunk_of(1, 2) == 1
    assert p.offset_in_part(1, 2) == 2
    assert list(p.part_ranges()) == [(0, 0, 3), (1, 3, 6)]


def test_edge_exact_division() -> None:
    p = plan(steps=6, chunk_size=3)
    assert p.part_lengths() == (3, 3, 3, 3)
    assert p.n_parts == 4


def test_edge_remainder_1() -> None:
    p = plan(steps=7, chunk_size=3)
    assert p.part_lengths() == (3, 3, 1, 3, 3, 1)
    assert p.part_s_range(2) == (6, 7)


def test_scenario_index_overflow_bound() -> None:
    # s lives in a 31-bit field: R*T <= 2**31 is the last accepted plan.
    ok = plan(start_indices=(0,), warmup_steps=0, steps=1 << 31)
    assert ok.n_outputs == 1 << 31
    assert ok.output_index(0, (1 << 31) - 1) == MAX_SCENARIO_INDEX
    with pytest.raises(ValueError, match="31-bit"):
        plan(start_indices=(0,), warmup_steps=0, steps=(1 << 31) + 1)
    with pytest.raises(ValueError, match="31-bit"):
        plan(start_indices=(0, 1), warmup_steps=0, steps=(1 << 30) + 1)
    ok2 = plan(start_indices=(0, 1), warmup_steps=0, steps=1 << 30)
    assert ok2.n_outputs == 1 << 31


# ------------------------------------------------------------------- rejections


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"start_indices": ()}, "empty"),  # empty start_indices
        ({"steps": 0}, "zero outputs"),  # zero outputs
        ({"warmup_steps": -1}, "warmup_steps"),  # negative warm-up
        ({"start_indices": (-1, 5)}, "non-negative"),  # negative source start
        ({"input_step_s": 0}, "input_step_s"),  # zero cadence
        ({"control_step_s": 0}, "control_step_s"),
        ({"chunk_size": 0}, "chunk_size"),
        ({"input_step_s": 60, "control_step_s": 7}, "non-integral cadence"),  # d % h != 0
        ({"input_step_s": 60, "control_step_s": 90}, "non-integral cadence"),
        ({"output_step_s": 90}, "not a multiple of input_step_s"),  # M must be an integer
        ({"output_step_s": 30}, "not a multiple of input_step_s"),
    ],
)
def test_invalid_configuration_rejected(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        plan(**kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("steps", 8.0),
        ("steps", "8"),
        ("warmup_steps", True),
        ("input_step_s", 60.5),
        ("chunk_size", None),
        ("start_indices", (540.0, 560)),
    ],
)
def test_non_integer_fields_rejected(field: str, value: object) -> None:
    with pytest.raises(TypeError):
        plan(**{field: value})


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("point", (2, 0)),  # r out of range
        ("point", (0, 8)),  # j out of range
        ("point", (-1, 0)),  # negative r
        ("source_row", (0, -1)),  # negative j
        ("chunk_of", (5, 0)),
    ],
)
def test_out_of_range_mapping_rejected(method: str, args: tuple[int, ...]) -> None:
    with pytest.raises(IndexError):
        getattr(FIXTURE, method)(*args)


@pytest.mark.parametrize("s", [16, -1, 100])
def test_out_of_range_output_index_rejected(s: int) -> None:
    with pytest.raises(IndexError):
        FIXTURE.split_output_index(s)
    with pytest.raises(IndexError):
        FIXTURE.locate(s)


@pytest.mark.parametrize(
    ("chunk", "offset"),
    [
        (6, 0),  # chunk out of range (n_parts == 6)
        (-1, 0),  # negative chunk
        (0, -1),  # negative offset
        (2, 2),  # offset beyond the part length 2
        (0, 3),
        (-1, -1),
    ],
)
def test_invalid_chunk_offset_rejected(chunk: int, offset: int) -> None:
    with pytest.raises(IndexError):
        FIXTURE.split_chunk_offset(chunk, offset)


def test_plan_is_immutable() -> None:
    with pytest.raises(AttributeError):
        FIXTURE.steps = 5  # type: ignore[misc]
    with pytest.raises(AttributeError):
        FIXTURE.start_indices = (0,)  # type: ignore[misc]


def test_start_indices_normalised_to_tuple() -> None:
    p = plan(start_indices=[540, 560])  # type: ignore[arg-type]
    assert isinstance(p.start_indices, tuple)
    assert p.start_indices == (540, 560)
    assert p.n_paths == 2


def test_accepts_any_integer_sequence_for_start_indices() -> None:
    seq: Sequence[int] = (7, 8, 9)
    p = plan(start_indices=seq)
    assert p.n_paths == 3
    assert p.start_index(2) == 9


# ------------------------------------------------------------- reporting every M input rows


def test_reporting_every_m_rows_maps_to_the_last_row_of_each_interval() -> None:
    """With ``M = 3`` (d = 60 s, output every 180 s) output ``j`` closes rows
    ``a + W + 3j .. a + W + 3j + 2`` and observes the last; times follow the output step."""
    p = plan(output_step_s=180)
    assert p.rows_per_output == 3
    assert p.path_rows == 2 + 3 * 8
    assert p.consumed_input_rows == 2 * (2 + 3 * 8)
    assert p.fixed_ticks == p.consumed_input_rows * 60
    for r in range(p.n_paths):
        a = p.start_index(r)
        for j in range(p.steps):
            pt = p.point(r, j)
            assert p.first_row(r, j) == a + 2 + 3 * j
            assert pt.source_row == a + 2 + 3 * j + 2 == p.source_row(r, j)
            assert pt.profile_time_s == (pt.source_row + 1) * 60
            assert pt.elapsed_s == (j + 1) * 180 == p.elapsed_s(r, j)
            assert pt.engine_time_s == (2 + 3 * (j + 1)) * 60 == p.engine_time_s(r, j)
        # the intervals tile the path after the warm-up, without gaps or overlaps
        rows = [i for j in range(p.steps) for i in range(p.first_row(r, j), p.source_row(r, j) + 1)]
        assert rows == list(range(a + 2, a + p.path_rows))


def test_m_equal_one_is_the_one_row_per_output_mapping() -> None:
    """``M = 1`` reduces every formula to one input row per output."""
    for r in range(FIXTURE.n_paths):
        for j in range(FIXTURE.steps):
            pt = FIXTURE.point(r, j)
            assert pt.source_row == FIXTURE.first_row(r, j) == FIXTURE.start_index(r) + 2 + j
            assert pt.elapsed_s == (j + 1) * 60
            assert pt.engine_time_s == (2 + j + 1) * 60


def test_thinned_outputs_are_every_m_th_output_of_the_unthinned_plan() -> None:
    """The ``M = 2`` plan observes exactly the instants (rows, engine and profile times) of the
    odd outputs of the ``M = 1`` plan over the same rows."""
    fine, coarse = plan(steps=8), plan(steps=4, output_step_s=120)
    assert fine.path_rows == coarse.path_rows
    for r in range(fine.n_paths):
        for j in range(coarse.steps):
            c, f = coarse.point(r, j), fine.point(r, 2 * j + 1)
            assert (c.source_row, c.profile_time_s, c.elapsed_s, c.engine_time_s) == (
                f.source_row, f.profile_time_s, f.elapsed_s, f.engine_time_s,
            )  # fmt: skip
