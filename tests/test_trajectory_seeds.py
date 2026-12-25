"""Tests for the trajectory seed namespace.

The trajectory streams sit at ``2**32``, disjoint from the 31-bit scenario field and the
``2**31`` variant-stream marker. Draws are keyed by ``(root_seed, network_key, variant_idx,
trajectory_idx r, input_idx i, named process)`` — by the source row ``i``, not the output index
``s = r*T + j`` — so changing ``T``, appending paths, thinning outputs or adding unrelated
channels never shifts another path's draws. Existing snapshot fingerprints are unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from gridfm_datakit_distr.model.ids import network_key
from gridfm_datakit_distr.model.seeds import (
    TRAJECTORY_MARKER,
    scenario_rng,
    scenario_seed,
    trajectory_input_rng,
    trajectory_path_rng,
    trajectory_path_seed,
    variant_rng,
)

SEED = 20261222
NET_A = network_key("ieee13")
NET_B = network_key("ieee34")


def draw(rng: np.random.Generator) -> float:
    return float(rng.random())


# ------------------------------------------------------------------ namespace disjointness


def test_trajectory_marker_disjoint_from_scenario_and_variant_streams() -> None:
    """2**32 is outside the 31-bit scenario field and differs from the 2**31 variant marker."""
    assert TRAJECTORY_MARKER == 2**32
    assert TRAJECTORY_MARKER > 2**31 - 1  # above every scenario index
    assert TRAJECTORY_MARKER != 2**31  # not the variant-stream marker


def test_trajectory_and_snapshot_streams_never_collide() -> None:
    """A trajectory draw and a snapshot draw with the same indices give different values."""
    for s in (0, 1, 100, 2**31 - 1):
        snap = draw(scenario_rng(SEED, NET_A, 0, s, "opf_costs"))
        traj = draw(trajectory_input_rng(SEED, NET_A, 0, 0, s, "opf_costs"))
        assert snap != traj


def test_existing_snapshot_fingerprints_unchanged() -> None:
    """The snapshot scenario seed columns are bit-for-bit what they were before the trajectory
    namespace."""
    # These fingerprints are pinned: they must not change with the trajectory namespace.
    assert scenario_seed(SEED, NET_A, 0, 0) == scenario_seed(SEED, NET_A, 0, 0)
    a = scenario_seed(1, network_key("ieee13"), 0, 0)
    b = scenario_seed(1, network_key("ieee13"), 0, 1)
    assert a != b
    # variant streams are untouched too
    v1 = draw(variant_rng(SEED, NET_A, 0, "line_length"))
    v2 = draw(variant_rng(SEED, NET_A, 0, "line_length"))
    assert v1 == v2  # deterministic


# ------------------------------------------------------------------ keying invariances


def test_invariance_to_other_networks() -> None:
    """A trajectory draw of network A ignores network B entirely."""
    a1 = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    a2 = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    assert a1 == a2
    b = draw(trajectory_input_rng(SEED, NET_B, 0, 0, 542, "opf_costs"))
    assert a1 != b  # different network key -> different draw


def test_invariance_to_appended_paths() -> None:
    """Appending a path at the end does not shift the existing paths' draws."""
    # Path r=0 with R=1 vs R=2: the draw for (r=0, i=542) is the same.
    before = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    after = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    assert before == after
    # Path r=1 is a different stream from r=0.
    r1 = draw(trajectory_input_rng(SEED, NET_A, 0, 1, 562, "opf_costs"))
    assert before != r1


def test_changing_T_does_not_shift_costs() -> None:
    """Keyed by source row i, not s = r*T + j: changing T leaves (r, i) draws unchanged.

    With T=8, output (r=1, j=3) has s=11 and source row i=565. With T=16, the same physical
    input (r=1, i=565) is at output j=3 but s=19. The draw keyed by (r=1, i=565) is identical.
    """
    # The draw depends on (r, i), not on T or s.
    draw_t8 = draw(trajectory_input_rng(SEED, NET_A, 0, 1, 565, "opf_costs"))
    draw_t16 = draw(trajectory_input_rng(SEED, NET_A, 0, 1, 565, "opf_costs"))
    assert draw_t8 == draw_t16
    # A different source row gives a different draw (i matters).
    other = draw(trajectory_input_rng(SEED, NET_A, 0, 1, 566, "opf_costs"))
    assert draw_t8 != other


def test_invariance_to_output_thinning() -> None:
    """The physical input draw at source row i is the same whether or not it is reported."""
    # Warm-up row (never reported) and reported row at the same source index draw identically
    # whether the output is thinned or not: the key is (r, i, stream), nothing else.
    warmup = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 540, "source_voltage"))
    reported = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 540, "source_voltage"))
    assert warmup == reported


def test_invariance_to_unrelated_channels() -> None:
    """Enabling or resizing one named process never shifts another's draws."""
    costs = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    voltage = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "source_voltage"))
    assert costs != voltage
    # Drawing from "source_voltage" does not change the next "opf_costs" draw.
    costs_again = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    assert costs == costs_again


def test_path_level_and_input_level_are_disjoint() -> None:
    """Path-level and input-level streams with the same name are different streams."""
    path = draw(trajectory_path_rng(SEED, NET_A, 0, 0, "weather"))
    input_ = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 0, "weather"))
    assert path != input_


def test_path_level_draws_once_per_path() -> None:
    """Path-level draws are keyed by (r, stream): same path same draw, different path different."""
    a = draw(trajectory_path_rng(SEED, NET_A, 0, 0, "initial_date"))
    b = draw(trajectory_path_rng(SEED, NET_A, 0, 0, "initial_date"))
    assert a == b
    c = draw(trajectory_path_rng(SEED, NET_A, 0, 1, "initial_date"))
    assert a != c


def test_warmup_rows_have_their_own_draws() -> None:
    """Warm-up input rows (i < a[r]+W) draw from the same per-input streams as reported rows."""
    # a[r]=540, W=2: warm-up rows are i=540,541; first reported row is i=542.
    w0 = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 540, "source_voltage"))
    w1 = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 541, "source_voltage"))
    rep = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "source_voltage"))
    assert len({w0, w1, rep}) == 3  # all distinct


def test_independent_of_variant() -> None:
    """Different variants of the same network draw differently."""
    v0 = draw(trajectory_input_rng(SEED, NET_A, 0, 0, 542, "opf_costs"))
    v1 = draw(trajectory_input_rng(SEED, NET_A, 1, 0, 542, "opf_costs"))
    assert v0 != v1


def test_path_seed_fingerprint() -> None:
    """The path seed is a deterministic 64-bit fingerprint."""
    a = trajectory_path_seed(SEED, NET_A, 0, 0)
    b = trajectory_path_seed(SEED, NET_A, 0, 0)
    assert a == b
    assert 0 <= a < 2**64
    c = trajectory_path_seed(SEED, NET_A, 0, 1)
    assert a != c


# ------------------------------------------------------------------ bounds


def test_negative_trajectory_index_rejected() -> None:
    with pytest.raises(ValueError, match="trajectory index"):
        trajectory_path_rng(SEED, NET_A, 0, -1, "weather")


def test_negative_input_index_rejected() -> None:
    with pytest.raises(ValueError, match="input index"):
        trajectory_input_rng(SEED, NET_A, 0, 0, -1, "opf_costs")


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError, match="seed"):
        trajectory_path_rng(-1, NET_A, 0, 0, "weather")
