"""Tests for the seed tree and scenario ids."""

from __future__ import annotations

import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

from gridfm_datakit_distr.model.ids import (
    MAX_NETWORK_INDEX,
    MAX_SCENARIO_INDEX,
    MAX_VARIANT_INDEX,
    scenario_id,
    split_scenario_id,
)
from gridfm_datakit_distr.model.seeds import (
    network_key,
    scenario_rng,
    scenario_seed,
    scenario_sequence,
    variant_rng,
    variant_seed,
    variant_sequence,
    variant_sub_rngs,
)

SEED = 42


# ------------------------------------------------------------------- scenario ids


def test_scenario_id_packs_the_indices() -> None:
    assert scenario_id(0, 0, 0) == 0
    assert scenario_id(1, 2, 3) == (1 << 47) | (2 << 31) | 3
    top = scenario_id(MAX_NETWORK_INDEX, MAX_VARIANT_INDEX, MAX_SCENARIO_INDEX)
    assert top < 2**63  # fits int64
    assert split_scenario_id(top) == (MAX_NETWORK_INDEX, MAX_VARIANT_INDEX, MAX_SCENARIO_INDEX)


def test_scenario_ids_are_unique_and_invertible() -> None:
    rng = random.Random(0)
    triples = {
        (rng.randrange(MAX_NETWORK_INDEX + 1), rng.randrange(10_000), rng.randrange(2**31))
        for _ in range(2_000)
    }
    ids = {scenario_id(*t) for t in triples}
    assert len(ids) == len(triples)
    assert all(split_scenario_id(scenario_id(*t)) == t for t in triples)


@pytest.mark.parametrize(
    "triple",
    [(-1, 0, 0), (MAX_NETWORK_INDEX + 1, 0, 0), (0, MAX_VARIANT_INDEX + 1, 0), (0, 0, 2**31)],
)
def test_scenario_id_bounds(triple: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        scenario_id(*triple)


def test_split_rejects_negative_ids() -> None:
    with pytest.raises(ValueError, match="not a scenario id"):
        split_scenario_id(-1)


# ------------------------------------------------------------------- seed tree


def test_sequences_follow_the_spawn_tree_of_the_plan() -> None:
    net = network_key("csiro_enwl/n01_f1")
    network = np.random.SeedSequence(SEED, spawn_key=(net >> 32, net & 0xFFFF_FFFF))
    variants = network.spawn(4)
    scenarios = variants[1].spawn(6)
    assert variant_sequence(SEED, net, 1).generate_state(4).tolist() == (
        variants[1].generate_state(4).tolist()
    )
    assert scenario_sequence(SEED, net, 1, 5).generate_state(4).tolist() == (
        scenarios[5].generate_state(4).tolist()
    )


def test_the_network_key_is_the_sha256_of_its_id() -> None:
    digest = hashlib.sha256(b"ieee13").digest()
    assert network_key("ieee13") == int.from_bytes(digest[:8], "big")
    assert network_key("ieee13") != network_key("ieee34")
    assert 2**32 <= network_key("ieee13") < 2**64  # two words in the spawn key


def _draws(keys: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], list[float]]:
    out = {}
    for i, k, s in keys:
        rng = scenario_rng(SEED, i, k, s, "load_noise")
        out[(i, k, s)] = rng.standard_normal(3).tolist()
        out[(i, k, s)] += variant_rng(SEED, i, k, "line_length", s).random(2).tolist()
    return out


KEYS = [(i, k, s) for i in range(2) for k in range(3) for s in range(5)]


def test_draws_do_not_depend_on_the_order() -> None:
    forward = _draws(KEYS)
    shuffled = list(KEYS)
    random.Random(1).shuffle(shuffled)
    assert _draws(shuffled) == forward
    assert _draws(list(reversed(KEYS))) == forward


def test_draws_do_not_depend_on_the_process() -> None:
    # spawned workers get their own PYTHONHASHSEED: a stream key from hash() would differ
    chunks = [KEYS[:10], KEYS[10:20], KEYS[20:]]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_draws, chunks))
    merged = {key: value for part in parts for key, value in part.items()}
    assert merged == _draws(KEYS)


# the stream names in use (the callers own them; listed to check their tags)
VARIANT_STREAMS = (
    "line_length",
    "neutral_impedance",
    "grounding_resistance",
    "phase_reallocation",
    "der_placement",
    "der_size",
    "der_power_factor",
    "der_reactive_fraction",
    "der_reactive_threshold",
    "storage_placement",
    "storage_size",
    "load_level",
    "pv_trip",
    "source_impedance",
    "pv_latitude",
)
SCENARIO_STREAMS = (
    "profile_time",
    "load_scale",
    "load_noise",
    "power_factor",
    "pv_output",
    "source_voltage",
    "tap_jitter",
    "customer_times",
    "opf_costs",
    "pv_availability",
    "storage_setpoint",
    "dg_setpoint",
    "dg_availability",
    "source_unbalance",
    "pv_q",
    "pv_day",
)


def _tag(rng: np.random.Generator) -> int:
    seq = rng.bit_generator.seed_seq
    assert isinstance(seq, np.random.SeedSequence)
    return int(seq.spawn_key[4])


def test_streams_are_distinct() -> None:
    # distinct tags: one feature's draws never alias another's
    tags = {_tag(variant_rng(SEED, 0, 0, t)) for t in VARIANT_STREAMS}
    assert len(tags) == len(VARIANT_STREAMS)
    tags = {_tag(scenario_rng(SEED, 0, 0, 0, t)) for t in SCENARIO_STREAMS}
    assert len(tags) == len(SCENARIO_STREAMS)
    first = [scenario_rng(SEED, 0, 0, 0, t).random() for t in SCENARIO_STREAMS]
    assert len(set(first)) == len(SCENARIO_STREAMS)
    first = [variant_rng(SEED, 0, 0, t).random() for t in VARIANT_STREAMS]
    assert len(set(first)) == len(VARIANT_STREAMS)
    # neighbouring nodes and seeds differ
    a = scenario_rng(SEED, 0, 0, 0, "load_noise").random()
    assert a != scenario_rng(SEED, 0, 0, 1, "load_noise").random()
    assert a != scenario_rng(SEED, 0, 1, 0, "load_noise").random()
    assert a != scenario_rng(SEED + 1, 0, 0, 0, "load_noise").random()


def test_a_stream_ignores_the_others() -> None:
    expected = variant_rng(SEED, 5, 2, "line_length").random(4).tolist()
    for t in VARIANT_STREAMS:  # drawing (or enabling) other features first changes nothing
        variant_rng(SEED, 5, 2, t).random(100)
    assert variant_rng(SEED, 5, 2, "line_length").random(4).tolist() == expected


def test_stream_keys_are_pinned() -> None:
    # tag = first 4 bytes of BLAKE2b, big-endian: changing it changes every dataset's draws
    digest = hashlib.blake2b(b"line_length", digest_size=4).digest()
    assert int.from_bytes(digest, "big") == 0x0E2DFDA8
    seq = variant_rng(SEED, 2**40 + 7, 3, "line_length", 1).bit_generator.seed_seq
    assert isinstance(seq, np.random.SeedSequence)
    assert seq.spawn_key == (2**8, 7, 3, 2**31, 0x0E2DFDA8, 1)
    seq = scenario_rng(SEED, 2**40 + 7, 3, 9, "load_noise").bit_generator.seed_seq
    assert isinstance(seq, np.random.SeedSequence)
    assert seq.spawn_key == (2**8, 7, 3, 9, 0x63126F27)


def test_variant_streams_never_share_a_key_with_scenarios() -> None:
    # a variant's streams sit above the scenario indices (< 2**31), with one more word
    for t in VARIANT_STREAMS:
        seq = variant_rng(SEED, 0, 0, t).bit_generator.seed_seq
        assert isinstance(seq, np.random.SeedSequence)
        assert seq.spawn_key[:4] == (0, 0, 0, 2**31)
        assert len(seq.spawn_key) == 6
    seq = scenario_rng(SEED, 0, 0, MAX_SCENARIO_INDEX, "load_noise").bit_generator.seed_seq
    assert isinstance(seq, np.random.SeedSequence)
    assert seq.spawn_key[3] < 2**31
    assert len(seq.spawn_key) == 5


def test_sub_generators_are_the_children_of_the_stream() -> None:
    seq = variant_rng(SEED, 3, 1, "pv_trip", 2).bit_generator.seed_seq
    assert isinstance(seq, np.random.SeedSequence)
    expected = [np.random.default_rng(child).random(3).tolist() for child in seq.spawn(2)]
    sub = variant_sub_rngs(SEED, 3, 1, "pv_trip", 2, 2)
    assert [rng.random(3).tolist() for rng in sub] == expected


def test_resampling_attempts_get_their_own_draws() -> None:
    a0 = variant_rng(SEED, 0, 0, "line_length", attempt=0).random()
    a1 = variant_rng(SEED, 0, 0, "line_length", attempt=1).random()
    assert a0 != a1
    assert a0 == variant_rng(SEED, 0, 0, "line_length").random()


def test_seed_columns_are_stable_fingerprints() -> None:
    v = variant_seed(SEED, 1, 2)
    s = scenario_seed(SEED, 1, 2, 3)
    assert isinstance(v, int)
    assert 0 <= v < 2**64
    assert 0 <= s < 2**64
    assert v != s
    assert v == variant_seed(SEED, 1, 2)
    expected = int(
        np.random.SeedSequence(SEED, spawn_key=(0, 1, 2, 3)).generate_state(1, np.uint64)[0]
    )
    assert s == expected


@pytest.mark.parametrize("bad", [(-1, 0), (0, -1), (2**64, 0), (0, MAX_VARIANT_INDEX + 1)])
def test_tree_bounds(bad: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        variant_sequence(SEED, *bad)
    with pytest.raises(ValueError, match="seed must be"):
        variant_sequence(-1, 0, 0)


def test_stream_bounds() -> None:
    with pytest.raises(ValueError, match="stream name"):
        variant_rng(SEED, 0, 0, "")
    with pytest.raises(ValueError, match="stream name"):
        variant_sub_rngs(SEED, 0, 0, "", 0, 2)
    with pytest.raises(ValueError, match="stream name"):
        scenario_rng(SEED, 0, 0, 0, "")
    with pytest.raises(ValueError, match="attempt must be"):
        variant_rng(SEED, 0, 0, "line_length", attempt=-1)
    with pytest.raises(ValueError, match="scenario index"):
        scenario_rng(SEED, 0, 0, MAX_SCENARIO_INDEX + 1, "load_noise")
    with pytest.raises(ValueError, match="scenario index"):
        scenario_sequence(SEED, 0, 0, -1)
