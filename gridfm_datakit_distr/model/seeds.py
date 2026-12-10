"""Seed tree: every draw comes from a :class:`numpy.random.SeedSequence` fixed by its position in
the tree, never by the order of the work:

    variant (n, k)            SeedSequence(seed, spawn_key=(n0, n1, k))
    scenario (n, k, s)        SeedSequence(seed, spawn_key=(n0, n1, k, s))   variant.spawn[s]
    variant stream t, try a   SeedSequence(seed, spawn_key=(n0, n1, k, 2**31, tag(t), a))
    its child c               variant stream t, try a .spawn[c]   (:func:`variant_sub_rngs`)
    scenario stream t         SeedSequence(seed, spawn_key=(n0, n1, k, s, tag(t)))

``n0``, ``n1`` are the 32-bit words of :func:`network_key` (a network's draws ignore the other
networks), ``k`` the variant index, ``s < 2**31`` the scenario index, so variant streams never
share a key with a scenario. Each quantity has its own stream ``t``, a name chosen by its caller
(``"line_length"``, ``"opf_costs"``, …); ``tag(t)`` is its 32-bit BLAKE2b digest, the same in every
process (unlike ``hash``): enabling or resizing one quantity never shifts another's draws. The
``seed`` columns (outputs.md §4, §5) are 64-bit fingerprints of a node's sequence.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from gridfm_datakit_distr.model.ids import MAX_SCENARIO_INDEX, MAX_VARIANT_INDEX, SCENARIO_BITS
from gridfm_datakit_distr.model.ids import network_key as network_key


def _tag(stream: str) -> int:
    if not stream:
        raise ValueError("stream name must not be empty")
    return int.from_bytes(hashlib.blake2b(stream.encode("utf-8"), digest_size=4).digest(), "big")


def _key(seed: int, net: int, k: int, s: int | None = None) -> tuple[int, ...]:
    """The checked spawn key ``(n0, n1, k[, s])`` of a node."""
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    bounds = [("network key", net, 2**64 - 1), ("variant index", k, MAX_VARIANT_INDEX)]
    if s is not None:
        bounds.append(("scenario index", s, MAX_SCENARIO_INDEX))
    for name, value, top in bounds:
        if not 0 <= value <= top:
            raise ValueError(f"{name} must be in [0, {top}], got {value}")
    return (net >> 32, net & 0xFFFF_FFFF, k) + (() if s is None else (s,))


def variant_sequence(seed: int, net: int, k: int) -> SeedSequence:
    """The sequence of variant ``k`` of the network of key ``net``."""
    return SeedSequence(seed, spawn_key=_key(seed, net, k))


def scenario_sequence(seed: int, net: int, k: int, s: int) -> SeedSequence:
    """The sequence of scenario ``s`` of variant ``k`` of the network of key ``net``."""
    return SeedSequence(seed, spawn_key=_key(seed, net, k, s))


def _variant_stream(seed: int, net: int, k: int, stream: str, attempt: int) -> SeedSequence:
    key = _key(seed, net, k)
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}")
    return SeedSequence(seed, spawn_key=(*key, 1 << SCENARIO_BITS, _tag(stream), attempt))


def variant_rng(seed: int, net: int, k: int, stream: str, attempt: int = 0) -> Generator:
    """Generator of the per-variant quantity ``stream``; ``attempt`` numbers the resamplings of a
    variant that failed its checks."""
    return default_rng(_variant_stream(seed, net, k, stream, attempt))


def variant_sub_rngs(
    seed: int, net: int, k: int, stream: str, attempt: int, count: int
) -> list[Generator]:
    """Generators of ``count`` quantities drawn from one per-variant stream, one per child of its
    sequence (``SeedSequence.spawn``): a quantity that draws nothing does not shift the others."""
    return [default_rng(c) for c in _variant_stream(seed, net, k, stream, attempt).spawn(count)]


def scenario_rng(seed: int, net: int, k: int, s: int, stream: str) -> Generator:
    """Generator of the per-scenario quantity ``stream``."""
    return default_rng(SeedSequence(seed, spawn_key=(*_key(seed, net, k, s), _tag(stream))))


def variant_seed(seed: int, net: int, k: int) -> int:
    """The ``seed`` column of a variant: 64-bit fingerprint of its sequence."""
    return int(variant_sequence(seed, net, k).generate_state(1, np.uint64)[0])


def scenario_seed(seed: int, net: int, k: int, s: int) -> int:
    """The ``seed`` column of a scenario: 64-bit fingerprint of its sequence."""
    return int(scenario_sequence(seed, net, k, s).generate_state(1, np.uint64)[0])
