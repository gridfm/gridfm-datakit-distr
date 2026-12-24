"""The event-driven QSTS clock on catalog regulated feeders (B13 D05).

IEEE 13 and IEEE 34 with the input deck of spike s91 (EDP rural households, 50 per customer,
scaled to its nominal peak, hourly rows mapped explicitly per customer), source at 1 pu, no DER,
ticks of 1 s: the event-driven clock reproduces the fixed ticks' control events exactly, and
every hourly output's state, status, live and frozen voltages and interval energies within the
existing tolerance, with far fewer live solves.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.scenarios.feeder import MappedSeriesProvider, SeriesProvenance
from gridfm_datakit_distr.solve.pf_batch import prepare_options
from gridfm_datakit_distr.solve.qsts import QstsPath, QstsRunner
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets
from integrationtests.test_qsts_windows import households, s91_deck
from tests.test_qsts_clock import assert_same_path

pytestmark = [pytest.mark.network_data, pytest.mark.slow]

START, WARMUP, STEPS = 0, 24, 144  # a week of hourly rows: 24 h of warm-up, 144 h reported


def config(network_id: str, adaptive: bool) -> GenerationConfig:
    data: dict[str, Any] = {
        "dataset_name": "c",
        "networks": {"include": [network_id]},
        "variants": {"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0},
        "loads": {"provider": "network_loadshapes", "same_timestamp": True},
        "pv": {"penetration": 0.0},
        "scenarios": {
            "mode": "qsts",
            "source_voltage_pu": 1.0,
            "source_unbalance": 0.0,
            "trajectories": {
                "start_indices": [START],
                "warmup_steps": WARMUP,
                "steps": STEPS,
                "input_step_s": 3600,
                "output_step_s": 3600,
            },
            "controls": {"mode": "time", "step_s": 1, "adaptive": adaptive},
        },
        "settings": {"seed": 1, "chunk_size": 8, "residual_sample_rate": 1.0},
    }
    return GenerationConfig.model_validate(copy.deepcopy(data))


def path_of(network_id: str, index: int, adaptive: bool) -> QstsPath:
    network = load_catalog().network(network_id)
    cfg = config(network_id, adaptive)
    options = prepare_options(cfg)
    prepared = prepare_network(network, options)
    customers = customers_of(prepared)
    houses, _ = households()
    p = s91_deck(customers, houses, index)
    q = p * np.array([c.q_var / c.p_w for c in customers])[:, None]
    provenance = SeriesProvenance(
        source_id="edp/rural households x50", checksum="-", unit="W", sign=1, scale=1.0,
        start_time_s=0, interval_s=3600,
    )  # fmt: skip
    assignments = {c.element: k for k, c in enumerate(customers)}
    provider = MappedSeriesProvider(tuple(customers), provenance, p, q, assignments)
    variant = generate_variant(
        network, collect_targets(prepared), VariantSpec(cfg.variants, pv=cfg.pv, wind=cfg.wind),
        1, 0, options=options,
    )  # fmt: skip
    assert variant.status == "ok", variant.failures
    path = QstsRunner(network, variant, cfg, 0, provider=provider).run_path(0)
    assert path.failure is None, path.failure
    return path


@pytest.mark.parametrize(("network_id", "index"), [("ieee13", 0), ("ieee34", 1)])
def test_event_driven_clock_on_regulated_feeders(
    network_master: Callable[[str], Path], network_id: str, index: int
) -> None:
    network_master(network_id)
    network_master("edp/rural")
    fixed = path_of(network_id, index, adaptive=False)
    adaptive = path_of(network_id, index, adaptive=True)
    assert_same_path(fixed, adaptive)
    assert len(fixed.events) > 10  # the regulators act through the week
    assert fixed.live_solves == (WARMUP + STEPS) * 3600
    assert adaptive.live_solves < fixed.live_solves // 50
    assert all(o.outcome.pf_status == "converged" for o in fixed.outputs)
