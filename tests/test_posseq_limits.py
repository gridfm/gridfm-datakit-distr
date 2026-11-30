"""The export's voltage limits are on the export's own voltage base."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.solve.pf_batch import VariantRunner, prepare_options
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.targets import collect_targets
from tests.circuits import VARIANT_FEEDER, write_circuit
from tests.test_posseq import CONFIG, stored, view_of


def test_limits_on_a_nominal_voltage_other_than_the_base(tmp_path: Path) -> None:
    """The LV level is nominally 230 V phase to neutral on a 0.4 kV base (230.94 V), as the CSIRO
    feeders are 230 V on 416 V: the limits, per unit of the nominal voltage in the config, become
    per unit of the base the export's ``vn_kv`` states, so that ``min_vm_pu · vn_kv`` is the
    same voltage."""
    write_circuit(tmp_path / "src", VARIANT_FEEDER)
    net = Network(id="t/net", source="src", master="master.dss", nominal_kv_ln={0.4: 0.23})
    cfg = GenerationConfig.model_validate(copy.deepcopy(CONFIG))
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(net, options, tmp_path))
    result = generate_variant(net, targets, cfg.variants, 5, 0, options=options, root=tmp_path)
    runner = VariantRunner(net, result, cfg, 0, root=tmp_path)
    view = view_of(runner, cfg)
    view.solve(stored(runner, runner.run(0)))
    buses = view.state_tables()["views/posseq/buses"].to_pylist()
    lv = [b for b in buses if b["vn_kv"] == pytest.approx(0.4)]
    mv = [b for b in buses if b["vn_kv"] == pytest.approx(11.0)]
    assert lv
    assert mv
    vmin, vmax = cfg.networks.voltage_limits.vmin_pu, cfg.networks.voltage_limits.vmax_pu
    ratio = 230.0 / (400.0 / np.sqrt(3.0))
    for b in lv:
        assert (b["min_vm_pu"], b["max_vm_pu"]) == pytest.approx((vmin * ratio, vmax * ratio))
    for b in mv:  # no nominal declared: the base
        assert (b["min_vm_pu"], b["max_vm_pu"]) == pytest.approx((vmin, vmax))
