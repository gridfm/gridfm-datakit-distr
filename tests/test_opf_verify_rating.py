"""The verification checks the transformer ratings the OPF bounds (needs the ``opf`` extra)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.opf.problem import SOLVED
from gridfm_datakit_distr.opf.support import transformer_loading
from gridfm_datakit_distr.opf.verify import verify
from tests.circuits import OPF_DEVICES
from tests.test_opf_devices import build, solve


def test_a_dispatch_over_a_transformer_rating_is_not_verified(tmp_path: Path) -> None:
    """At the solved dispatch a phase of the transformer carries its share of the 250 kVA rating;
    against a rating 5 % lower, the same dispatch, within every voltage bound, must not verify."""
    case = build(tmp_path, OPF_DEVICES)
    result = solve(case, [250e3, 3e3, 250e3], q_max_var=[0.0, 0.0, 0.0])
    assert result.status == SOLVED
    model = case.prepared.model
    (xfm,) = [e for e in model.elements if e.name == "Transformer.t"]
    assert transformer_loading(xfm, result.v) == pytest.approx(1.0, rel=1e-6)
    assert verify(case.prepared.ctx, model, case.problem.bounds, result).verified
    assert xfm.winding_rating_va is not None
    assert xfm.winding_rating_a is not None
    lower = dataclasses.replace(
        xfm,
        rating_va=0.95 * 250e3,
        winding_rating_va=tuple(0.95 * x for x in xfm.winding_rating_va),
        winding_rating_a=tuple(0.95 * x for x in xfm.winding_rating_a),
    )
    elements = [lower if e is xfm else e for e in model.elements]
    derated = dataclasses.replace(model, elements=elements)
    check = verify(case.prepared.ctx, derated, case.problem.bounds, result)
    assert not check.verified
    assert check.reason is not None
    assert "Transformer.t" in check.reason
