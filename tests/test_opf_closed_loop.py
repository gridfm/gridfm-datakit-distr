"""The stored OPF labels are self-contained: the dispatch in ``opf/opf_der``, the loads and the
network admittance reproduce ``opf/opf_node_results`` without OpenDSS (needs ``opf``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from tests.circuits import opf_catalog
from tests.test_opf_labels import config

TOLERANCE_PU = 1e-6
"""As for the power-flow labels: float32 set points, voltages verified within 1e-6 pu."""


def test_the_opf_tables_reproduce_the_opf_voltages(tmp_path: Path) -> None:
    out = tmp_path / "out"
    generate(config(**{"networks.include": ["t/lv"]}), out, catalog=opf_catalog(tmp_path),
             root=tmp_path)  # fmt: skip
    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    opf = reader.opf(ids)
    solved = [r["scenario_id"] for r in opf["opf/opf_meta"].to_pylist()
              if r["opf_status"] in LABEL_STATUSES]  # fmt: skip
    assert solved
    der = {}
    for r in opf["opf/opf_der"].to_pylist():
        der.setdefault(r["scenario_id"], {})[r["element_idx"]] = -complex(r["p_w"], r["q_var"])
    nodes = opf["opf/opf_node_results"].sort_by([("scenario_id", "ascending"),
                                                 ("node_idx", "ascending")])  # fmt: skip
    v_of: dict[int, list[complex]] = {}
    for r in nodes.to_pylist():
        v_of.setdefault(r["scenario_id"], []).append(complex(r["v_re"], r["v_im"]))
    worst = 0.0
    for sc in reader.scenarios(solved):
        drawn = {**sc.s_drawn, **der[sc.scenario_id]}  # the OPF's dispatch over the PF's
        labelled = dataclasses.replace(sc, s_drawn=drawn, v=np.array(v_of[sc.scenario_id]))
        worst = max(worst, closed_loop(labelled).max_dv_pu)
    assert worst <= TOLERANCE_PU, worst
