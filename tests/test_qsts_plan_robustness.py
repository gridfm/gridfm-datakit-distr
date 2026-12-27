"""Regressions of planned windows on QSTS paths (needs the ``opf`` extra): what must never cost a
trajectory its baseline, and what bounds a window's replay.

- A tariff the coupled solver refuses is refused by the config, before anything runs.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.opf.temporal import Tariff, TemporalInputs, resolve
from tests.test_qsts_plans_generate import DEFAULT_PLANS, plan_config

# ----------------------------------------------------------------------------- tariffs


@pytest.mark.parametrize(
    ("buy", "sell"),
    [
        ([0.0, 20.0, 120.0, 120.0], 0.0),  # export at import in period 0 only: a mix
        ([20.0, 20.0, 120.0, 120.0], [20.0, 0.0, 0.0, 0.0]),  # a mix
        (20.0, -1.0),  # a negative export price
        (20.0, 30.0),  # an inversion
        ([20.0, 20.0, 120.0, 120.0], 0.0),  # below import in every period
        ([20.0, 20.0, 120.0, 120.0], [20.0, 20.0, 120.0, 120.0]),  # equal in every period
        (0.0, 0.0),
    ],
)
def test_the_config_refuses_exactly_the_tariffs_the_solver_refuses(
    buy: float | list[float], sell: float | list[float]
) -> None:
    raw = plan_config(
        plans={**DEFAULT_PLANS, "tariff": {"buy_eur_per_mwh": buy, "sell_eur_per_mwh": sell}}
    )
    inputs = TemporalInputs(
        dt_s=[900.0] * 4, tariff=Tariff(buy_eur_per_mwh=buy, sell_eur_per_mwh=sell)
    )
    try:
        resolve(inputs, np.full(4, 0.25), 0, 0)
    except ValueError:
        with pytest.raises(ValueError, match="sell_eur_per_mwh"):
            GenerationConfig.model_validate(raw)
    else:
        GenerationConfig.model_validate(raw)
