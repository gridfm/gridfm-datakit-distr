"""A line's declared ampacity, whatever the order of its rating properties."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from tests.circuits import write_circuit

MASTER = """\
Clear
New Circuit.amps basekv=0.4 pu=1.0 phases=3 bus1=src
New Linecode.lc nphases=3 units=km r1=0.3 x1=0.1 r0=0.6 x0=0.3 c1=0 c0=0
New Line.after bus1=src bus2=a phases=3 {after}
New Line.default bus1=a bus2=b phases=3 linecode=lc length=0.1 units=km
New Load.b bus1=b phases=3 kV=0.4 kW=10 kvar=3 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
"""


@pytest.mark.parametrize(
    "after",
    [
        "linecode=lc length=0.1 units=km emergamps=200 normamps=150",
        "linecode=lc length=0.1 units=km normamps=150 emergamps=200",
        "linecode=lc length=0.1 units=km normamps=150",
        "linecode=lc normamps=150 emergamps=200 length=0.1 units=km",  # right after the code
    ],
)
def test_a_rating_set_on_the_line_after_its_linecode_is_declared(
    tmp_path: Path, after: str
) -> None:
    write_circuit(tmp_path / "src", {"master.dss": MASTER.format(after=after)})
    model = prepare_network(
        Network(id="t/a", source="src", master="master.dss"), root=tmp_path
    ).model
    rating = {e.name: e.rating_a for e in model.elements}
    assert rating["Line.after"] == pytest.approx(150.0)
    assert rating["Line.default"] is None  # the 400 A default: not declared
