"""A line's declared ampacity, whatever the order of its rating properties."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.extract_electrical import declared_line_amps
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.compile import compile_network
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


EDITED = """\
Clear
New Circuit.amps basekv=0.4 pu=1.0 phases=3 bus1=src
New Linecode.bare nphases=3 units=km r1=0.3 x1=0.1 r0=0.6 x0=0.3 c1=0 c0=0
New Linecode.rated nphases=3 units=km r1=0.3 x1=0.1 r0=0.6 x0=0.3 c1=0 c0=0 normamps=120
New Line.bare bus1=src bus2=a phases=3 linecode=bare length=0.1 units=km
New Line.rated bus1=a bus2=b phases=3 linecode=rated length=0.1 units=km
New Line.own bus1=b bus2=c phases=3 linecode=bare length=0.1 units=km normamps=90
New Load.c bus1=c phases=3 kV=0.4 kW=10 kvar=3 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
"""

# As a variant's neutral-impedance edit writes it: the matrices drop the LineCode.
MATRIX_EDIT = (
    "Edit {} rmatrix=[0.4 | 0.1 0.4 | 0.1 0.1 0.4] xmatrix=[0.15 | 0.05 0.15 | 0.05 0.05 0.15] "
    "cmatrix=[0 | 0 0 | 0 0 0] units=km length=0.1"
)


def test_a_variant_edit_of_the_line_matrices_keeps_the_declared_ampacity(tmp_path: Path) -> None:
    write_circuit(tmp_path / "src", {"master.dss": EDITED})
    net = Network(id="t/e", source="src", master="master.dss")
    edits = [MATRIX_EDIT.format(n) for n in ("Line.bare", "Line.rated", "Line.own")]
    model = prepare_network(net, root=tmp_path, edits=edits).model
    rating = {e.name: e.rating_a for e in model.elements}
    assert rating["Line.bare"] is None  # nothing declared: not the engine's 400 A default
    assert rating["Line.rated"] == pytest.approx(120.0)
    assert rating["Line.own"] == pytest.approx(90.0)


# The rated line comes last, so it is the engine's active Line after the compilation.
STALE = """\
Clear
New Circuit.amps basekv=0.4 pu=1.0 phases=3 bus1=src
New Linecode.bare nphases=3 units=km r1=0.3 x1=0.1 r0=0.6 x0=0.3 c1=0 c0=0
New Linecode.rated nphases=3 units=km r1=0.3 x1=0.1 r0=0.6 x0=0.3 c1=0 c0=0 normamps=150
New Line.bare bus1=src bus2=a phases=3 linecode=bare length=0.1 units=km
New Line.rated bus1=a bus2=b phases=3 linecode=rated length=0.1 units=km
New Load.b bus1=b phases=3 kV=0.4 kW=10 kvar=3 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
"""


def test_the_declared_ampacity_ignores_the_engine_active_line(tmp_path: Path) -> None:
    write_circuit(tmp_path / "src", {"master.dss": STALE})
    net = Network(id="t/s", source="src", master="master.dss")
    ctx = DssContext.new()
    compile_network(ctx, net, tmp_path)
    ctx.api.Lines.Name("rated")
    assert declared_line_amps(ctx) == {"line.bare": None, "line.rated": pytest.approx(150.0)}
    edits = [MATRIX_EDIT.format("Line.bare")]

    def ratings(**kw: list[str]) -> dict[str, float | None]:
        model = prepare_network(net, root=tmp_path, **kw).model
        return {e.name: e.rating_a for e in model.elements if e.element_class == "line"}

    assert ratings(edits=edits) == ratings() == {"Line.bare": None, "Line.rated": 150.0}
