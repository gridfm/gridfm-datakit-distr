"""Tests for the neutral classification and grounding detection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import DssContext
from gridfm_datakit_distr.extract.extract_electrical import extract_electrical
from gridfm_datakit_distr.model.electrical import ElectricalModel, Element
from gridfm_datakit_distr.model.ground import floating_zones, tied_to_ground
from gridfm_datakit_distr.normalize.neutral import NeutralError, check_neutral, classify_neutral
from gridfm_datakit_distr.normalize.phases import phase_consistency
from tests.circuits import (
    ADVERSARIAL,
    ALL_CLASSES,
    CONTROLLED,
    FOUR_WIRE,
    FOUR_WIRE_GROUND_OHM,
    LATERAL,
    MV_LV_FLOATING,
    MV_LV_MIXED,
    MV_LV_RNEUT,
    RNEUT_OHM,
    TWO_BUS,
    mv_lv,
    write_circuit,
)


def extracted(tmp_path: Path, files: dict[str, str]) -> ElectricalModel:
    ctx = DssContext.new()
    ctx.load(write_circuit(tmp_path, files))
    ctx.set_options(tolerance=1e-10, max_iterations=500)
    assert ctx.solve().converged
    return extract_electrical(ctx, "t", "t/base")


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (TWO_BUS, "kron"),
        (LATERAL, "kron"),
        (CONTROLLED, "kron"),
        (ADVERSARIAL, "kron"),
        (ALL_CLASSES, "kron"),
        (FOUR_WIRE, "explicit"),
        (MV_LV_RNEUT, "explicit"),
    ],
    ids=[
        "two_bus",
        "lateral",
        "controlled",
        "adversarial",
        "all_classes",
        "four_wire",
        "mv_lv_rneut",
    ],
)
def test_representation(tmp_path: Path, files: dict[str, str], expected: str) -> None:
    report = classify_neutral(extracted(tmp_path, files))
    assert report.representation == expected
    check_neutral(report, expected)  # type: ignore[arg-type]


def test_reactor_grounding_of_the_source_neutral(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, FOUR_WIRE))
    assert set(report.grounded_neutrals) == {"src.4"}
    assert report.grounded_neutrals["src.4"] == pytest.approx(FOUR_WIRE_GROUND_OHM, rel=1e-9)
    assert report.floating_islands == ()


def test_transformer_rneut_grounding(tmp_path: Path) -> None:
    model = extracted(tmp_path, MV_LV_RNEUT)
    report = classify_neutral(model)
    assert set(report.grounded_neutrals) == {"lv.4"}
    # Rneut sits inside the transformer Yprim; the anti-float shunt adds a few ppm.
    assert report.grounded_neutrals["lv.4"] == pytest.approx(RNEUT_OHM, rel=1e-3)
    zones = {z.buses: z.kind for z in report.zones}
    assert zones[("mv", "mv2")] == "three_wire"
    assert zones[("c", "lv")] == "explicit"


def test_floating_neutral_is_an_error(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, MV_LV_FLOATING))
    assert report.representation == "explicit"
    assert report.floating_islands == (("c.4", "lv.4"),)
    with pytest.raises(NeutralError, match="floating neutral"):
        check_neutral(report)
    assert not report.passes("explicit")


def test_mixed_is_an_error_by_default(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, MV_LV_MIXED))
    assert report.representation == "mixed"
    with pytest.raises(NeutralError, match="mixed"):
        check_neutral(report)
    check_neutral(report, "mixed")  # a catalog that expects mixed accepts it
    assert report.passes("mixed")


def test_unexpected_representation_fails_c6(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, TWO_BUS))
    with pytest.raises(NeutralError, match="expected explicit"):
        check_neutral(report, "explicit")


# ------------------------------------------------- grounding read per galvanic group
YG_Y = "Buses=[mv2.1.2.3.0 lv.1.2.3.4] Conns=[Wye Wye]"


def yg_y(extra: str) -> dict[str, str]:
    """MV_LV with a grounded-wye primary: the windings couple the LV neutral to the primary's
    ground magnetically, never galvanically."""
    master = mv_lv(extra)["master.dss"]
    return {"master.dss": master.replace("Buses=[mv2.1.2.3 lv.1.2.3.4] Conns=[Delta Wye]", YG_Y)}


def test_a_grounded_primary_does_not_ground_the_secondary_neutral(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, yg_y("")))
    assert report.grounded_neutrals == {}
    assert report.floating_islands == (("c.4", "lv.4"),)


def test_a_secondary_rneut_reads_as_itself_behind_a_grounded_primary(tmp_path: Path) -> None:
    report = classify_neutral(extracted(tmp_path, yg_y("Rneut=5 Xneut=0.01")))
    assert set(report.grounded_neutrals) == {"lv.4"}
    assert report.grounded_neutrals["lv.4"] == pytest.approx(RNEUT_OHM, rel=1e-3)


def test_a_solid_primary_neutral_does_not_hide_the_secondary_grounding(tmp_path: Path) -> None:
    """YNyn with Rneut=0 on the primary (a huge admittance) and the secondary star point at
    node 0 through Rneut: the secondary's tie to ground is judged within its own winding."""
    master = (
        mv_lv("")["master.dss"]
        .replace(
            "Buses=[mv2.1.2.3 lv.1.2.3.4] Conns=[Delta Wye]",
            "Buses=[mv2.1.2.3 lv.1.2.3] Conns=[Wye Wye]",
        )
        .replace(
            "%Rs=[0.05 0.05] ", "%Rs=[0.05 0.05] wdg=1 Rneut=0 Xneut=0 wdg=2 Rneut=5 Xneut=0.01"
        )
    )
    master = master.replace("bus1=lv.1.2.3.4 bus2=c.1.2.3.4 phases=4 linecode=lc4",
                            "bus1=lv.1.2.3 bus2=c.1.2.3 phases=3 r1=0.2 x1=0.08 r0=0.6 x0=0.3 "
                            "c1=0 c0=0").replace("bus1=c.1.4", "bus1=c.1")  # fmt: skip
    assert floating_zones(extracted(tmp_path, {"master.dss": master})) == []


def test_an_element_without_admittance_ties_nothing_to_ground(tmp_path: Path) -> None:
    model = extracted(tmp_path, MV_LV_RNEUT)
    t = next(e for e in model.elements if e.element_class == "transformer")
    assert t.yprim is not None
    assert not any(tied_to_ground(replace(t, yprim=np.zeros_like(t.yprim))))


def test_an_open_switch_separates_what_it_would_join(tmp_path: Path) -> None:
    """The section behind an open switch is neither reached from the source (C5) nor in the
    source's grounded zone."""
    master = FOUR_WIRE["master.dss"].replace(
        "Set VoltageBases",
        "New Line.sw bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 switch=yes\n"
        "New Load.far bus1=b2.1.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1\n"
        "Open Line.sw 1\nSet VoltageBases",
    )
    model = extracted(tmp_path, {"master.dss": master})
    behind = {f"b2.{k}" for k in (1, 2, 3, 4)}
    assert set(phase_consistency(model).islanded) == behind
    assert [{model.nodes[i].opendss_node for i in z} for z in floating_zones(model)] == [behind]
    assert ("b2.4",) in classify_neutral(model).floating_islands  # its neutral floats too


# --------------------------------------------------------------------------- Bug 4 regression


def _transformer_with_neutral_ground(r_neut_s: float) -> Element:
    """A two-winding transformer, 3 phases + neutral per terminal. The secondary neutral
    (position 7) carries only its shunt to ground (``r_neut_s`` S): within its galvanic group
    (the secondary terminal) its row's largest entry is the shunt alone, against the stiff
    150 S of the phase windings. This is the Bug 4 layout: the old relative threshold
    (1e-3 * 150 = 0.15 S) hid a 0.1 S (10 ohm) resistive ground."""
    n_cond = 4  # 3 phases + neutral per terminal
    n_pos = 2 * n_cond
    y = np.zeros((n_pos, n_pos), dtype=np.complex128)
    y_stiff = 150.0
    # Primary terminal (positions 0-3): stiff diagonal
    for i in range(n_cond):
        y[i, i] = y_stiff
    # Secondary phases (positions 4-6): stiff diagonal
    for i in range(3):
        y[n_cond + i, n_cond + i] = y_stiff
    # Secondary neutral (position 7): ONLY the shunt to ground, no coupling to the phases
    y[n_cond + 3, n_cond + 3] = r_neut_s
    # Magnetic coupling between the phase positions of the two terminals
    for i in range(3):
        y[i, n_cond + i] = -y_stiff
        y[n_cond + i, i] = -y_stiff
    return Element(
        0,
        "Transformer.t1",
        "transformer",
        True,
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        y,
    )


def test_tied_to_ground_resistive_neutral_on_stiff_transformer() -> None:
    """Bug 4: a resistive neutral ground (Rneut = 10 or 100 ohm -> 0.1 or 0.01 S) on a stiff
    transformer (winding admittance ~150 S) is grounded, not floating. The old relative
    threshold (1e-3 * rows.max() = 0.15 S) misclassified it."""
    for r_neut_s, label in ((0.1, "10 ohm"), (0.01, "100 ohm")):
        element = _transformer_with_neutral_ground(r_neut_s)
        tied = tied_to_ground(element)
        # The secondary neutral (position 7) must be tied to ground
        assert tied[7], f"Rneut={label}: neutral not detected as grounded"


def test_tied_to_ground_anti_float_not_grounded() -> None:
    """Bug 4: OpenDSS's anti-float admittance (~1e-12 S) does not count as grounded."""
    element = _transformer_with_neutral_ground(1e-12)
    tied = tied_to_ground(element)
    assert not tied[7], "anti-float admittance must not count as grounded"
