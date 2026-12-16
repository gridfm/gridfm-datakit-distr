"""Taxonomy of OpenDSS element classes in the electrical model.

Single source of truth for the extractor, the coverage report and the OPF's support check. Class
names are lower case.
"""

from __future__ import annotations

from typing import Literal

Category = Literal["pd", "pc", "source", "control", "unsupported"]

PD_CLASSES = frozenset({"line", "transformer", "capacitor", "reactor"})
"""Power delivery as OpenDSS classes them: their Yprims form the network admittance."""
MODEL_PD_CLASSES = PD_CLASSES | {"switch"}
"""Power-delivery classes of the model: a line with ``Switch=yes`` is class ``switch``."""
LINE_CLASSES = frozenset({"line", "switch"})
"""Classes whose declared ampacity (``rating_a``) bounds the current of every conductor."""
PC_CLASSES = frozenset({"load", "generator", "pvsystem", "storage"})
"""Power conversion: injections, not part of the network admittance."""
UNIT_CLASSES = ("load", "generator", "pvsystem", "storage")
"""The power-conversion classes in the order the units are stored: an enabled element of one of
them draws its power through its branches (:func:`~gridfm_datakit_distr.model.pairs.
unit_branches`), from its OpenDSS ``Phases`` and ``Conn``."""
SOURCE_CLASSES = frozenset({"vsource"})
"""The slack."""
CONTROL_CLASSES = frozenset({"regcontrol", "capcontrol", "energymeter", "monitor", "sensor"})
"""Controllers and meters: skipped by the electrical layer. Inverter controls (InvControl,
ExpControl) change PV behaviour and are unsupported in v1; so are SwtControl, which switches a line
between solves (``Set Mode=Snap`` does not undo it), and GenDispatcher, which sets its generators'
kW while settling (``Set Mode=Snap`` keeps it): a scenario would depend on the one solved before.
Fuse, Recloser, Relay and StorageController are unsupported too: they open their element or
dispatch their fleet while settling and ``Set Mode=Snap`` undoes it, so the taps would settle
against another circuit than the one labelled."""


def category(element_class: str) -> Category:
    """The category of a lower-case OpenDSS class name; anything unknown is unsupported."""
    for name, classes in (("pd", PD_CLASSES), ("pc", PC_CLASSES), ("source", SOURCE_CLASSES),
                          ("control", CONTROL_CLASSES)):  # fmt: skip
        if element_class in classes:
            return name  # type: ignore[return-value]
    return "unsupported"
