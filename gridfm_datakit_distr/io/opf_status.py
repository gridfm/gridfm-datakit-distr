"""The statuses of an ``opf/opf_meta`` row and the test of an OPF label.

These constants and predicates are pure functions of the stored tables: they need neither the
OPF's physics (:mod:`gridfm_datakit_distr.opf.support`) nor the engine nor CasADi. They live in
``io/`` so that the readers (:mod:`gridfm_datakit_distr.io.reader`), the split tables
(:mod:`gridfm_datakit_distr.io.splits`) and the views built on them never import ``opf/``;
:mod:`gridfm_datakit_distr.opf.support` re-exports them for backward compatibility.
"""

from __future__ import annotations

from typing import cast

import pyarrow as pa
import pyarrow.compute as pc

SOLVED = "Solve_Succeeded"
"""The only Ipopt status that counts as solved."""
FIXED_FEASIBLE = "fixed_feasible"
"""Status of a class-A scenario with nothing free (PV and wind units without available power or a
reactive range, dispatchable generators out of service or absent): the NLP's equations are the
power flow's, whose solution meets every bound, so the power flow at p = q = 0 is the label. Not
solved with Ipopt; verified in OpenDSS and written to ``opf/opf_der`` and
``opf/opf_node_results``."""
NO_FREE_VARIABLE = "no_free_variable"
"""Status of a class-B scenario whose PV units, wind units and dispatchable generators are all
fixed: none placed, PV and wind units without available power or a reactive range, generators out
of service (availability 0). Not solved: nothing can move to remove the violation."""
LABEL_STATUSES = frozenset({SOLVED, FIXED_FEASIBLE})
"""``opf_status`` values that can carry an OPF label: one does when its dispatch is also
verified (:func:`is_opf_label`)."""


def is_opf_label(status: str, verified: bool | None) -> bool:
    """Whether an ``opf/opf_meta`` row is an OPF label: ``status`` in :data:`LABEL_STATUSES` and
    the dispatch verified in OpenDSS (``verified`` True). Only labels have rows in ``opf_der`` and
    ``opf_node_results``, a curtailment and active-limit counts."""
    return status in LABEL_STATUSES and verified is True


def opf_label_mask(table: pa.Table) -> pa.ChunkedArray[pa.BooleanScalar]:
    """:func:`is_opf_label` of each row of ``opf/opf_meta`` rows ``table`` (columns
    ``opf_status`` and ``verified``; a null ``verified`` is no label)."""
    status = pc.is_in(table["opf_status"], pa.array(sorted(LABEL_STATUSES)))
    verified = table["verified"]
    mask = pc.and_(status, pc.and_kleene(pc.is_valid(verified), verified))  # null: False
    return cast("pa.ChunkedArray[pa.BooleanScalar]", mask)  # the stubs make it an Array
