"""Unit tests for the split of ``opf/problem.py``: :mod:`opf/costs` (:class:`Costs`,
:func:`economic` and their validation), :mod:`opf/layout` (:class:`NLPLayout` and its slice
invariants), the re-exports of ``opf/problem.py`` and the ZIP loads' guarded ``ca.sqrt(u2)``.

The ``Costs`` and ``NLPLayout`` tests import no CasADi, so they also run without the ``opf``
extra; the guard and re-export tests skip without it.
"""

from __future__ import annotations

import ast
import inspect
import itertools
from dataclasses import MISSING, FrozenInstanceError, fields, replace
from pathlib import Path

import numpy as np
import pytest

import gridfm_datakit_distr.opf.costs as opf_costs
import gridfm_datakit_distr.opf.layout as opf_layout
from gridfm_datakit_distr.opf.costs import DG_C1, Costs, economic
from gridfm_datakit_distr.opf.layout import NLPLayout

DIMS = {
    "n_nodes": 5,
    "n_load_branches": 3,
    "n_gen_branches": 2,
    "n_controls": 2,
    "n_source_nodes": 3,
    "n_switch_currents": 4,
    "n_zip_branches": 1,
    "n_pairs": 6,
    "n_circles": 2,
    "n_trafo_power_rows": 2,
    "n_kcl_rows": 20,
    "n_line_rows": 7,
    "export_split": True,
}


def build(**overrides: object) -> NLPLayout:
    """The layout of the reference dimensions, with ``overrides`` changed."""
    dims = {**DIMS, **overrides}
    return NLPLayout.build(**dims)  # type: ignore[arg-type]


def blocks(layout: NLPLayout, prefix: str) -> list[slice]:
    """The layout's slice fields with this prefix, in definition order."""
    return [
        value
        for f in fields(NLPLayout)
        if f.name.startswith(prefix) and isinstance((value := getattr(layout, f.name)), slice)
    ]


# ----------------------------------------------------------------------------- Costs


def test_the_economic_preset() -> None:
    """Source ``c1 = 1``, DG ``c1 = DG_C1``, everything else 0; no export split, no ``cq``."""
    costs = economic(2, 1, 1)
    assert costs.c1.tolist() == [1.0, 0.0, 0.0, 0.0, DG_C1]  # source, 2 PV, 1 bess, 1 DG
    assert costs.c2.tolist() == [0.0] * 5
    assert costs.cq is None
    assert costs.c1_export == 1.0
    assert not costs.export_split
    assert economic(0).c1.tolist() == [1.0]


def test_the_source_costs_are_checked() -> None:
    """A negative source ``c2``, an export price outside ``[0, c1]``, a negative export ``c2``."""
    with pytest.raises(ValueError, match="source c2"):
        Costs(c1=np.array([1.0, 0.0]), c2=np.array([-1.0, 0.0]))
    with pytest.raises(ValueError, match="source_c1_export"):
        Costs(c1=np.array([1.0]), c2=np.zeros(1), source_c1_export=1.5)
    with pytest.raises(ValueError, match="source_c1_export"):
        Costs(c1=np.array([1.0]), c2=np.zeros(1), source_c1_export=-0.1)
    with pytest.raises(ValueError, match="source_c2_export"):
        Costs(c1=np.array([1.0]), c2=np.zeros(1), source_c2_export=-1e-6)


def test_a_negative_source_c1_is_refused() -> None:
    """Without an export price the source's ``c1`` is its export price too, so it must be >= 0;
    with one, the range check bounds it."""
    with pytest.raises(ValueError, match="source c1"):
        Costs(c1=np.array([-1.0]), c2=np.zeros(1))
    with pytest.raises(ValueError, match="source_c1_export"):
        Costs(c1=np.array([-1.0]), c2=np.zeros(1), source_c1_export=0.5)


def test_empty_coefficients_are_refused() -> None:
    """The source's coefficient exists: ``c1`` and ``c2`` are non-empty."""
    with pytest.raises(ValueError, match="empty"):
        Costs(c1=np.zeros(0), c2=np.zeros(0))
    with pytest.raises(ValueError, match="empty"):
        Costs(c1=np.array([1.0]), c2=np.zeros(0))
    with pytest.raises(ValueError, match="empty"):
        Costs(c1=np.zeros(0), c2=np.array([0.0]))


def test_non_finite_coefficients_are_refused() -> None:
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            Costs(c1=np.array([1.0, bad]), c2=np.zeros(2))
        with pytest.raises(ValueError, match="finite"):
            Costs(c1=np.array([1.0]), c2=np.array([0.0, bad]))
        with pytest.raises(ValueError, match="finite"):
            Costs(c1=np.array([1.0]), c2=np.zeros(1), cq=np.array([bad]))
    with pytest.raises(ValueError, match="source_c1_export"):
        Costs(c1=np.array([1.0]), c2=np.zeros(1), source_c1_export=np.nan)
    with pytest.raises(ValueError, match="source_c2_export"):
        Costs(c1=np.array([1.0]), c2=np.zeros(1), source_c2_export=np.inf)


def test_the_export_split_flag() -> None:
    """Anything but ``c1 p`` on both sides splits the source's power into import and export."""
    assert not economic(1).export_split
    cheap = replace(economic(1), source_c1_export=0.5)
    assert cheap.export_split
    assert cheap.c1_export == 0.5
    quadratic = replace(economic(1), c2=np.array([1e-6, 0.0]))
    assert quadratic.export_split  # a source c2 alone splits
    exported = replace(economic(1), source_c2_export=1e-6)
    assert exported.export_split


# ----------------------------------------------------------------------------- NLPLayout


@pytest.mark.parametrize("export_split", [False, True])
@pytest.mark.parametrize("empty", [False, True], ids=["full", "empty-blocks"])
def test_the_slices_are_contiguous_and_exact(export_split: bool, empty: bool) -> None:
    """Every vector's blocks start at 0, touch without gaps or overlaps and cover it exactly,
    also with zero-width blocks (no ZIP branches, switches, controls, circles or line rows)."""
    overrides = {"export_split": export_split}
    if empty:
        overrides.update(
            n_gen_branches=0, n_controls=0, n_switch_currents=0, n_zip_branches=0,
            n_circles=0, n_trafo_power_rows=0, n_line_rows=0,
        )  # fmt: skip
    layout = build(**overrides)
    for prefix, total in (("x_", layout.nx), ("p_", layout.n_par), ("g_", layout.n_g)):
        spans = blocks(layout, prefix)
        assert spans[0].start == 0
        assert spans[-1].stop == total
        for earlier, later in itertools.pairwise(spans):
            assert earlier.stop == later.start  # contiguous, non-overlapping
        for span in spans:
            assert 0 <= span.start <= span.stop <= total
        assert sum(span.stop - span.start for span in spans) == total  # exact cover


def test_the_blocks_sit_where_the_nlp_expects_them() -> None:
    """The reference dimensions: the offsets the NLP's rows and bounds are written against."""
    layout = build()
    n, nlb, ngb, ng, k, ne = 5, 3, 2, 2, 3, 4
    assert layout.x_vr == slice(0, n)
    assert layout.x_vi == slice(n, 2 * n)
    assert layout.x_lr == slice(2 * n, 2 * n + nlb)
    assert layout.x_gp == slice(2 * n + 2 * nlb + 2 * ngb, 2 * n + 2 * nlb + 2 * ngb + ng)
    assert layout.x_gq == slice(layout.x_gp.stop, layout.x_gp.stop + ng)
    assert layout.x_isr.start == 2 * n + 2 * nlb + 2 * ngb + 2 * ng
    assert layout.x_ier.start == layout.x_isr.stop + k
    expected_nx = 2 * n + 2 * nlb + 2 * ngb + 2 * ng + 2 * k + 2 * ne + 2
    assert layout.x_p_exp.stop == layout.nx == expected_nx
    assert layout.p_v_pu == slice(0, 1)
    assert layout.p_wr == slice(1, 2)
    assert layout.p_wi == slice(2, 3)
    assert layout.p_c1 == slice(3, 4 + ng)
    assert layout.p_c1_controls == slice(4, 4 + ng)
    assert layout.p_c2 == slice(4 + ng, 5 + 2 * ng)
    assert layout.p_c2_controls == slice(5 + ng, 5 + 2 * ng)
    assert layout.p_cq == slice(5 + 2 * ng, 5 + 3 * ng)
    assert layout.p_zip_p == slice(5 + 3 * ng, 5 + 3 * ng + 1)
    assert layout.p_c1_export.stop == layout.p_c2_export.start
    assert layout.n_par == layout.p_c2_export.stop == 7 + 3 * ng + 2 * 1
    assert layout.g_kcl == slice(0, 20)
    assert layout.g_load_p == slice(20, 23)
    assert layout.g_load_q == slice(23, 26)
    assert layout.g_gen_p == slice(26, 28)
    assert layout.g_gen_q == slice(28, 30)
    assert layout.g_vpn2 == slice(30, 36)
    assert layout.g_circle == slice(36, 38)
    assert layout.g_trafo_power == slice(38, 40)
    assert layout.g_split == slice(40, 41)
    assert layout.g_line == slice(41, 48)
    assert layout.n_g == 48
    assert layout.g_device == slice(layout.g_kcl.stop, layout.g_line.start)


def test_without_a_split_the_import_export_blocks_are_empty() -> None:
    layout = build(export_split=False)
    assert layout.x_p_imp.start == layout.x_p_imp.stop == layout.nx
    assert layout.x_p_exp.start == layout.x_p_exp.stop == layout.nx
    assert layout.g_split.start == layout.g_split.stop
    assert layout.nx == build().nx - 2
    assert layout.n_g == build().n_g - 1


def test_the_layout_is_immutable() -> None:
    layout = build()
    with pytest.raises(FrozenInstanceError):
        layout.nx = 0  # type: ignore[misc]


def test_a_negative_block_width_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        build(n_nodes=-1)


# ------------------------------------------------------- casadi-free imports and re-exports


def imported_modules(path: Path) -> set[str]:
    """The module names a file imports (absolute imports only)."""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module)
    return roots


@pytest.mark.parametrize("mod", [opf_costs, opf_layout], ids=["costs", "layout"])
def test_costs_and_layout_import_no_casadi_and_no_engine(mod: object) -> None:
    """Both modules stay importable without the ``opf`` extra (their docstrings' promise)."""
    imported = imported_modules(Path(mod.__file__))  # type: ignore[attr-defined]
    forbidden = [
        name
        for name in imported
        if name.partition(".")[0] in {"casadi", "opendssdirect"}
        or name.startswith("gridfm_datakit_distr.engine")
    ]
    assert not forbidden


def test_the_split_modules_are_reexported_from_problem() -> None:
    """Everything importable from ``opf/problem`` before the split still is."""
    pytest.importorskip("casadi")
    import gridfm_datakit_distr.opf.matrices as opf_matrices
    import gridfm_datakit_distr.opf.problem as opf_problem

    assert opf_problem.Costs is opf_costs.Costs
    assert opf_problem.economic is opf_costs.economic
    assert opf_problem.DG_C1 is opf_costs.DG_C1
    assert opf_problem.NLPLayout is opf_layout.NLPLayout
    for name in (
        "_ScaledSource",
        "_branch_currents",
        "_branches",
        "_closed_switches",
        "_flat_start",
        "_incidence",
        "_line_current_matrix",
        "_own_units",
        "_shares",
        "_shunts_only",
        "_trafo_current_matrix",
        "_vector",
        "_zone_rows",
    ):
        assert getattr(opf_problem, name) is getattr(opf_matrices, name)


def test_solve_keeps_its_keywords_and_mirrors_solve_inputs() -> None:
    """``OPFProblem.solve`` keeps its keyword-only parameters, and :class:`SolveInputs` carries
    the same names and defaults, so existing callers are unchanged."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.problem import OPFProblem, SolveInputs

    signature = inspect.signature(OPFProblem.solve).parameters
    params = {n: p for n, p in signature.items() if n != "self"}
    inputs = {f.name: f for f in fields(SolveInputs)}
    assert set(params) == set(inputs)
    for name, param in params.items():
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        field = inputs[name]
        if param.default is inspect.Parameter.empty:
            assert field.default is MISSING
            assert field.default_factory is MISSING  # type: ignore[comparison-overlap]
        else:
            assert field.default == param.default


# ----------------------------------------------------------------------------- ZIP sqrt guard


def test_the_zip_sqrt_guard_keeps_the_derivative_finite_at_zero_voltage() -> None:
    """``u = sqrt(u2 + eps)``: finite first and second derivatives everywhere, and the plain
    square root away from zero; unguarded, the derivative at ``u2 = 0`` is infinite."""
    ca = pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.problem import _ZIP_SQRT_EPS, _zip_magnitude

    u2 = ca.SX.sym("u2")
    u = _zip_magnitude(u2)
    du = ca.Function("du", [u2], [ca.jacobian(u, u2)])
    d2u = ca.Function("d2u", [u2], [ca.jacobian(ca.jacobian(u, u2), u2)])
    for value in (0.0, 1e-30, 1e-12, 1e-6, 1.0):
        assert np.isfinite(float(du(value)))
        assert np.isfinite(float(d2u(value)))
    raw = ca.Function("raw", [u2], [ca.jacobian(ca.sqrt(u2), u2)])
    assert not np.isfinite(float(raw(0.0)))  # unguarded: infinite at zero
    at = ca.Function("at", [u2], [u])
    assert float(at(1.0)) == pytest.approx(1.0, abs=1e-9)  # the plain root at 1 pu
    assert float(at(0.0)) == pytest.approx(float(np.sqrt(_ZIP_SQRT_EPS)), rel=1e-9)


def test_the_zip_row_jacobian_is_finite_at_zero_voltage() -> None:
    """A ZIP row ``z u^2 + i u + p`` at ``u2 = |V|^2 = 0``: guarded, its Jacobian and Hessian in
    the branch voltages are finite; unguarded, the Jacobian is NaN there."""
    ca = pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.problem import _zip_magnitude

    vr, vi = ca.SX.sym("vr"), ca.SX.sym("vi")
    u2 = vr**2 + vi**2
    z, i, p = 0.3, 0.3, 0.4
    row = z * u2 + i * _zip_magnitude(u2) + p
    jac = ca.Function("row_jac", [vr, vi], [ca.jacobian(row, ca.vertcat(vr, vi))])
    hess = ca.Function("row_hess", [vr, vi], [ca.hessian(row, ca.vertcat(vr, vi))[0]])
    assert np.all(np.isfinite(np.asarray(jac(0.0, 0.0), dtype=np.float64)))
    assert np.all(np.isfinite(np.asarray(hess(0.0, 0.0), dtype=np.float64)))
    raw = z * u2 + i * ca.sqrt(u2) + p
    raw_jac = ca.Function("raw_row_jac", [vr, vi], [ca.jacobian(raw, ca.vertcat(vr, vi))])
    assert not np.all(np.isfinite(np.asarray(raw_jac(0.0, 0.0), dtype=np.float64)))
