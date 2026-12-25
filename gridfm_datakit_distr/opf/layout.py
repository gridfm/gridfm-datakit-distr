"""The exact slice layout of the OPF NLP's three flat vectors.

The NLP of :class:`~gridfm_datakit_distr.opf.problem.OPFProblem` is written on three flat
vectors — the decision vector ``x``, the parameter vector ``p`` and the constraint vector ``g`` —
and every block of each has a fixed position. :class:`NLPLayout` holds those positions as named
``slice`` descriptors, built once per network state, so no method of the problem re-derives them
with manual offset arithmetic (``o += 2 * nlb``, ``par[-2]``, ...): the layout is the single
source of truth for where each block lives.

Decision vector ``x`` (per unit on each node's base voltage and the power base), in order:

- ``x_vr``, ``x_vi``: the node voltages' real and imaginary parts, ``n`` each;
- ``x_lr``, ``x_li``: the current of each branch of every load and of the network's own units
  (constant-power devices), ``nlb`` each;
- ``x_gr``, ``x_gi``: the current of each branch of every control (PV, wind, storage, DG),
  ``ngb`` each;
- ``x_gp``, ``x_gq``: the active and reactive power of each control, ``ng`` each;
- ``x_isr``, ``x_isi``: the source's current ``I_s`` into each of its nodes, ``k`` each;
- ``x_ier``, ``x_iei``: the current ``I_e`` through each conductor of every closed switch
  (impedance form), ``ne`` each;
- ``x_p_imp``, ``x_p_exp``: the source's import and export, one each, only when its cost splits
  (empty slices otherwise).

Parameter vector ``p``, in order: ``p_v_pu`` (the source's voltage magnitude), ``p_wr``,
``p_wi`` (the real and imaginary parts of its negative-sequence factor ``w``), ``p_c1``,
``p_c2`` (the cost coefficients of the source and then the controls, ``1 + ng`` each), ``p_cq``
(the controls' reactive coefficients, ``ng``), ``p_zip_p``, ``p_zip_q`` (each ZIP branch's share
of its set-point, real and imaginary parts, ``nz`` each), ``p_c1_export``, ``p_c2_export`` (the
source's export prices, read only when the cost splits).

Constraint vector ``g``, in order: ``g_kcl`` (Kirchhoff's current law at every node but an ideal
ground, then the source's impedance rows, then the closed switches' rows), ``g_load_p``,
``g_load_q`` (each load branch's active and reactive power), ``g_gen_p``, ``g_gen_q`` (each
control branch's), ``g_vpn2`` (each bounded voltage pair's squared magnitude), ``g_circle`` (each
circularly bounded control's ``p^2 + q^2``), ``g_trafo_power`` (the rated transformers' power
rows), ``g_split`` (the import/export equality, only when the cost splits) and ``g_line`` (the
rated conductors' and transformer coils' squared current loadings).

CasADi-free and engine-free: pure data, importable without the ``opf`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass


def _spans(widths: tuple[int, ...]) -> tuple[slice, ...]:
    """Contiguous slices of these widths, starting at 0; a zero width gives an empty slice."""
    if any(w < 0 for w in widths):
        raise ValueError(f"negative block width in {widths}")
    out = []
    start = 0
    for width in widths:
        out.append(slice(start, start + width))
        start += width
    return tuple(out)


@dataclass(frozen=True, slots=True)
class NLPLayout:
    """The named slices of one NLP's ``x``, ``p`` and ``g``; see the module docstring.

    Built with :meth:`build`, which makes the slices contiguous, non-overlapping and covering
    each vector exactly: ``x_vr.start == 0``, every block starts where the previous ends, and
    ``nx``, ``n_par`` and ``n_g`` are the vectors' exact lengths.
    """

    # decision vector x
    x_vr: slice
    """Real parts of the node voltages (pu of each node's base)."""
    x_vi: slice
    """Imaginary parts of the node voltages."""
    x_lr: slice
    """Real parts of the load and own-unit branch currents."""
    x_li: slice
    """Imaginary parts of the load and own-unit branch currents."""
    x_gr: slice
    """Real parts of the control branch currents."""
    x_gi: slice
    """Imaginary parts of the control branch currents."""
    x_gp: slice
    """Active power of each control (pu of the power base)."""
    x_gq: slice
    """Reactive power of each control."""
    x_isr: slice
    """Real parts of the source's current ``I_s`` at its nodes."""
    x_isi: slice
    """Imaginary parts of the source's current ``I_s``."""
    x_ier: slice
    """Real parts of the closed switches' currents ``I_e``."""
    x_iei: slice
    """Imaginary parts of the closed switches' currents ``I_e``."""
    x_p_imp: slice
    """The source's import (one element; empty when its cost does not split)."""
    x_p_exp: slice
    """The source's export (one element; empty when its cost does not split)."""
    nx: int
    """The decision vector's exact length."""

    # parameter vector p
    p_v_pu: slice
    """The source's voltage magnitude (one element)."""
    p_wr: slice
    """The real part of the negative-sequence factor ``w`` (one element)."""
    p_wi: slice
    """The imaginary part of ``w`` (one element)."""
    p_c1: slice
    """``c1`` of the source and then the controls (``1 + ng`` elements)."""
    p_c2: slice
    """``c2`` of the source and then the controls (``1 + ng`` elements)."""
    p_cq: slice
    """The controls' ``cq`` (``ng`` elements)."""
    p_zip_p: slice
    """Each ZIP branch's active set-point share (``nz`` elements)."""
    p_zip_q: slice
    """Each ZIP branch's reactive set-point share (``nz`` elements)."""
    p_c1_export: slice
    """The source's export ``c1`` (one element, last but one)."""
    p_c2_export: slice
    """The source's export ``c2`` (one element, last)."""
    n_par: int
    """The parameter vector's exact length."""

    # constraint vector g
    g_kcl: slice
    """The KCL rows, then the source's and the closed switches' rows."""
    g_load_p: slice
    """Each load and own-unit branch's active-power row."""
    g_load_q: slice
    """Each load and own-unit branch's reactive-power row."""
    g_gen_p: slice
    """Each control branch's active-power row."""
    g_gen_q: slice
    """Each control branch's reactive-power row."""
    g_vpn2: slice
    """Each bounded voltage pair's squared-magnitude row."""
    g_circle: slice
    """Each circularly bounded control's ``p^2 + q^2`` row."""
    g_trafo_power: slice
    """The rated transformers' power-loading rows."""
    g_split: slice
    """The import/export equality row (empty when the cost does not split)."""
    g_line: slice
    """The rated conductors' and coils' squared current-loading rows."""
    n_g: int
    """The constraint vector's exact length."""

    @property
    def g_device(self) -> slice:
        """All rows between the KCL block and the line block: the device rows of ``g``."""
        return slice(self.g_kcl.stop, self.g_line.start)

    @property
    def p_c1_controls(self) -> slice:
        """``c1`` of the controls alone, without the source's (empty when there are none)."""
        return slice(self.p_c1.start + 1, self.p_c1.stop)

    @property
    def p_c2_controls(self) -> slice:
        """``c2`` of the controls alone, without the source's (empty when there are none)."""
        return slice(self.p_c2.start + 1, self.p_c2.stop)

    @classmethod
    def build(
        cls,
        *,
        n_nodes: int,
        n_load_branches: int,
        n_gen_branches: int,
        n_controls: int,
        n_source_nodes: int,
        n_switch_currents: int,
        n_zip_branches: int,
        n_pairs: int,
        n_circles: int,
        n_trafo_power_rows: int,
        n_kcl_rows: int,
        n_line_rows: int,
        export_split: bool,
    ) -> NLPLayout:
        """The layout of an NLP of these dimensions (all counts of blocks, ``export_split``:
        whether the source's power splits into import and export)."""
        n, nlb, ngb, ng = n_nodes, n_load_branches, n_gen_branches, n_controls
        k, ne, nz = n_source_nodes, n_switch_currents, n_zip_branches
        n_split = 1 if export_split else 0
        (x_vr, x_vi, x_lr, x_li, x_gr, x_gi, x_gp, x_gq, x_isr, x_isi, x_ier, x_iei,
         x_p_imp, x_p_exp) = _spans((n, n, nlb, nlb, ngb, ngb, ng, ng, k, k, ne, ne,
                                     n_split, n_split))  # fmt: skip
        (p_v_pu, p_wr, p_wi, p_c1, p_c2, p_cq, p_zip_p, p_zip_q, p_c1_export, p_c2_export) = _spans(
            (1, 1, 1, 1 + ng, 1 + ng, ng, nz, nz, 1, 1)
        )
        (g_kcl, g_load_p, g_load_q, g_gen_p, g_gen_q, g_vpn2, g_circle, g_trafo_power,
         g_split, g_line) = _spans((n_kcl_rows, nlb, nlb, ngb, ngb, n_pairs, n_circles,
                                    n_trafo_power_rows, n_split, n_line_rows))  # fmt: skip
        return cls(
            x_vr=x_vr, x_vi=x_vi, x_lr=x_lr, x_li=x_li, x_gr=x_gr, x_gi=x_gi, x_gp=x_gp,
            x_gq=x_gq, x_isr=x_isr, x_isi=x_isi, x_ier=x_ier, x_iei=x_iei, x_p_imp=x_p_imp,
            x_p_exp=x_p_exp, nx=x_p_exp.stop,
            p_v_pu=p_v_pu, p_wr=p_wr, p_wi=p_wi, p_c1=p_c1, p_c2=p_c2, p_cq=p_cq,
            p_zip_p=p_zip_p, p_zip_q=p_zip_q, p_c1_export=p_c1_export,
            p_c2_export=p_c2_export, n_par=p_c2_export.stop,
            g_kcl=g_kcl, g_load_p=g_load_p, g_load_q=g_load_q, g_gen_p=g_gen_p,
            g_gen_q=g_gen_q, g_vpn2=g_vpn2, g_circle=g_circle,
            g_trafo_power=g_trafo_power, g_split=g_split, g_line=g_line, n_g=g_line.stop,
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class StackLayout:
    """Where each period's ``x``, ``p`` and ``g`` (each in its own :class:`NLPLayout`) sit in
    the vectors of periods side by side: period ``t``'s block right after period ``t - 1``'s,
    contiguous and covering each vector exactly. Built with :meth:`of`."""

    x: tuple[slice, ...]
    p: tuple[slice, ...]
    g: tuple[slice, ...]

    @classmethod
    def of(cls, layouts: tuple[NLPLayout, ...]) -> StackLayout:
        """The stacked layout of the periods ``layouts``, in order."""
        return cls(
            _spans(tuple(a.nx for a in layouts)),
            _spans(tuple(a.n_par for a in layouts)),
            _spans(tuple(a.n_g for a in layouts)),
        )

    @staticmethod
    def offsets(blocks: tuple[slice, ...]) -> list[int]:
        """``[0, stop_0, stop_1, ...]``: the boundaries of ``blocks`` (CasADi's ``vertsplit``)."""
        return [0, *(b.stop for b in blocks)]
