"""Power flow from the stored tables alone.

The network is ``A V = Y_s E + I(V)`` with ``A = Y_state + Y_s`` (the source admittance embedded at
its nodes), ``E`` the scenario's ideal source voltages (``ScenarioData.source_e``) and ``I(V)`` the
currents the loads and DER inject: each branch ``(a, b)`` of a unit draws
``i = conj(s / (V_a - V_b))`` out of ``a`` and into ``b``, ``s`` an equal share of the unit's
power; for a ZIP load (``VariantData.zip``) that share at the branch's voltage ratio
``r = |V_a - V_b| / V_0`` (:func:`~gridfm_datakit_distr.model.electrical.zip_power`).
:func:`fixed_point` iterates ``V ← A⁻¹ (Y_s E + I(V))`` (the Z-bus method) from the no-load
voltage. Errors are per unit of each node's line-to-neutral base. Engine-free, like the reader.

With volt-var or volt-watt (``pv.reactive.mode: volt_var``, ``pv.volt_watt``) the stored PV
setpoints are those the units' curves give at the stored voltages: :func:`droop_check` measures
that, and solves the controls again from the uncontrolled start, the runner's
:class:`~gridfm_datakit_distr.scenarios.der.DroopLoop` around :func:`fixed_point`'s iteration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import GenerationConfig, UniformReactive
from gridfm_datakit_distr.io.reader import DatasetReader, ScenarioData, read_table
from gridfm_datakit_distr.model.electrical import GROUND, zip_power
from gridfm_datakit_distr.model.ids import network_key, split_scenario_id
from gridfm_datakit_distr.model.seeds import scenario_rng
from gridfm_datakit_distr.scenarios.der import (
    DroopLoop,
    InverterControl,
    PVDraw,
    PVOutputs,
    pv_units,
)

if TYPE_CHECKING:
    from gridfm_datakit_distr.variants.perturbation import Perturbation

TOL_PU = 1e-13
"""Fixed point: stop when no node moves more than this (pu) in one iteration..."""
FLOOR_PU = 1e-8
"""...or when the step, below this, stops shrinking: round-off of the solve (1e-13 pu or below on
the catalog networks, IEEE 13 and its 1e7 S switch included)."""
MAX_ITER = 500


@dataclass(frozen=True, slots=True)
class ClosedLoop:
    scenario_id: int
    iterations: int
    max_dv_pu: float
    """Largest ``|V_fixed_point - V_stored|`` per unit of the node's base."""


class _System:
    """The factorised ``A`` and the source's right-hand side of one scenario."""

    def __init__(self, sc: ScenarioData) -> None:
        e = sc.source_e
        if sc.y_state is None or e is None:
            raise ValueError(f"scenario {sc.scenario_id} has no state or no source voltage")
        var = sc.variant
        n, k = var.model.n_nodes, var.source_nodes.size
        where = (np.repeat(var.source_nodes, k), np.tile(var.source_nodes, k))
        ys = sp.coo_matrix((var.y_s.ravel(), where), shape=(n, n))
        self.d = sp.diags(var.base_v)  # solved per unit of the node bases: better conditioned
        # A is symmetric (reciprocity): diagonal pivots eliminate node by node, each step a Kron
        # reduction, ordered on its symmetric pattern. Partial pivoting's off-diagonal pivots
        # left the solve of a weakly grounded mode jittering (IEEE 123's delta-delta bus 610:
        # 1e-6 pu at a 1e-14 change of the right-hand side), and the iteration never settled.
        self.lu = spla.splu(
            sp.csc_matrix(self.d @ (sc.y_state + ys) @ self.d),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=1e-3,  # off the diagonal only where it is 1e3 below its column
            options={"SymmetricMode": True},
        )
        self.rhs = np.zeros(n, dtype=np.complex128)
        self.rhs[var.source_nodes] = var.y_s @ e
        a: list[int] = []
        b, s, owner = [], [], []
        zips: list[tuple[int, float, tuple[float, ...]]] = []  # branch, V_0, weights
        for idx, power in sc.s_drawn.items():
            br = var.branches[idx]
            z = var.zip.get(idx)
            for x, y in br:
                if z is not None:
                    zips.append((len(a), z.v_rated_v, z.weights))
                a.append(x)
                b.append(y)
                s.append(power / len(br))
                owner.append(idx)
        self.a, self.b = np.array(a, dtype=np.int64), np.array(b, dtype=np.int64)
        self.s = np.array(s, dtype=np.complex128)
        """Each branch's power share at its rated voltage (a ZIP load's) or its constant one."""
        self.owner = np.array(owner, dtype=np.int64)
        """Element index of each branch."""
        self.zip = np.array([k for k, _, _ in zips], dtype=np.int64)
        """The branches of ZIP loads, their rated voltages (V) and weights."""
        self.zip_v0 = np.array([v0 for _, v0, _ in zips], dtype=np.float64)
        self.zip_w = np.array([w for _, _, w in zips], dtype=np.float64).reshape(-1, 6)
        self.n = n
        self.scenario_id, self.names = sc.scenario_id, [m.opendss_node for m in var.model.nodes]

    def injections(self, v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        grounded = self.b == GROUND
        vb = np.where(grounded, 0.0, v[np.where(grounded, 0, self.b)])
        dv = v[self.a] - vb
        zero = (dv == 0) & (self.s != 0)
        if zero.any():  # s / 0: the iteration would only carry NaN on
            k = int(np.argmax(zero))
            b = "ground" if grounded[k] else self.names[int(self.b[k])]
            raise ValueError(f"scenario {self.scenario_id}: a unit draws power with no voltage "
                             f"across it ({self.names[int(self.a[k])]} to {b})")  # fmt: skip
        idle = self.s == 0  # no current, whatever the voltage across: no 0/0
        s = self.s
        if self.zip.size:
            s = s.copy()
            z = self.zip
            s[z] = zip_power(s[z], np.abs(dv[z]) / self.zip_v0, self.zip_w)
        i = np.conj(s / np.where(idle, 1.0, dv))
        out = np.zeros(self.n, dtype=np.complex128)
        np.subtract.at(out, self.a, i)
        np.add.at(out, self.b[~grounded], i[~grounded])
        return out

    def solve(self, injections: NDArray[np.complex128]) -> NDArray[np.complex128]:
        v_pu = self.lu.solve(self.d @ (self.rhs + injections))
        return np.asarray(self.d @ v_pu, dtype=np.complex128)


def fixed_point(sc: ScenarioData, max_iter: int = MAX_ITER) -> tuple[NDArray[np.complex128], int]:
    """Node voltages (V) of the power flow and the iterations it took; ``ValueError`` if it does
    not settle within ``max_iter``."""
    system = _System(sc)
    v = system.solve(np.zeros(system.n, dtype=np.complex128))
    return _iterate(system, v, sc.variant.base_v, max_iter)


def _iterate(
    system: _System, v: NDArray[np.complex128], base: NDArray[np.float64], max_iter: int
) -> tuple[NDArray[np.complex128], int]:
    """:func:`fixed_point`'s iteration from ``v``."""
    previous = np.inf
    for k in range(1, max_iter + 1):
        new = system.solve(system.injections(v))
        if not np.isfinite(new).all():  # a diverging dispatch: bail out, do not spin to max_iter
            raise ValueError(f"scenario {system.scenario_id}: non-finite voltages in iteration {k}")
        step = float(np.max(np.abs(new - v) / base))
        v = new
        if step <= TOL_PU or FLOOR_PU > step >= previous:
            return v, k
        previous = step
    raise ValueError(f"scenario {system.scenario_id}: no fixed point in {max_iter} iterations")


def closed_loop(sc: ScenarioData) -> ClosedLoop:
    """The fixed point of ``sc`` against its stored voltages."""
    if sc.v is None:
        raise ValueError(f"scenario {sc.scenario_id} has no stored voltages")
    v, iterations = fixed_point(sc)
    err = float(np.max(np.abs(v - sc.v) / sc.variant.base_v))
    return ClosedLoop(scenario_id=sc.scenario_id, iterations=iterations, max_dv_pu=err)


@dataclass(frozen=True, slots=True, eq=False)
class StoredPV:
    """A stored scenario's PV units under their voltage controls."""

    control: InverterControl
    drawn: PVDraw
    """The uncontrolled start: the stored available power, ``p = min(p_avail, s_rated)``, the
    reactive mode's ``q`` at it (0 under volt-var) and, with ``uniform``, the draw ``u`` (from its
    stream)."""
    stored: PVDraw
    """The stored setpoints (``scenarios/der``)."""
    tripped: NDArray[np.bool_] | None
    """``scenarios/der.tripped``; None without ``pv.trip``."""


def stored_pv(reader: DatasetReader, sc: ScenarioData) -> StoredPV:
    """The PV units of a stored scenario with volt-var or volt-watt: their curves from the
    dataset's config and the variant's perturbation, their setpoints from ``scenarios/der``.
    ``ValueError`` if the dataset has neither control or the scenario no PV unit."""
    # JSON object keys are strings, including the voltage levels of nominal_kv_ln.
    config = GenerationConfig.model_validate_json(json.dumps(reader.manifest.config))
    spec = config.pv
    if not spec.voltage_control:
        raise ValueError("the dataset has neither volt-var nor volt-watt")
    path, wanted = reader.root / "variants" / "variants", sc.variant.variant_id
    columns = ["network_id", "perturbation"]
    (row,) = read_table(path, [("variant_id", "==", wanted)], columns).to_pylist()
    drawn = json.loads(row["perturbation"])
    # the perturbation's PV fields, all pv_units reads (variants.perturbation imports the engine)
    keys = ("pv_kwp", "pv_power_factor", "pv_reactive_fraction", "pv_reactive_threshold")
    placed = cast("Perturbation", SimpleNamespace(**{k: drawn.get(k, {}) for k in keys}))
    outputs = PVOutputs(pv_units(placed, spec), spec)
    if not outputs.units:
        raise ValueError(f"scenario {sc.scenario_id} has no PV unit")
    control = InverterControl(sc.variant.model, outputs)
    der_columns = ["element_idx", "p_w", "q_var", "p_avail_w", "tripped"]
    der = reader.rows("scenarios/der", [sc.scenario_id], der_columns).to_pydict()
    at = {int(e): n for n, e in enumerate(der["element_idx"])}
    rows = [at[int(e)] for e in control.element_idx]

    def column(name: str) -> NDArray[np.float64]:
        return np.array([der[name][n] for n in rows], dtype=np.float64)

    p_avail = column("p_avail_w")
    _, k, s = split_scenario_id(sc.scenario_id)
    seed, net = config.settings.seed, network_key(row["network_id"])
    q_max = outputs.q_max_var(p_avail, outputs.availability(seed, net, k, s))
    u = None
    if isinstance(spec.reactive, UniformReactive):
        rng = scenario_rng(seed, net, k, s, "pv_q")
        u = rng.uniform(-1.0, 1.0, len(outputs.units))
    p = np.minimum(p_avail, outputs.rated)
    flags = [der["tripped"][n] for n in rows]
    return StoredPV(
        control=control,
        drawn=PVDraw(p_avail, p, outputs.reactive(p, p_avail, u, q_max_var=q_max), u, q_max),
        stored=PVDraw(p_avail, column("p_w"), column("q_var"), u, q_max),
        tripped=None if flags[0] is None else np.array(flags, dtype=bool),
    )


@dataclass(frozen=True, slots=True)
class DroopCheck:
    scenario_id: int
    residual: float
    """Largest distance of a stored setpoint from its curves at the stored voltages, per unit of
    the unit's rating (``InverterControl.residual``)."""
    max_dv_pu: float
    """Largest ``|V - V_stored|`` of the controls solved again here, per unit of the node's base."""
    max_dpq: float
    """Largest ``|p - p_stored|``, ``|q - q_stored|`` of those setpoints, per unit of the rating."""
    steps: int
    """Damped steps they took (:class:`~gridfm_datakit_distr.scenarios.der.DroopLoop`)."""


def droop_fixed_point(
    sc: ScenarioData, pv: StoredPV, max_iter: int = MAX_ITER
) -> tuple[NDArray[np.complex128], PVDraw, int]:
    """The power flow of ``sc`` with its PV units on their curves, solved here from the
    uncontrolled start (``pv.drawn``; the stored setpoints of its other loads and units): node
    voltages (V), the settled setpoints and the damped steps. :class:`DroopNotConverged` as in the
    runner, ``ValueError`` from :func:`fixed_point`."""
    system = _System(sc)
    base = sc.variant.base_v
    slots = [np.flatnonzero(system.owner == e) for e in pv.control.element_idx]
    loop, current = DroopLoop(pv.control, pv.drawn), pv.drawn
    v = system.solve(np.zeros(system.n, dtype=np.complex128))
    while True:
        for slot, p, q in zip(slots, current.p_w, current.q_var, strict=True):
            system.s[slot] = -complex(p, q) / slot.size  # generation: drawn negative
        v, _ = _iterate(system, v, base, max_iter)
        moved = loop.step(v, current, pv.tripped)
        if moved is None:
            return v, current, loop.iterations
        current = moved


def droop_check(reader: DatasetReader, sc: ScenarioData) -> DroopCheck:
    """A stored scenario's PV setpoints against their curves at its stored voltages, and against
    the controls solved again from the uncontrolled start (:func:`droop_fixed_point`)."""
    if sc.v is None:
        raise ValueError(f"scenario {sc.scenario_id} has no stored voltages")
    pv = stored_pv(reader, sc)
    residual = pv.control.residual(sc.v, pv.stored, pv.drawn, pv.tripped)
    v, settled, steps = droop_fixed_point(sc, pv)
    scale = np.maximum(pv.control.outputs.rated, 1.0)
    dp, dq = np.abs(settled.p_w - pv.stored.p_w), np.abs(settled.q_var - pv.stored.q_var)
    return DroopCheck(
        scenario_id=sc.scenario_id,
        residual=float(residual.max()),
        max_dv_pu=float(np.max(np.abs(v - sc.v) / sc.variant.base_v)),
        max_dpq=float(np.max(np.maximum(dp, dq) / scale)),
        steps=steps,
    )
