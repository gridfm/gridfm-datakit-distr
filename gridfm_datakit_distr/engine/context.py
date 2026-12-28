"""OpenDSS engine context: one DSS-Extensions engine per instance, one instance per thread.

The engine facts this module relies on (array layouts, error reporting, working-directory
behaviour, option codes) were confirmed by experiment before the code relied on them.
"""

from __future__ import annotations

import contextlib
import math
import tempfile
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from opendssdirect import DSSException
from opendssdirect.OpenDSSDirect import OpenDSSDirect

ControlMode = Literal["OFF", "STATIC", "TIME"]
"""``OFF`` freezes the controls, ``STATIC`` lets them settle within one solve, ``TIME``
lets them act at the engine clock's time (the QSTS external clock)."""

MAX_CONTROL_ITERATIONS_EXCEEDED = 485
"""OpenDSS error number of a control loop that reached ``MaxControlIter``."""
QUEUE_HEADER = ("Handle", "Hour", "Sec", "ActionCode", "ProxyDevRef", "Device")
"""The header line of ``CtrlQueue.Queue``."""


class DssError(RuntimeError):
    """An OpenDSS command or API call failed.

    Attributes:
        command: the command text (or a description of the API call) that failed.
        message: the engine's error message.
        code: the OpenDSS error number, if the engine reported one.
    """

    def __init__(self, command: str, message: str, code: int | None = None) -> None:
        self.command = command
        self.message = message
        self.code = code
        prefix = f"OpenDSS error {code}: " if code is not None else ""
        super().__init__(f"{prefix}{message} [command: {command!r}]")


class SolveStatus(NamedTuple):
    """Outcome of one power-flow solve."""

    converged: bool
    iterations: int


def complex_from_interleaved(values: ArrayLike) -> NDArray[np.complex128]:
    """Convert an OpenDSS legacy array ``[re0, im0, re1, im1, ...]`` to complex128.

    This is the only place where the interleaved layout is decoded.
    """
    arr = np.ascontiguousarray(values)
    if arr.dtype != np.float64 or arr.ndim != 1 or arr.size % 2:
        raise ValueError(
            "expected a flat float64 array of even length (re/im interleaved), "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )
    return arr.view(np.complex128)


def matrix_from_yprim(values: ArrayLike) -> NDArray[np.complex128]:
    """Convert a legacy ``CktElement.YPrim()`` array to an ``(n, n)`` complex matrix.

    OpenDSS returns the matrix column by column (column-major), as interleaved re/im pairs.
    """
    flat = complex_from_interleaved(values)
    n = math.isqrt(flat.size)
    if n * n != flat.size:
        raise ValueError(f"YPrim has {flat.size} complex entries, not a square number")
    return flat.reshape((n, n), order="F")


def engine_indices(names: Iterable[str], elements: Iterable[str]) -> list[int]:
    """Engine indices (1-based, for ``Loads.Idx`` and ``Generators.Idx``) of ``<Class>.<name>``
    elements among the engine's ``AllNames()``."""
    index = {n.lower(): j for j, n in enumerate(names, start=1)}
    return [index[e.split(".", 1)[1].lower()] for e in elements]


_FACTORY_LOCK = threading.Lock()
_factory: Any = None


def _new_engine() -> Any:
    """Create an independent engine whose array getters return NumPy arrays.

    ``NewContext()`` inherits the array preference of the instance it is called on, and the
    default instance returns Python lists unless ``OPENDSSDIRECT_PY_USE_NUMPY`` was set before
    import. A NumPy-preferring instance on the prime engine is therefore used as factory.
    """
    global _factory
    with _FACTORY_LOCK:
        if _factory is None:
            _factory = OpenDSSDirect(prefer_lists=False)
        return _factory.NewContext()


def _unpack(exc: DSSException) -> tuple[int | None, str]:
    """Split a DSS-Python exception into (error number, message)."""
    if len(exc.args) == 2 and isinstance(exc.args[0], int):
        return exc.args[0], str(exc.args[1]).strip()
    return None, str(exc).strip()


class DssContext:
    """One OpenDSS engine context.

    Not thread-safe: create one per thread and never share it. Solver options are
    reset by ``Clear``, so call :meth:`set_options` after :meth:`load`.
    """

    def __init__(self, engine: Any) -> None:
        """Wrap an OpenDSSDirect.py engine; use :meth:`new` to create one."""
        self._dss = engine

    def __del__(self) -> None:
        # DSS-Python (0.15) never disposes a context: without this, each dropped one keeps its
        # compiled circuit (tens of MB on large feeders) until the process exits.
        with contextlib.suppress(Exception):  # nothing to report to while being collected
            self._dss.Text.Command("Clear")

    @classmethod
    def new(cls) -> DssContext:
        """Create a new engine context that never changes the process working directory."""
        engine = _new_engine()
        engine.Basic.AllowChangeDir(False)
        if engine.Basic.AdvancedTypes():
            raise DssError(
                "NewContext",
                "AdvancedTypes is enabled; this wrapper decodes the legacy flat array layout",
            )
        return cls(engine)

    @property
    def api(self) -> Any:
        """The underlying OpenDSSDirect.py instance: its class interfaces (``Loads``,
        ``Generators``, ...), to read and set element properties."""
        return self._dss

    @contextlib.contextmanager
    def engine_call(self, what: str) -> Iterator[None]:
        """Translate DSS-Python exceptions raised inside the block into :class:`DssError`."""
        try:
            yield
        except DSSException as exc:
            code, message = _unpack(exc)
            raise DssError(what, message, code) from exc

    def command(self, cmd: str) -> str:
        """Run one OpenDSS command and return its result text (``Text.Result``)."""
        with self.engine_call(cmd):
            self._dss.Text.Command(cmd)
            return str(self._dss.Text.Result())

    def load(self, master: Path, extra_commands: Sequence[str] = ()) -> tuple[str, ...]:
        """Compile a circuit from its master file; return the commands added on this method's
        own initiative (for ``inspect``): ``("CalcVoltageBases",)`` or ``()``.

        Runs ``Clear``, ``Redirect "<absolute master path>"`` and ``extra_commands``; then, if
        some bus has no voltage base, ``CalcVoltageBases``. Relative includes resolve against
        the including file's folder; the process working directory is never changed.

        ``CalcVoltageBases`` assigns each bus the nearest base of the ``VoltageBases`` list
        (OpenDSS defaults if the model sets none), however far it is: the bases themselves
        are validated by the normalisation step, not here.
        """
        path = Path(master).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if '"' in str(path):
            raise ValueError(f"the OpenDSS parser cannot read a path containing '\"': {path}")
        with tempfile.TemporaryDirectory() as tmp:
            self.command("Clear")
            self.command(f'Set DataPath="{tmp}"')
            self.command(f'Redirect "{path}"')
            for cmd in extra_commands:
                self.command(cmd)
            self.command('Set DataPath=""')
        if not self.buses_without_voltage_base():
            return ()
        self.command("CalcVoltageBases")
        return ("CalcVoltageBases",)

    def buses_without_voltage_base(self) -> list[str]:
        """Names (lower case) of the buses whose ``kVBase`` is not positive.

        The bus list does not exist right after compilation (it is built by
        ``CalcVoltageBases`` or the first solve), so it is built here with ``MakeBusList``.
        """
        missing: list[str] = []
        self.command("MakeBusList")
        with self.engine_call("Bus.kVBase"):
            for name in self._dss.Circuit.AllBusNames():
                self._dss.Circuit.SetActiveBus(name)
                if not self._dss.Bus.kVBase() > 0:
                    missing.append(name.lower())
        return missing

    def set_options(
        self,
        *,
        tolerance: float = 1e-8,
        max_iterations: int = 100,
        control_mode: ControlMode = "OFF",
    ) -> None:
        """Set the solver tolerance (pu voltage change), iteration cap and control mode."""
        if not tolerance > 0:
            raise ValueError(f"tolerance must be positive, got {tolerance}")
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if control_mode not in ("OFF", "STATIC", "TIME"):
            raise ValueError(f"control_mode must be OFF, STATIC or TIME, got {control_mode!r}")
        with self.engine_call("set_options"):
            self._dss.Solution.Convergence(tolerance)
            self._dss.Solution.MaxIterations(max_iterations)
        self.command(f"Set ControlMode={control_mode}")

    def set_clock(self, hour: int, second: int) -> None:
        """Set the engine clock to the integer ``hour`` and ``second`` (``0 <= second < 3600``).

        The clock is what ``ControlMode=TIME`` controls act at. Two engine facts:
        ``Set Mode=Snap`` **resets** the clock to (0, 0) every time it is issued, even when the
        mode is already Snap, so the mode command must be issued before setting the clock, never
        between two clock sets; and a Snap solve does not advance the clock — it stays where it
        was set.
        """
        for name, value, lo, hi in (("hour", hour, 0, None), ("second", second, 0, 3599)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < lo or (hi is not None and value > hi):
                raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
        with self.engine_call("Solution.Hour, Solution.Seconds"):
            self._dss.Solution.Hour(hour)
            self._dss.Solution.Seconds(second)

    def clock(self) -> tuple[int, int]:
        """The engine clock as integer ``(hour, second)`` fields."""
        with self.engine_call("Solution.Hour, Solution.Seconds"):
            return int(self._dss.Solution.Hour()), int(self._dss.Solution.Seconds())

    def control_queue_size(self) -> int:
        """The number of pending control actions (``CtrlQueue.QueueSize``)."""
        with self.engine_call("CtrlQueue.QueueSize"):
            return int(self._dss.CtrlQueue.QueueSize())

    def control_queue_due_s(self) -> list[float]:
        """The engine time (s, ``3600 * Hour + Sec``) at which each pending control action is
        due, from ``CtrlQueue.Queue`` (one line per action after a fixed header, a
        fractional due time printed exactly; an action executes in the first solve at or after
        it). ``ValueError`` if the engine's format is not that one."""
        if self.control_queue_size() == 0:
            return []
        with self.engine_call("CtrlQueue.Queue"):
            lines = list(self._dss.CtrlQueue.Queue())
        if tuple(x.strip() for x in lines[0].split(",")) != QUEUE_HEADER:
            raise ValueError(f"unknown CtrlQueue.Queue format: {lines[0]!r}")
        due = []
        for line in lines[1:]:
            fields = line.split(",", len(QUEUE_HEADER) - 1)
            due.append(3600 * int(fields[1]) + float(fields[2]))
        return due

    def clear_control_queue(self) -> None:
        """Discard every pending control action (``CtrlQueue.ClearQueue``).

        ``ControlMode=OFF`` does not discard pending actions — they execute late when TIME
        resumes — so a per-trajectory reset must clear the queue explicitly.
        """
        with self.engine_call("CtrlQueue.ClearQueue"):
            self._dss.CtrlQueue.ClearQueue()

    def solve(self) -> SolveStatus:
        """Solve the power flow. Non-convergence is reported in the status, not raised; so are
        controls that exceed ``MaxControlIter`` (OpenDSS error 485, raised although the last
        power flow converged): they have not settled."""
        try:
            with self.engine_call("Solve"):
                self._dss.Solution.Solve()
        except DssError as exc:
            if exc.code != MAX_CONTROL_ITERATIONS_EXCEEDED:
                raise
            return SolveStatus(converged=False, iterations=int(self._dss.Solution.Iterations()))
        return SolveStatus(
            converged=bool(self._dss.Solution.Converged()),
            iterations=int(self._dss.Solution.Iterations()),
        )

    def ynode_order(self) -> list[str]:
        """Node names ``bus.conductor`` (lower case) in the engine's Y-matrix order."""
        with self.engine_call("Circuit.YNodeOrder"):
            return [name.lower() for name in self._dss.Circuit.YNodeOrder()]

    def ynode_positions(self, names: Iterable[str]) -> NDArray[np.intp]:
        """Position of each node name (``bus.conductor``, any case) in :meth:`ynode_order`; a
        name the engine does not have raises ``KeyError``."""
        order = {name: j for j, name in enumerate(self.ynode_order())}
        return np.array([order[name.lower()] for name in names], dtype=np.intp)

    def ynode_voltages(self) -> NDArray[np.complex128]:
        """Node voltages to ground (V), ordered as :meth:`ynode_order`."""
        with self.engine_call("Circuit.YNodeVArray"):
            return complex_from_interleaved(self._dss.Circuit.YNodeVArray())

    def source_and_losses_w(self) -> tuple[float, float]:
        """Active power delivered by every source (W, negative when the circuit exports) and the
        circuit's losses (W) of the last solution. OpenDSS reports ``Circuit.TotalPower`` in kW,
        negative when the sources deliver, and ``Circuit.Losses`` in W."""
        with self.engine_call("Circuit.TotalPower, Circuit.Losses"):
            circuit = self._dss.Circuit
            return -1e3 * float(circuit.TotalPower()[0]), float(circuit.Losses()[0])

    def activate_element(self, full_name: str) -> None:
        """Make ``full_name`` (e.g. ``Line.l1``) the active circuit element."""
        what = f"SetActiveElement {full_name}"
        with self.engine_call(what):
            index = self._dss.Circuit.SetActiveElement(full_name)
        if index < 0:
            # The engine keeps the previous element active: never read on after this.
            raise DssError(what, "element not found")

    def element_yprim(self, full_name: str) -> NDArray[np.complex128]:
        """Primitive admittance matrix (S) of an element, ordered as its ``NodeOrder``."""
        self.activate_element(full_name)
        with self.engine_call(f"CktElement.YPrim {full_name}"):
            return matrix_from_yprim(self._dss.CktElement.YPrim())

    @contextlib.contextmanager
    def _enabled_batch(self, cls: str) -> Iterator[tuple[Any, int]]:
        """The enabled elements of class ``cls`` as a batch of the engine's C-API (element
        pointers and their count), in the order of the class's ``First``/``Next`` walk; disposed
        on leaving the block."""
        util = self._dss._api_util
        lib, ffi = util.lib_unpatched, util.ffi
        ptr, dims = ffi.new("void***"), ffi.new("int32_t[4]")
        with self.engine_call(f"enabled {cls} elements"):
            lib.Batch_CreateByInt32PropertyS(util.ctx, ptr, dims, cls.encode(), b"enabled", 1)
            batch = ptr[0]
            try:
                util._check_for_error()
                yield batch, int(dims[0])
                util._check_for_error()
            finally:
                lib.Batch_Dispose(batch)

    def enabled_ints(self, cls: str, prop: str) -> NDArray[np.int32]:
        """The int32 property ``prop`` (``phases``, ``conn``, ``model``, ``balanced``, ...) of
        every enabled element of class ``cls``, in the order of its ``First``/``Next`` walk: one
        batch call. OpenDSS's ``conn`` is 0 for wye, 1 for delta; a true ``balanced`` is -1.
        ``ValueError`` where the class has no such property."""
        util = self._dss._api_util
        with self._enabled_batch(cls) as (batch, n):
            values = util.get_int32_array(
                util.lib_unpatched.Batch_GetInt32S, batch, n, prop.encode()
            )
        found = np.asarray(values, dtype=np.int32).reshape(-1)
        if found.size != n:
            raise ValueError(f"{cls}: no int property {prop!r} ({found.size} values for {n})")
        return found

    def enabled_floats(self, cls: str, prop: str) -> NDArray[np.float64]:
        """The float64 property ``prop`` of every enabled element of class ``cls``, in
        :meth:`enabled_ints`'s order: one batch call; ``ValueError`` where the class has no such
        property (the engine then returns nothing: a PV system's ``kW``)."""
        util = self._dss._api_util
        with self._enabled_batch(cls) as (batch, n):
            values = util.get_float64_array(
                util.lib_unpatched.Batch_GetFloat64S, batch, n, prop.encode()
            )
        found = np.asarray(values, dtype=np.float64).reshape(-1)
        if found.size != n:
            raise ValueError(f"{cls}: no float property {prop!r} ({found.size} values for {n})")
        return found

    def enabled_outputs(self, cls: str) -> NDArray[np.complex128]:
        """``kW + j kvar`` of every enabled element of class ``cls`` (``Load``, ``Generator``,
        ``PVSystem``, ``Storage``), in :meth:`enabled_ints`'s order: the properties ``kW`` and
        ``kvar``, a storage unit's for its state (charging negative, idling its idling losses).
        A PV system has no ``kW`` property: its output is read from the ``PVsystems``
        interface, ``Pmpp`` and irradiance through its curves, cut-in and cut-out and ``kVA``
        limit, by name."""
        if cls == "PVSystem":
            pv = self._dss.PVsystems
            names = self.enabled_names(cls)
            out = np.empty(len(names), dtype=np.complex128)
            with self.engine_call("PVsystems.kW, kvar"):
                for j, name in enumerate(names):
                    pv.Name(name.split(".", 1)[1])
                    out[j] = complex(float(pv.kW()), float(pv.kvar()))
            return out
        kw, kvar = self.enabled_floats(cls, "kW"), self.enabled_floats(cls, "kvar")
        out = np.empty(kw.size, dtype=np.complex128)
        out.real, out.imag = kw, kvar
        return out

    def enabled_setpoints(self, cls: str) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """``kW + j kvar`` (:meth:`enabled_outputs`) and the power taken (kW + j kvar,
        ``CktElement.Powers`` summed over the element's conductors) of every enabled element of
        class ``cls`` (``Load``, ``Generator``, ``PVSystem``, ``Storage``), in the order of its
        ``First``/``Next`` walk. One batch call of the engine's C-API per quantity, which
        DSS-Python does not wrap, instead of a few calls per element: the same values, bit for
        bit, 2 (CSIRO n21_f3) to 5 (EDP rural) times faster."""
        util = self._dss._api_util
        lib = util.lib_unpatched
        s_set = self.enabled_outputs(cls)
        with self._enabled_batch(cls) as (batch, n):
            powers = util.get_float64_array(lib.Alt_CEBatch_Get_Powers, batch, n)  # P, Q each
            sizes = np.array(
                [
                    2 * lib.Alt_CE_Get_NumTerminals(e) * lib.Alt_CE_Get_NumConductors(e)
                    for e in batch[0:n]
                ],
                dtype=np.intp,
            )
        taken = np.empty(n, dtype=np.complex128)
        first = np.cumsum(sizes) - sizes
        for size in np.unique(sizes):  # rows of one length, each summed as numpy sums one element
            rows = np.flatnonzero(sizes == size)
            block = complex_from_interleaved(powers[first[rows, None] + np.arange(size)].ravel())
            taken[rows] = block.reshape(rows.size, -1).sum(axis=1)
        return s_set, taken

    def enabled_load_models(self) -> NDArray[np.int32]:
        """OpenDSS ``model`` of every enabled load, in :meth:`enabled_setpoints`'s order: one
        batch call."""
        return self.enabled_ints("Load", "model")

    def enabled_names(self, cls: str, positions: Iterable[int] | None = None) -> list[str]:
        """Full names (``Load.<name>``, in the engine's lower case) of the enabled elements of
        class ``cls`` at ``positions`` of :meth:`enabled_setpoints`'s order (None: all of them):
        one C-API call per name, none per other element."""
        util = self._dss._api_util
        with self._enabled_batch(cls) as (batch, n):
            if positions is None:
                positions = range(n)
            names = []
            for j in positions:
                if not 0 <= j < n:
                    raise IndexError(f"{cls}: no enabled element {j} of {n}")
                names.append(f"{cls}.{util.get_string(util.lib_unpatched.Obj_GetName(batch[j]))}")
            return names

    def system_y(self) -> sp.csr_matrix:
        """The system admittance matrix (S) the solver used in the last solve, ``YNodeOrder``.

        Read with ``YMatrix.getYsparse(factor=False)``; it includes PC elements and sources
        (confirmed by experiment). Never build the series-only matrix (``BuildYMatrix(1, …)``)
        on a labelling context: the next solve would use it.
        """
        with self.engine_call("YMatrix.getYsparse"):
            raw = self._dss.YMatrix.getYsparse(factor=False)
        if raw is None:
            raise DssError("YMatrix.getYsparse", "no system Y available: solve first")
        data, indices, indptr = raw
        n = len(indptr) - 1
        return sp.csr_matrix(sp.csc_matrix((data, indices, indptr), shape=(n, n)))

    def engine_version(self) -> str:
        """Engine and binding versions on one line (DSS C-API, DSS-Python, OpenDSSDirect.py)."""
        with self.engine_call("Basic.Version"):
            text = str(self._dss.Basic.Version())
        return " | ".join(line.strip() for line in text.splitlines() if line.strip())
